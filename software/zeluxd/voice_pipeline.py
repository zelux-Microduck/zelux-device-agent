"""Schedule conversation audio while the host audio service owns both PCM endpoints."""
import asyncio
from contextvars import ContextVar
import time

from .voice_capture import VoiceCapture
from .voice_runtime import VoiceRuntime


class VoicePipeline:
    def __init__(self, mod):
        self.mod = mod
        self.runtime = VoiceRuntime(mod)
        self.capture = VoiceCapture(self)
        self._queue = asyncio.Queue(maxsize=24)
        self._worker = None
        self._synth = None
        self.owner = ContextVar("voice_client", default=None)
        self.turn_origin = ContextVar("voice_turn_origin", default=None)
        self._owners = {}
        self._ending = False
        self._cached = {}
        self._probe_at = 0

    def capabilities(self, force=False):
        now = time.monotonic()
        if force or not self._cached or now >= self._probe_at:
            self._cached = self.runtime.capabilities()
            self._probe_at = now + 3
        cap = dict(self._cached)
        audio = self.capture.audio
        status = audio.status() if audio else {}
        cap["player"] = {"mode": "owner" if audio and status.get("playback_available") is not False else "none"}
        cap["mic"] = {"mode": "owner" if audio and status.get("capture_available") is not False else "none"}
        return cap

    @property
    def listening(self):
        return self.capture.listening

    @property
    def speaking(self):
        audio = self.capture.audio
        return bool(audio and audio.status().get("speaking"))

    @property
    def speech_pending(self):
        return self._synth is not None or not self._queue.empty() or self.speaking

    def start(self):
        self._ending = False
        self.runtime.start()
        self.capture.configure()

    async def wait_silent(self):
        await self._queue.join()

    @property
    def speech_owners(self):
        return set(self._owners.values()) - {None}

    def interrupt_speech(self, owners=None):
        worker = None
        if owners is None or (self._synth is not None and self._owners.get(self._synth) in owners):
            worker, self._worker = self._worker, None
            self._owners.pop(self._synth, None)
            self._synth = None
            if worker:
                worker.cancel()
        if owners is None and self.capture.audio:
            self.capture.audio.cancel("speech")
        for _ in range(self._queue.qsize()):
            item = self._queue.get_nowait()
            fut = item[-1]
            if owners is None or self._owners.get(fut) in owners:
                self._owners.pop(fut, None)
                if not fut.done():
                    fut.set_result({"engine": "none", "skipped": True, "first_ms": None})
            else:
                self._queue.put_nowait(item)
            self._queue.task_done()
        if self._worker is None and not self._queue.empty():
            self._worker = asyncio.create_task(self._worker_loop())
        return worker

    async def stop(self, *, close_runtime=True):
        self._ending = True
        worker = self.interrupt_speech()
        await self.capture.stop()
        if worker:
            await asyncio.gather(worker, return_exceptions=True)
        if close_runtime:
            await self.runtime.close()

    def say_nowait(self, text, voice=None, owner=None, *, until_played=False):
        fut = asyncio.get_running_loop().create_future()
        if self._ending or self.mod._stop_flag.is_set():
            fut.set_result({"engine": "none", "first_ms": None, "skipped": True})
        elif self._queue.full():
            fut.set_result({"engine": "error", "reason": "播报队列已满", "code": "busy"})
        else:
            self._owners[fut] = owner or self.owner.get()
            self._queue.put_nowait((text, voice, time.monotonic(), self.turn_origin.get(), until_played, fut))
            if self._worker is None or self._worker.done():
                self._worker = asyncio.create_task(self._worker_loop())
        return fut

    async def say(self, text, wait=2.5, voice=None, owner=None, *, until_played=False):
        if not text.strip():
            return {"engine": "none", "first_ms": None}
        fut = self.say_nowait(text, voice, owner, until_played=until_played)
        try:
            return await asyncio.wait_for(asyncio.shield(fut), timeout=wait)
        except TimeoutError:
            return {"engine": "pending", "first_ms": None, "slow": True}

    async def _worker_loop(self):
        while True:
            text, voice, queued, origin, until_played, fut = await self._queue.get()
            self._synth = fut
            started = time.monotonic()
            def resolve(result):
                if not fut.done():
                    fut.set_result(result)
            try:
                if self.mod.config.mode == "sim":
                    ok = await self.mod.hal.speak(text)
                    resolve({"engine": "hal" if ok else "text", "first_ms": None})
                    continue
                voice = voice or self.mod.cfg.get("voice_id", "local-huayan")
                mode = self.runtime.capabilities(voice)["tts"]["mode"]
                playback = {}
                def on_started(engine):
                    turn_ms = round((time.perf_counter() - origin) * 1000) if origin is not None else None
                    self.mod.log.info("voice.playback started engine=%s queue_ms=%d render_to_start_ms=%d turn_to_audio_ms=%s",
                                      engine, round((started-queued)*1000), round((time.monotonic()-started)*1000), turn_ms)
                    playback.update(engine=engine, first_ms=round((time.monotonic()-started)*1000),
                                    requested_voice=voice, fallback=voice.startswith("edge-") and
                                    engine not in ("resident", "edge"))
                    if until_played:
                        playback["turn_to_audio_ms"] = turn_ms
                    else:
                        resolve(playback)
                engine = await self.runtime.speak(self.capture.audio, text, mode, voice, on_started)
                resolve(playback or {"engine": engine, "first_ms": None})
            except asyncio.CancelledError:
                resolve({"engine": "none", "first_ms": None, "skipped": True})
                raise
            except Exception as exc:
                self.mod.log.warning("播报失败：%s", exc)
                resolve({"engine": "error", "reason": str(exc), "code": getattr(exc, "code", "failed")})
            finally:
                self._owners.pop(fut, None)
                if self._synth is fut:
                    self._synth = None
                self._queue.task_done()
