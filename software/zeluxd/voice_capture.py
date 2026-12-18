"""Own utterances, not sound cards. PCM comes exclusively from hub.audio."""
import asyncio
import math
import re
import sys
import time
import uuid
from array import array
from collections import deque

from .errors import ZeluxError
from .host_audio_pcm import encoded, samples as pcm_samples


def _wake_tone():
    # A single known pitch can be removed from the microphone while a person speaks.
    length = 2240  # 140 ms at 16 kHz
    pcm = array("h")
    for i in range(length):
        envelope = min(1, i / 160, (length - 1 - i) / 160)
        pcm.append(round(8500 * envelope * math.sin(2 * math.pi * i / 16)))
    return encoded(pcm)


_WAKE_TONE = _wake_tone()
_CUE_TIMEOUT = 1.0
_DEFAULT_SPEECH_RMS = 220


class _CueNotch:
    """1 kHz notch during our own tone. Preserve overlapping speech for the pre-roll."""
    def __init__(self):
        self.x1 = self.x2 = self.y1 = self.y2 = 0.

    def apply(self, frame):
        c, r = 2 * math.cos(2 * math.pi / 16), .96
        x1, x2, y1, y2 = self.x1, self.x2, self.y1, self.y2
        filtered = array("h")
        for x in pcm_samples(frame):
            y = x - c * x1 + x2 + r * c * y1 - r * r * y2
            filtered.append(max(-32768, min(32767, round(y))))
            x1, x2, y1, y2 = x, x1, y, y1
        self.x1, self.x2, self.y1, self.y2 = x1, x2, y1, y2
        return encoded(filtered)


def ac_rms(frame):
    """RMS of signed S16_LE samples relative to this frame's microphone DC level."""
    samples = array("h")
    samples.frombytes(frame)
    if not samples:
        return 0.0
    if sys.byteorder != "little":
        samples.byteswap()
    count = len(samples)
    # Integer sums avoid a negative variance from cancellation near a large DC offset.
    variance_numerator = count * sum(s * s for s in samples) - sum(samples) ** 2
    return math.sqrt(variance_numerator) / count


def _speech_threshold(background):
    # KWS batches are 80 ms. Exclude the last ~1 s (the wake word), then use
    # the lower quartile so an isolated voice or click cannot set the floor.
    ambient = sorted(list(background)[:-12])
    if len(ambient) < 8:
        return _DEFAULT_SPEECH_RMS
    noise = ambient[len(ambient) // 4]
    if noise == 0:
        return _DEFAULT_SPEECH_RMS
    return min(1500, max(110, noise * 1.6))


class _WakeHandoff:
    def __init__(self, subscriber, seq, recent):
        self.source = (subscriber, seq)
        self.audio = bytearray(recent)
        self.text = ""
        self.asr_ms = 0
        self.separate_question = False

    async def resolve_motion(self, pipe, text):
        if self.text or self.separate_question or not text:
            return text
        route = pipe.mod.registry.match(text, spoken=True)
        if not route or "motion" not in route.skill.permissions:
            return text
        # A cropped “前进” can be the end of “小鸭小鸭不要前进”. The close
        # first turn may authorize motion only from the complete recording.
        if self.audio and await self.recognize_motion(pipe, bytes(self.audio)):
            return self.text
        return None

    async def recognize_motion(self, pipe, pcm):
        if pipe.capabilities()["asr"]["mode"] != "sherpa":
            return False
        # VAD waits for 550 ms of quiet to end a turn. Sherpa needs less
        # trailing silence. Preserve the beginning, internal pauses, and
        # 160 ms after the last audible frame, including quiet final syllables.
        end = len(pcm)
        while end >= 640 and len(pcm) - end < 17600 and ac_rms(pcm[end-640:end]) < 90:
            end -= 640
        started = time.perf_counter()
        try:
            text = await pipe.runtime.recognize(pcm[:end + 5120], "sherpa")
        except (ZeluxError, OSError, TimeoutError):
            # The normal post-wake microphone stays open for a later question.
            pipe.mod.log.info("voice.wake joined_asr=unavailable")
            return False
        if not pipe.mod.registry.addressed_motion(text):
            return False
        self.text = text
        self.asr_ms = round((time.perf_counter() - started) * 1000)
        return True


class VoiceCapture:
    def __init__(self, pipe):
        self.pipe = pipe
        self.mod = pipe.mod
        self.task = None
        self.monitor = None
        self.session = ""
        self.owner = ""
        self.finish = False
        self.listening = False
        self.phase = ""
        self._monitoring = None
        self.ended = deque(maxlen=96)
        self.last_error = ""
        self._reset_wake = True
        self._wake_threshold = _DEFAULT_SPEECH_RMS

    @property
    def audio(self):
        return getattr(getattr(self.mod.ctx, "hub", None), "audio", None)

    def status(self, capabilities):
        info = self.audio.status() if self.audio else {}
        mic = info.get("capture_available") if self.audio else False
        why = info.get("capture_error") or self.last_error
        reason = why or capabilities["asr"].get("why") or ("" if self.audio else "主控录音服务不可用")
        return {"version": 1, "available": bool(self.audio and capabilities["asr"]["mode"] != "none"),
                "reason": reason,
                "mic_available": mic, "speaker_available": info.get("playback_available"),
                "phase": self.phase, "wake_enabled": bool(self.mod.cfg.get("wake_enabled")),
                "wake_keyword": self.mod.cfg.get("wake_keyword", "小鸭小鸭"),
                "wake_monitoring": bool(self.monitor and self._monitoring is self.monitor and not self.session
                                        and not self.pipe.speech_pending and not self.mod._turn_tasks),
                "session_id": self.session, "source": ("wake" if self.owner == "@wake" else "studio")
                if self.session else "", "error": why or ""}

    def _cancel(self):
        if self.task and not self.task.done():
            self.task.cancel()
            return self.task

    async def disconnect(self, owner):
        if self.owner == owner and self.task:
            self._cancel()
            self.pipe.interrupt_speech({owner})
            await asyncio.gather(self.task, return_exceptions=True)

    def command(self, on, owner, request_id, cancel=False, *, capture_ready=None, handoff=None):
        if request_id is not None and (not isinstance(request_id, str)
                                       or not re.fullmatch(r"[\w.-]{1,96}", request_id)):
            raise ZeluxError("录音标识无效", "invalid")
        session = request_id or (self.session if self.owner == owner else "") or uuid.uuid4().hex
        if (owner, session) in self.ended:
            return {"accepted": False, "listening": False, "session_id": session}
        if not on:
            if (owner, session) != (self.owner, self.session):
                self.ended.append((owner, session))
                return {"accepted": False, "listening": False, "session_id": session}
            self.finish = True
            if cancel:
                self._cancel()
                self.pipe.interrupt_speech({owner})
            return {"accepted": True, "listening": False, "session_id": session}
        if self.pipe._ending or self.mod._stop_flag.is_set():
            raise ZeluxError("语音服务正在停止，请稍后重试", "busy")
        if self.session:
            if (owner, session) == (self.owner, self.session):
                return {"accepted": True, "listening": self.listening, "session_id": session}
            if self.owner != "@wake" and (self.listening or self.owner != owner):
                raise ZeluxError("正在录音或处理上一轮语音", "busy")
            self._cancel()
            self.ended.append((self.owner, self.session))
        caps = self.pipe.capabilities()
        if not self.audio:
            raise ZeluxError("主控录音服务不可用", "unavailable")
        if caps["asr"]["mode"] == "none":
            raise ZeluxError(caps["asr"].get("why") or "没有可用语音识别引擎", "not_ready")
        self.mod.interrupt_replies()
        self.pipe.interrupt_speech()
        self.last_error = ""
        self.session, self.owner = session, owner
        self.listening = owner != "@wake"
        self.phase = "listening" if self.listening else "wake_feedback"
        self.finish = False
        self.audio.set_dialog_active(True)
        self.task = asyncio.create_task(self._dialog(session, owner, capture_ready, handoff))
        self.task.add_done_callback(lambda task: self._released(task, session, owner))
        return {"accepted": True, "listening": True, "session_id": session}

    def _released(self, task, session, owner):
        self.ended.append((owner, session))
        if self.task is task:
            self.session = self.owner = ""
            self.listening = self.finish = False
            self.phase = ""
            self.task = None
            self._reset_wake = True
            if self.audio:
                self.audio.set_dialog_active(False)

    async def _wake_feedback(self, sub):
        started = asyncio.Event()
        async def play():
            try:
                async with asyncio.timeout(_CUE_TIMEOUT):
                    await self.audio.play_pcm(_WAKE_TONE, 16000, 1, kind="effect", on_started=started.set)
                return "written" if started.is_set() else "unavailable"
            except TimeoutError:
                return "timeout"
            except Exception:
                return "unavailable"

        loop = asyncio.get_running_loop()
        began = loop.time()
        cue = asyncio.create_task(play())
        pending = deque(maxlen=64)  # 1.28 s at host capture's 20 ms period
        notch = _CueNotch()
        tail_until = None
        try:
            await asyncio.sleep(0)
            while not self.finish:
                if cue.done():
                    if not started.is_set():
                        break
                    if tail_until is None:
                        tail_until = loop.time() + .10
                    if loop.time() >= tail_until:
                        break
                try:
                    frame = await asyncio.wait_for(sub.read(), timeout=.04)
                except TimeoutError:
                    continue
                during_cue = started.is_set()
                pending.append((notch.apply(frame) if during_cue else frame, during_cue and not cue.done(),
                                during_cue and cue.done()))
            result = cue.result() if cue.done() else "interrupted"
        finally:
            cue.cancel()
            await asyncio.gather(cue, return_exceptions=True)
        self.mod.log.info("voice.wake feedback=%s elapsed_ms=%d", result, round((loop.time() - began) * 1000))
        if not self.finish:
            self.phase, self.listening = "listening", True
            self.mod.emit("ai.wake_ready", {"session_id": self.session, "cue": result})
        return pending, started.is_set()

    async def _utterance(self, automatic, capture_ready=None, *, after_wake=False, handoff=None):
        buf = bytearray()
        before = deque(maxlen=12)
        quiet, voiced = 0, False
        wake_prefix = bytearray() if after_wake else None
        onset = bytearray()
        overlap = 0
        candidate = handoff
        candidate_quiet = 0
        options = {"handoff": handoff.source} if handoff is not None else {}
        async with self.audio.capture(mode="mono", strict=True, **options) as sub:
            if capture_ready is not None:
                capture_ready.set()
            pending, cue_started = await self._wake_feedback(sub) if after_wake else (deque(), False)
            until = time.monotonic() + (7 if automatic else 30)
            while not self.finish and time.monotonic() < until:
                try:
                    if pending:
                        frame, during_cue, past_cue = pending.popleft()
                    else:
                        frame = await asyncio.wait_for(sub.read(), timeout=0.15)
                        during_cue = False
                        past_cue = cue_started
                except TimeoutError:
                    continue
                if not automatic:
                    buf.extend(frame)
                    continue
                active = ac_rms(frame) >= self._wake_threshold
                if candidate is not None:
                    candidate.audio.extend(frame)
                    candidate_quiet = 0 if active else candidate_quiet + len(frame)
                    # Short speech can end while KWS computes the hit or during
                    # the cue. At the same 550 ms endpoint as normal VAD, try
                    # the complete local utterance once, including its address.
                    if len(candidate.audio) > 112000:  # max 3.5 s mono S16
                        candidate.audio.clear()
                        candidate = None
                    elif not voiced and candidate_quiet >= 17600:
                        pcm = bytes(candidate.audio)
                        if await candidate.recognize_motion(self.pipe, pcm) and not self.finish:
                            self.mod.log.info("voice.wake joined_command=captured audio_ms=%d", len(pcm) // 32)
                            return pcm
                        candidate.separate_question = True
                        candidate.audio.clear()
                        candidate = None
                if during_cue:
                    overlap = overlap + len(frame) if active else 0
                if wake_prefix is not None and past_cue and overlap >= 1920:
                    # Accept speech overlapping the cue. Keep up to 240 ms before
                    # it, but only a sustained post-cue onset can claim the turn.
                    pre = wake_prefix[-7680:]
                    before.clear()
                    before.extend(pre[i:i+640] for i in range(0, len(pre), 640))
                    wake_prefix = None
                    quiet = 0
                if wake_prefix is not None:
                    # The detector can fire during the last syllable. A 100 ms pause
                    # separates that tail from the question, even if the user then waits.
                    wake_prefix.extend(frame)
                    if not active:
                        before.append(frame)
                        quiet += len(frame)
                        if quiet >= 3200:
                            wake_prefix = None
                            quiet = 0
                        continue
                    quiet = 0
                    before.clear()
                    if len(wake_prefix) < 16000:
                        continue
                    # Continuous speech for 500 ms: keep its onset for a joined question.
                    onset.extend(wake_prefix[:-len(frame)])
                    wake_prefix = None
                if not voiced:
                    if active:
                        onset.extend(frame)
                        if len(onset) < 1920:  # 60 ms on every automatic turn, including ADC reopens
                            continue
                        frame = bytes(onset)
                    onset.clear()
                if active:
                    if not voiced:
                        for pre in before:
                            buf.extend(pre)
                        until = time.monotonic() + 16
                    voiced = True
                    quiet = 0
                elif voiced:
                    quiet += len(frame)
                else:
                    before.append(frame)
                if voiced:
                    buf.extend(frame)
                if quiet >= 17600:  # 550 ms of mono S16_LE
                    break
        return bytes(buf)

    async def _dialog(self, session, owner, capture_ready, handoff=None):
        automatic = owner == "@wake"
        try:
            for turn in range(6 if automatic else 1):
                first = automatic and turn == 0
                self.listening = not first
                self.phase = "wake_feedback" if first else "listening"
                recorded_at = time.monotonic()
                early = handoff if first else None
                pcm = await self._utterance(automatic, capture_ready, after_wake=first, handoff=early)
                if automatic:
                    self.mod.log.info("voice.wake %s=%s turn=%d elapsed_ms=%d audio_ms=%d",
                                      "first_turn" if first else "followup",
                                      "captured" if pcm else "idle", turn + 1, round((time.monotonic()-recorded_at)*1000),
                                      len(pcm) // 32)
                capture_ready = None
                self.listening = False
                self.phase = "processing"
                if len(pcm) < 2560:
                    if not automatic:
                        self.mod.emit("ai.error", {"error": "录音太短，请按住重说。", "session_id": session})
                    return
                started = time.perf_counter()
                mode = self.pipe.capabilities()["asr"]["mode"]
                if early and early.text:
                    text = early.text
                    started -= early.asr_ms / 1000
                elif mode == "cloud":
                    text = await asyncio.to_thread(self.pipe._cloud_asr, pcm)
                else:
                    text = await self.pipe.runtime.recognize(pcm, mode)
                if early:
                    text = await early.resolve_motion(self.pipe, text)
                    early.audio.clear()
                    if text is None:
                        speech = "这句没有匹配到完整动作。"
                        self.mod.log.info("voice.wake joined_command=unmatched")
                        await self.pipe.say(speech, owner=session)
                        self.mod.emit("ai.reply", {"text": speech, "source": "motion_unmatched",
                                                   "data": {"status": "unmatched_command"}})
                        await self.pipe.wait_silent()
                        if self.finish:
                            return
                        continue
                if automatic:
                    self.mod.log.info("voice.wake asr=%s elapsed_ms=%d", "nonempty" if text else "empty",
                                      round((time.perf_counter()-started)*1000))
                self.mod.emit("ai.asr_final", {"text": text, "session_id": session})
                if not text:
                    self.mod.emit("ai.error", {"error": "没听清，请重说。", "session_id": session})
                    return
                await self.mod.handle_text(text, source="voice", conversation=session if automatic else owner,
                                           t0=started, asr_ms=round((time.perf_counter()-started)*1000))
                await self.pipe.wait_silent()
                if not automatic or self.finish or any(word in text for word in ("再见", "退出对话", "结束对话")):
                    return
                await asyncio.sleep(0.25)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_error = str(exc)
            self.mod.emit("ai.error", {"error": str(exc), "session_id": session})
        finally:
            if automatic:
                self.mod.forget_conversation(session)

    def configure(self):
        enabled = bool(self.mod.cfg.get("wake_enabled"))
        if not enabled and self.monitor:
            self.monitor.cancel()
            self.monitor = None
        if enabled and (not self.monitor or self.monitor.done()):
            self.monitor = asyncio.create_task(self._monitor())

    async def _start_wake_dialog(self, handoff=None):
        # Keep the KWS subscription until the strict subscriber shares the same open PCM.
        ready = asyncio.Event()
        self.command(True, "@wake", uuid.uuid4().hex, capture_ready=ready, handoff=handoff)
        dialog = self.task
        dialog.add_done_callback(lambda _: ready.set())  # acquisition failed or was cancelled
        try:
            await ready.wait()
        except asyncio.CancelledError:
            # Disabling wake stops this monitor without disrupting the accepted question.
            await ready.wait()
            raise
        # Keep the physical ADC running through speech playback. Each turn gets
        # a fresh strict subscriber and never consumes the monitor's queued echo.
        await asyncio.wait([dialog])

    async def _monitor(self):
        while self.mod.cfg.get("wake_enabled"):
            try:
                caps = self.pipe.capabilities()
                mode = caps["wake"]["mode"]
                if not self.audio or mode == "ptt" or caps["asr"]["mode"] == "none" or self.session:
                    await asyncio.sleep(1)
                    continue
                async with self.audio.capture(mode="mono", strict=False) as sub:
                    self._monitoring = asyncio.current_task()
                    background = deque(maxlen=40)
                    recent = deque(maxlen=24)  # up to 1.92 s of 80 ms KWS input
                    last = None
                    buf = bytearray()
                    while not self.session:
                        seq, chunk = await sub.read_frame()
                        if self.pipe.speech_pending or self.mod._turn_tasks:
                            buf.clear()
                            recent.clear()
                            background.clear()
                            self._reset_wake = True
                            continue
                        if last is None or seq != last + 1:
                            recent.clear()
                            buf.clear()
                            background.clear()
                            self._reset_wake = True
                        last = seq
                        buf.extend(chunk)
                        if len(buf) < 2560:
                            continue
                        label = self.mod.cfg.get("wake_keyword", "小鸭小鸭")
                        if self.mod.cfg.get("adaptive_speech_threshold") is True:
                            background.append(ac_rms(buf))
                        else:
                            background.clear()
                        batch = bytes(buf)
                        recent.append(batch)
                        hit = await self.pipe.runtime.wake(batch, label, self._reset_wake, mode)
                        buf.clear()
                        self._reset_wake = False
                        if (hit and not self.session and not self.pipe.speech_pending and not self.mod._turn_tasks and
                                label == self.mod.cfg.get("wake_keyword", "小鸭小鸭")):
                            self._wake_threshold = (_speech_threshold(background)
                                                    if self.mod.cfg.get("adaptive_speech_threshold") is True
                                                    else _DEFAULT_SPEECH_RMS)
                            self.mod.log.info("voice.wake detected speech_threshold=%.0f", self._wake_threshold)
                            self.mod.emit("ai.wake", {"label": label})
                            handoff = (_WakeHandoff(sub, seq, b"".join(recent))
                                       if caps["asr"]["mode"] == "sherpa" else None)
                            await self._start_wake_dialog(handoff)
                            break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._monitoring = None
                self.last_error = str(exc)
                await asyncio.sleep(3)
            finally:
                if self._monitoring is asyncio.current_task():
                    self._monitoring = None

    async def stop(self):
        monitor, self.monitor = self.monitor, None
        if monitor:
            monitor.cancel()
        task = self._cancel()
        await asyncio.gather(*(t for t in (monitor, task) if t), return_exceptions=True)
