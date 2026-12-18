"""The process owning microphone/speaker PCM. Users receive frames or submit audio."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import io
import os
import threading
import wave

from .errors import ZeluxError
from .host_audio_pcm import AlsaPCM, Converter, Route, validate_format
from .host_audio_stream import Capture, Mixer, Subscription


class HostAudio:
    def __init__(self, resolve_route, socket_path=None, *, pcm_factory=AlsaPCM):
        self._resolve = resolve_route
        self._factory = pcm_factory
        self._capture = None
        self._capture_gate = asyncio.Lock()
        self._state_lock = threading.Lock()
        self._errors = {}
        self._mixer = Mixer(pcm_factory, self._report)
        self._dialog = False
        self._closed = False
        self._start_error = None
        self._server = None
        self._socket_path = (os.environ.get("ZELUX_AUDIO_SOCKET", "/run/zelux-audio/audio.sock")
                             if socket_path is None else socket_path)

    def _report(self, direction, error):
        with self._state_lock:
            self._errors[direction] = str(error) if error is not None else ""

    async def _route(self, direction):
        if self._closed:
            raise ZeluxError("音频模块已关闭", "unavailable")
        if self._socket_path and self._server is None:
            raise self._start_error or ZeluxError("主控音频服务尚未就绪", "not_ready")
        try:
            return Route.from_config(await self._resolve(direction))
        except Exception as error:
            self._report(direction, error)
            raise

    async def start(self):
        if self._closed:
            raise ZeluxError("音频模块已关闭", "unavailable")
        if self._socket_path and self._server is None:
            from .host_audio_ipc import AudioSocket
            server = AudioSocket(self, self._socket_path)
            try:
                await server.start()
            except (ZeluxError, OSError) as exc:
                self._start_error = (exc if isinstance(exc, ZeluxError) else
                                     ZeluxError(f"音频接口启动失败：{exc}", "unavailable"))
                for direction in ("capture", "playback"):
                    self._report(direction, self._start_error)
                raise
            if self._start_error is not None:
                with self._state_lock:
                    self._errors.clear()
            self._start_error = None
            self._server = server

    def status(self):
        with self._state_lock:
            errors = dict(self._errors)
        with self._mixer.cv:
            playing = [job.kind for job in self._mixer.jobs.values()]
        return {
            "capture_active": self._capture is not None and self._capture.thread.is_alive(),
            "playback_active": bool(playing), "speaking": "speech" in playing,
            "dialog_active": self._dialog,
            **{name + "_available": (not errors[name] if name in errors else None)
               for name in ("capture", "playback")},
            **{name + "_error": errors.get(name) or None for name in ("capture", "playback")},
            "ipc_ready": self._server is not None,
        }

    def set_dialog_active(self, active):
        self._dialog = bool(active)
        if active:
            self.cancel("test")

    async def _retire_capture(self, cap, reason):
        cap.stop(ZeluxError(reason, "cancelled"))
        # Opening a replacement while the previous thread is still closing
        # would momentarily give two PCM handles, or fail with device busy.
        await asyncio.to_thread(cap.thread.join, 2.0)
        if cap.thread.is_alive():
            raise ZeluxError("麦克风尚未释放", "busy")
        if self._capture is cap:
            self._capture = None

    @asynccontextmanager
    async def reconfigure_capture(self, force=False):
        async with self._capture_gate:
            if self._dialog:
                raise ZeluxError("对话使用麦克风中，请先结束本轮", "busy")
            if self._capture is not None:
                if not force:
                    raise ZeluxError("麦克风仍有订阅者", "busy")
                await self._retire_capture(self._capture, "录音路由变更，请重新订阅")
            try:
                yield
            finally:
                with self._state_lock:
                    self._errors.pop("capture", None)

    @asynccontextmanager
    async def capture(self, mode="mono", strict=True, *, handoff=None):
        if mode not in ("native", "mono"):
            raise ZeluxError("未知录音格式", "invalid")
        sub = Subscription(mode, strict)
        cap = None
        try:
            async with self._capture_gate:
                if self._closed:
                    raise ZeluxError("音频模块已关闭", "unavailable")
                cap = self._capture
                if cap is not None and cap.stopping.is_set():
                    await self._retire_capture(cap, "录音已中断")
                    cap = None
                if cap is None:
                    if handoff is not None:
                        raise ZeluxError("唤醒后录音源已断开，请重说", "overrun")
                    route = await self._route("capture")
                    cap = self._capture = Capture(route, self._factory, sub, self._report)
                    cap.thread.start()
                else:
                    cap.add(sub, handoff)
                await asyncio.wait_for(asyncio.shield(cap.ready), 2.0)
                sub.rate = cap.route.rate if mode == "native" else 16000
                sub.channels = cap.route.channels if mode == "native" else 1
            yield sub
        finally:
            if cap is not None:
                async with self._capture_gate:
                    if cap is self._capture and cap.remove(sub):
                        await self._retire_capture(cap, "录音已结束")

    def cancel(self, kind=None):
        return self._mixer.cancel(kind=kind)

    def speech_level(self, since=0.0):
        """Read local speech emitted by jobs started since a monotonic timestamp."""
        return self._mixer.speech_level(since)

    async def _begin(self, rate, channels, kind, on_started):
        validate_format(rate, channels)
        if kind not in ("effect", "speech", "music", "test"):
            raise ZeluxError("未知播放类型", "invalid")
        route = await self._route("playback")
        if kind == "test" and (self._dialog or self.status()["speaking"]):
            raise ZeluxError("正在对话，扬声器忙", "busy")
        job = self._mixer.begin(route, kind, on_started)
        try:
            await asyncio.wait_for(asyncio.shield(job.ready), 2.0)
            return job
        except BaseException:
            self._mixer.cancel(ident=job.id)
            raise

    async def _feed(self, job, source, rate, channels):
        converter = Converter(rate, channels, job.route.rate, job.route.channels)
        width = channels * 2
        carry = b""
        async for chunk in source:
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise ZeluxError("播放源未提供 PCM 字节", "invalid")
            view = memoryview(chunk)
            while view:
                block = carry + bytes(view[:8192])
                view = view[8192:]
                aligned = len(block) // width * width
                carry = block[aligned:]
                if aligned:
                    data = await asyncio.to_thread(converter.convert, block[:aligned])
                    await self._mixer.put(job, data)
        if carry:
            raise ZeluxError("播放源结束于半个 PCM 帧", "invalid")
        self._mixer.end(job)

    async def _finish_stream(self, job, source, rate, channels):
        producer = asyncio.create_task(self._feed(job, source, rate, channels))
        try:
            completed, _ = await asyncio.wait((producer, job.done), return_when=asyncio.FIRST_COMPLETED)
            if producer in completed:
                producer.result()
            await asyncio.shield(job.done)
        finally:
            self._mixer.cancel(ident=job.id)
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)

    async def play_stream(self, chunks, rate, channels, kind="effect", on_started=None):
        job = await self._begin(rate, channels, kind, on_started)
        # The local IPC socket also accepts a caller-supplied kind for ducking.
        # Only in-process speech participates in expressive motion.
        if kind == "speech":
            job.track_speech()
        await self._finish_stream(job, chunks, rate, channels)

    async def play_pcm(self, pcm, rate, channels, kind="effect", on_started=None):
        async def source():
            yield pcm
        await self.play_stream(source(), rate, channels, kind, on_started)

    async def play_wav(self, wav_bytes, kind="speech", on_started=None):
        try:
            wav = wave.open(io.BytesIO(wav_bytes), "rb")
        except (ValueError, EOFError, wave.Error) as error:
            raise ZeluxError("无法读取 WAV 音频", "invalid") from error
        with wav:
            if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise ZeluxError("WAV 需包含 16 位线性 PCM", "invalid")

            async def source():
                while data := wav.readframes(4096):
                    yield data

            await self.play_stream(source(), wav.getframerate(), wav.getnchannels(), kind, on_started)

    async def close(self):
        self._closed = True
        self._mixer.close()
        if self._server is not None:
            await self._server.close()
            self._server = None
        async with self._capture_gate:
            if self._capture is not None:
                await self._retire_capture(self._capture, "音频模块已关闭")
        if self._mixer.thread is not None:
            await asyncio.to_thread(self._mixer.thread.join, 2.0)
