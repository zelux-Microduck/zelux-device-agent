"""Decode speech and music for the host PCM owner. Decoders only write to pipes."""
from __future__ import annotations

import asyncio
from array import array
from concurrent.futures import Future
from contextlib import aclosing
from pathlib import Path
import shutil
import wave

from .errors import ZeluxError


async def _reap(proc):
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        # communicate drains a pipe even if the reader has been cancelled.
        await proc.communicate()


async def render(command, data=None, timeout=35):
    proc = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE if data is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        result, _ = await asyncio.wait_for(proc.communicate(data), timeout)
        if proc.returncode:
            raise ZeluxError(f"{Path(command[0]).name} 合成或解码失败", "failed")
        return result
    finally:
        await _reap(proc)


async def speak_espeak(text: str, audio, *, on_started=None) -> bool:
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        return False
    if audio is None:
        raise ZeluxError("主控音频服务不可用", "unavailable")
    wav = await render([exe, "--stdout", "-v", "zh", "--", text], timeout=12)
    await audio.play_wav(wav, kind="speech", on_started=on_started)
    return True


class MusicTrack:
    """Thread-safe controls used by synchronous skill handlers."""

    def __init__(self, audio, loop, path, volume):
        self.audio = audio
        self.loop = loop
        self.volume = volume
        self.paused = False
        self.started = Future()
        self.done = asyncio.run_coroutine_threadsafe(self._play(Path(path)), loop)
        self.done.add_done_callback(self._finished)

    def _started(self):
        if not self.started.done():
            self.started.set_result(None)

    def _finished(self, future):
        if not self.started.done():
            exc = future.exception() if not future.cancelled() else None
            self.started.set_exception(exc or ZeluxError("音乐未开始播放", "unavailable"))

    def wait(self, timeout=None):
        try:
            self.done.result(timeout)
            return 0
        except TimeoutError:
            raise
        except Exception:
            return 1

    def terminate(self):
        self.done.cancel()

    def set_pause(self, on):
        self.loop.call_soon_threadsafe(setattr, self, "paused", bool(on))

    def set_volume(self, volume):
        self.loop.call_soon_threadsafe(setattr, self, "volume", max(0, min(100, volume)))

    async def _controlled(self, chunks):
        async for data in chunks:
            while self.paused:
                await asyncio.sleep(0.04)
            if self.volume < 100:
                samples = array("h")
                samples.frombytes(data)
                data = array("h", (v * self.volume // 100 for v in samples)).tobytes()
            yield data

    async def _play(self, path):
        if path.suffix.lower() == ".wav":
            with wave.open(str(path), "rb") as wav:
                if wav.getsampwidth() == 2 and wav.getnchannels() in (1, 2):
                    async def frames():
                        while data := await asyncio.to_thread(wav.readframes, 960):
                            yield data
                    await self.audio.play_stream(self._controlled(frames()), wav.getframerate(),
                                                 wav.getnchannels(), kind="music", on_started=self._started)
                    return
        cmd = shutil.which("ffmpeg")
        if not cmd:
            raise ZeluxError("该音轨需要安装 ffmpeg 进行解码", "unsupported")
        proc = await asyncio.create_subprocess_exec(
            cmd, "-nostdin", "-v", "error", "-i", str(path), "-vn", "-f", "s16le",
            "-ar", "48000", "-ac", "2", "pipe:1", stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        async def decoded():
            carry = b""
            while chunk := await proc.stdout.read(3840):
                data = carry + chunk
                end = len(data) // 4 * 4
                carry = data[end:]
                if end:
                    yield data[:end]
            if carry or await proc.wait():
                raise ZeluxError("音乐解码失败", "failed")
        try:
            async with aclosing(self._controlled(decoded())) as stream:
                await self.audio.play_stream(stream, 48000, 2, kind="music", on_started=self._started)
        finally:
            await _reap(proc)
