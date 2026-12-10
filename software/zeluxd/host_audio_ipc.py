"""Local robotd PCM transport. Each socket carries exactly one stream."""
from __future__ import annotations

import asyncio
import errno
import json
import math
import os
from pathlib import Path
import socket
import stat
import struct

from .errors import ZeluxError
from .host_audio_pcm import samples


async def _reply(writer, **fields):
    writer.write(json.dumps(fields, ensure_ascii=False).encode() + b"\n")
    await asyncio.wait_for(writer.drain(), 1.0)


class AudioSocket:
    """v1: JSON line handshake; capture is raw PCM, play uses u32be length frames.

    Zero length ends playback and requests a drained acknowledgement. Closing
    early discards it. No path or device names are accepted from clients.
    """

    def __init__(self, audio, path):
        self.audio = audio
        self.path = Path(path)
        self.server = None
        self.connections = set()
        self.ipc_jobs = set()
        self.identity = None
        self.closing = False
        self.owner_lock = None

    async def start(self):
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            lock_path = self.path.with_name(self.path.name + ".lock")
            self.owner_lock = os.open(lock_path, os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_RDWR, 0o600)
            try:
                fcntl.flock(self.owner_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ZeluxError("音频接口已有服务监听", "busy") from exc
            try:
                sock.bind(str(self.path))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE or not stat.S_ISSOCK(self.path.lstat().st_mode):
                    raise
                # Recover a stale socket left by SIGKILL. Never remove a live
                # listener or an unrelated file at this pathname.
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.settimeout(0.1)
                    if probe.connect_ex(str(self.path)) != errno.ECONNREFUSED:
                        raise ZeluxError("音频接口已有服务监听", "busy") from exc
                self.path.unlink()
                sock.bind(str(self.path))
            self.identity = (self.path.stat().st_dev, self.path.stat().st_ino)
            os.chmod(self.path, 0o660)
            import grp
            try:
                gid = grp.getgrnam("robot").gr_gid
            except KeyError:
                gid = os.getegid()
            if gid in {os.getegid(), *os.getgroups()} or os.geteuid() == 0:
                os.chown(self.path, -1, gid)
            self.server = await asyncio.start_unix_server(self._connection, sock=sock, limit=4096)
        except BaseException:
            sock.close()
            self._unlink()
            raise

    def _unlink(self):
        try:
            value = self.path.lstat()
            if self.identity == (value.st_dev, value.st_ino):
                self.path.unlink()
        except FileNotFoundError:
            pass
        finally:
            if self.owner_lock is not None:
                os.close(self.owner_lock)
                self.owner_lock = None

    async def close(self):
        self.closing = True
        self.server.close()
        clients = tuple(self.connections)
        for task in clients:
            task.cancel()
        await asyncio.gather(*clients, return_exceptions=True)
        await self.server.wait_closed()
        self._unlink()

    async def _connection(self, reader, writer):
        task = asyncio.current_task()
        acknowledged = False
        try:
            if self.closing:
                return
            if len(self.connections) >= 32:
                raise ZeluxError("音频连接已满", "busy")
            self.connections.add(task)
            line = await asyncio.wait_for(reader.readline(), 2.0)
            if not line.endswith(b"\n"):
                raise ZeluxError("音频请求头不完整", "invalid")
            header = json.loads(line)
            if not isinstance(header, dict) or type(header.get("v")) is not int or header["v"] != 1:
                raise ZeluxError("不支持的音频协议版本", "invalid")
            op = header.get("op")
            if op == "cancel":
                ident = header.get("id")
                if not isinstance(ident, str):
                    raise ZeluxError("音频取消请求缺少播放 ID", "invalid")
                count = self.audio._mixer.cancel(ident=ident) if ident in self.ipc_jobs else 0
                await _reply(writer, ok=True, cancelled=bool(count))
            elif op == "levels":
                # Expose only numerical levels for the physical ADC channels.
                await _reply(writer, ok=True, **await asyncio.wait_for(self._levels(), 4.0))
            elif op == "capture":
                if (header.get("rate", 16000), header.get("channels", 1), header.get("format", "s16le")) != (16000, 1, "s16le"):
                    raise ZeluxError("音频订阅格式为 16 kHz 单声道 S16LE", "invalid")
                async with self.audio.capture(strict=False) as sub:
                    await _reply(writer, ok=True, rate=16000, channels=1, format="s16le")
                    acknowledged = True
                    await self._capture(reader, writer, sub)
            elif op == "play":
                if header.get("format", "s16le") != "s16le":
                    raise ZeluxError("不支持的音频采样格式", "invalid")
                rate, channels = header.get("rate"), header.get("channels")
                job = await self.audio._begin(rate, channels, header.get("kind", "effect"), None)
                self.ipc_jobs.add(job.id)
                try:
                    await _reply(writer, ok=True, id=job.id)
                    await self._play(reader, job, rate, channels)
                    await _reply(writer, ok=True)
                finally:
                    self.audio._mixer.cancel(ident=job.id)
                    self.ipc_jobs.discard(job.id)
            else:
                raise ZeluxError("未知音频请求", "unsupported")
        except (ConnectionError, EOFError):
            pass
        except Exception as error:
            # Only raw capture frames may follow its success reply.
            if not acknowledged and not writer.is_closing():
                try:
                    await _reply(writer, ok=False, code=getattr(error, "code", "failed"), error=str(error))
                except (OSError, asyncio.TimeoutError):
                    pass
        finally:
            self.connections.discard(task)
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), 1.0)
            except (OSError, asyncio.TimeoutError):
                pass

    async def _capture(self, reader, writer, sub):
        async def send():
            async for data in sub:
                writer.write(data)
                await asyncio.wait_for(writer.drain(), 1.0)

        await _until_disconnect(send(), reader.read(1))

    async def _levels(self):
        async with self.audio.capture(mode="native", strict=True) as sub:
            squares = [0] * sub.channels
            peak = [0] * sub.channels
            count = 0
            while count < sub.rate:
                data = samples(await sub.read())
                for channel in range(sub.channels):
                    track = data[channel::sub.channels]
                    squares[channel] += sum(value * value for value in track)
                    peak[channel] = max(peak[channel], abs(min(track)), abs(max(track)))
                count += len(data) // sub.channels
            return {
                "rate": sub.rate, "channels": sub.channels, "format": "s16le", "frames": count,
                "tracks": [{"channel": index + 1, "rms": round(math.sqrt(total / count), 2),
                            "peak": peak[index]} for index, total in enumerate(squares)],
            }

    async def _play(self, reader, job, rate, channels):
        finished = asyncio.Event()

        async def frames():
            while True:
                size = struct.unpack(">I", await asyncio.wait_for(reader.readexactly(4), 10.0))[0]
                if size == 0:
                    finished.set()
                    return
                if size > 65536 or size % (channels * 2):
                    raise ZeluxError("音频数据帧长度无效", "invalid")
                yield await asyncio.wait_for(reader.readexactly(size), 2.0)

        async def after_end():
            await finished.wait()
            return await reader.read(1)

        await _until_disconnect(self.audio._finish_stream(job, frames(), rate, channels), after_end())


async def _until_disconnect(operation, peer):
    work = asyncio.create_task(operation)
    disconnected = asyncio.create_task(peer)
    try:
        done, _ = await asyncio.wait((work, disconnected), return_when=asyncio.FIRST_COMPLETED)
        if work in done:
            return work.result()
        raise ConnectionResetError("音频客户端已离开")
    finally:
        for task in (work, disconnected):
            task.cancel()
        await asyncio.gather(work, disconnected, return_exceptions=True)
