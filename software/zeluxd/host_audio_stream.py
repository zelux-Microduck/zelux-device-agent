"""Bounded capture fan-out and shared playback mixer for HostAudio."""
from __future__ import annotations

import asyncio
from array import array
from collections import deque
import logging
import math
import threading
import time
import uuid

from .errors import ZeluxError
from .host_audio_pcm import Converter, encoded, samples

_ZERO_STREAM_SECONDS = 20
log = logging.getLogger(__name__)


def _input_is_zero(data, route):
    # Inspect native S16 samples, before mixing or decimation can cancel a signal.
    if route.channels == 2 and route.channel != "mix":
        channel_index = 0 if route.channel == "left" else 1
        return not any(memoryview(data).cast("h")[channel_index::2])
    return not any(data)


class Subscription:
    def __init__(self, mode, strict, limit=25):
        self.mode = mode
        self.strict = strict
        self.limit = limit
        self.frames = deque()
        self.lock = threading.Lock()
        self.loop = asyncio.get_running_loop()
        self.wake = asyncio.Event()
        self.error = None

    def put(self, seq, pcm):
        with self.lock:
            if self.error is not None:
                return
            notify = not self.frames
            if len(self.frames) >= self.limit:
                if self.strict:
                    self.frames.clear()
                    self.error = ZeluxError("录音消费者丢帧，请重说本轮语音", "overrun")
                    notify = True
                else:
                    self.frames.popleft()
            if self.error is None:
                self.frames.append((seq, pcm))
        if notify:
            self.loop.call_soon_threadsafe(self.wake.set)

    def fail(self, exc):
        with self.lock:
            if self.error is None:
                self.error = exc
            self.frames.clear()
        self.loop.call_soon_threadsafe(self.wake.set)

    async def read_frame(self):
        while True:
            with self.lock:
                if self.error is not None:
                    raise self.error
                if self.frames:
                    return self.frames.popleft()
                self.wake.clear()
            await self.wake.wait()

    async def read(self):
        return (await self.read_frame())[1]

    def __aiter__(self):
        return self

    __anext__ = read


def complete(future, error=None):
    if future.done():
        return
    if error is None:
        future.set_result(None)
    else:
        future.set_exception(error)
        # A disconnected caller can abandon a future before it is awaited.
        future.exception()


class Capture:
    def __init__(self, route, factory, subscriber, report):
        self.route = route
        self.factory = factory
        self.report = report
        self.subscribers = {subscriber}
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.loop = asyncio.get_running_loop()
        self.ready = self.loop.create_future()
        self.thread = threading.Thread(target=self.run, name="zelux-audio-capture", daemon=True)

    def add(self, sub, handoff=None):
        with self.lock:
            if self.stopping.is_set():
                raise ZeluxError("录音设备正在恢复，请再试", "unavailable")
            if len(self.subscribers) >= 32:
                raise ZeluxError("录音订阅已满", "busy")
            if handoff is not None:
                previous, last_seq = handoff
                if previous not in self.subscribers or previous.mode != sub.mode:
                    raise ZeluxError("录音源已切换，请重说", "overrun")
                with previous.lock:
                    if previous.error is not None:
                        raise previous.error
                    for expected, (seq, pcm) in enumerate(previous.frames, last_seq + 1):
                        if seq != expected:
                            raise ZeluxError("唤醒到录音期间丢帧，请重说", "overrun")
                        sub.put(seq, pcm)
            self.subscribers.add(sub)

    def remove(self, sub):
        with self.lock:
            self.subscribers.discard(sub)
            return not self.subscribers

    def stop(self, reason):
        self.stopping.set()
        with self.lock:
            for sub in self.subscribers:
                sub.fail(reason)

    def run(self):
        raw = None
        try:
            raw = self.factory(self.route, "capture")
            self.report("capture", None)
            self.loop.call_soon_threadsafe(complete, self.ready)
            route = self.route
            converter = Converter(route.rate, route.channels, 16000, 1, route.channel)
            seq = 0
            zero_frames = 0
            recovering = False
            clock = time.monotonic()
            while not self.stopping.is_set():
                data = raw.read(route.rate // 50, self.stopping.is_set)
                if _input_is_zero(data, route):
                    zero_frames += len(data) // (2 * route.channels)
                else:
                    zero_frames = 0
                    if recovering:
                        recovering = False
                        self.report("capture", None)
                        log.info("Microphone signal recovered on %s (%s)", route.device, route.channel)
                if zero_frames >= route.rate * _ZERO_STREAM_SECONDS:
                    error = ZeluxError("麦克风持续返回全零采样，正在重新打开录音设备", "silent_stream")
                    with self.lock:
                        for sub in self.subscribers:
                            if sub.strict:
                                sub.fail(error)
                    self.report("capture", error)
                    log.warning("Reopening silent microphone on %s (%s)", route.device, route.channel)
                    raw.close()
                    raw = None
                    if self.stopping.is_set():
                        break
                    raw = self.factory(route, "capture")
                    converter = Converter(route.rate, route.channels, 16000, 1, route.channel)
                    zero_frames = 0
                    recovering = True
                    seq += 1  # wake and other observers see a discontinuity
                    clock = time.monotonic()
                    continue
                mono = converter.convert(data)
                # Adding a strict subscriber and replaying the monitor backlog must
                # see the same publication boundary as this frame.
                with self.lock:
                    for sub in self.subscribers:
                        sub.put(seq, data if sub.mode == "native" else mono)
                seq += 1
                # On a real hardware PCM, readi/wait already follows the
                # ADC clock. Always drain queued hardware periods immediately.
                if getattr(raw, "hardware_clocked", False):
                    continue
                # Virtual PCMs can return immediately forever. Allow a buffer
                # of catch-up while bounding the long-term production rate.
                now = time.monotonic()
                seconds = len(data) / (2 * route.channels * route.rate)
                clock = max(clock, now - 0.32) + seconds
                ahead = clock - now - 0.04
                if ahead > 0:
                    self.stopping.wait(ahead)
        except Exception as error:
            if not self.stopping.is_set():
                log.warning("Microphone capture failed on %s: %s", self.route.device, error)
                self.report("capture", error)
                self.stop(error)
            self.loop.call_soon_threadsafe(complete, self.ready, error)
        finally:
            if raw is not None:
                raw.close()


class Playback:
    """One physical output and a small independent PCM buffer per producer."""

    def __init__(self, route, kind, on_started):
        self.id = uuid.uuid4().hex
        self.route = route
        self.kind = kind
        self.on_started = on_started
        loop = asyncio.get_running_loop()
        self.ready = loop.create_future()
        self.done = loop.create_future()
        self.space = asyncio.Event()
        self.capacity = (route.rate // 5) * route.channels * 2
        self.buf = bytearray()
        self.eof = False
        self.last_frame = 0
        self.created_at = time.monotonic()
        self.speech_levels = None
        self.error = None
        self.waiting = False

    def track_speech(self):
        # Called before the first put. Cover the PCM delay and the RMS window.
        self.speech_levels = deque(maxlen=32)


def mix(parts):
    if len(parts) == 1 and parts[0][1] == 1:
        return parts[0][0]
    count = max(len(buf) for buf, _ in parts) // 2
    sums = [0] * count
    for buf, divisor in parts:
        for i, sample in enumerate(samples(buf)):
            sums[i] += sample // divisor
    return encoded(array("h", (max(-32768, min(32767, s)) for s in sums)))


class Mixer:
    def __init__(self, factory, report):
        self.factory = factory
        self.report = report
        self.cv = threading.Condition()
        self.jobs = {}
        self.thread = None
        self.loop = None
        self.closed = False

    def speech_level(self, since):
        """Peak normalized RMS of the last 40 ms on the playback clock."""
        with self.cv:
            now = time.monotonic()
            return max((level for job in self.jobs.values()
                        if job.speech_levels and job.created_at >= since
                        for stamp, level in job.speech_levels
                        if now - 0.040 <= stamp <= now), default=0.0)

    def begin(self, route, kind, on_started=None):
        with self.cv:
            if self.closed:
                raise ZeluxError("音频模块已关闭", "unavailable")
            if len(self.jobs) >= 12:
                raise ZeluxError("播放请求过多", "busy")
            if any(job.route != route for job in self.jobs.values()):
                raise ZeluxError("另一条音频输出路由正在播放", "busy")
            job = Playback(route, kind, on_started)
            self.jobs[job.id] = job
            self.loop = asyncio.get_running_loop()
            if self.thread is None:
                self.thread = threading.Thread(target=self.run, name="zelux-audio-playback", daemon=True)
                self.thread.start()
            self.cv.notify_all()
            return job

    def _finish(self, job, error=None):
        if self.jobs.pop(job.id, None) is None:
            return
        job.error = error
        self.loop.call_soon_threadsafe(complete, job.ready, error)
        self.loop.call_soon_threadsafe(complete, job.done, error)
        self.loop.call_soon_threadsafe(job.space.set)
        self.cv.notify_all()

    def cancel(self, kind=None, ident=None):
        with self.cv:
            jobs = [job for job in self.jobs.values()
                    if (kind is None or kind == job.kind) and (ident is None or ident == job.id)]
            for job in jobs:
                self._finish(job, ZeluxError("播放已取消", "cancelled"))
            return len(jobs)

    async def put(self, job, data):
        view = memoryview(data)
        while view:
            with self.cv:
                if job.id not in self.jobs:
                    raise job.error or ZeluxError("播放已经结束", "cancelled")
                n = min(job.capacity - len(job.buf), len(view))
                if n:
                    job.buf.extend(view[:n])
                    view = view[n:]
                    self.cv.notify_all()
                    continue
                job.space.clear()
                job.waiting = True
            await job.space.wait()

    def end(self, job):
        with self.cv:
            job.eof = True
            self.cv.notify_all()

    def _interrupted(self):
        with self.cv:
            return self.closed or not self.jobs

    def run(self):
        # Idle sessions release the PCM; retain only the inexpensive worker
        # while the Agent is alive. Capture and playback never wait on each other.
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or bool(self.jobs))
                if self.closed:
                    return
                route = next(iter(self.jobs.values())).route
            raw = None
            try:
                raw = self.factory(route, "playback")
                self.report("playback", None)
                self._stream(raw, route)
            except Exception as exc:
                if not isinstance(exc, InterruptedError):
                    self.report("playback", exc)
                    with self.cv:
                        for job in list(self.jobs.values()):
                            if job.route == route:
                                self._finish(job, exc)
            finally:
                if raw is not None:
                    raw.close()

    def _stream(self, raw, route):
        width = route.channels * 2
        block = (route.rate // 100) * width
        written = 0
        played = 0
        while True:
            with self.cv:
                jobs = [job for job in self.jobs.values() if job.route == route]
                if self.closed or not jobs:
                    return
                speech = any(job.kind == "speech" for job in jobs)
                parts = []
                voiced = []
                first_blocks = []
                draining = False
                for job in jobs:
                    if not job.ready.done():
                        self.loop.call_soon_threadsafe(complete, job.ready)
                    if job.buf:
                        data = bytes(job.buf[:block])
                        del job.buf[:len(data)]
                        if job.waiting:
                            job.waiting = False
                            self.loop.call_soon_threadsafe(job.space.set)
                        parts.append((data, 4 if speech and job.kind == "music" else 1))
                        if job.speech_levels is not None:
                            voiced.append((job, data))
                        if job.on_started is not None:
                            first_blocks.append(job)
                        job.last_frame = written + len(data) // width
                    elif job.eof:
                        if job.last_frame <= played:
                            self._finish(job)
                        else:
                            draining = True
                if not parts and not draining:
                    # Producers can be idle while a network decoder buffers.
                    if self.jobs:
                        self.cv.wait(timeout=0.05)
                    continue
            if parts:
                pcm = mix(parts)
                raw.write(pcm, self._interrupted)
                for job in first_blocks:
                    self.loop.call_soon_threadsafe(job.on_started)
                    job.on_started = None
                start_frame = written
                written += len(pcm) // width
                played = written - raw.delay()
                if voiced:
                    # Timestamp the first frame of the block, not the producer's
                    # enqueue time. Music and effects never enter the meter.
                    stamp = time.monotonic() + (start_frame - played) / route.rate
                    for job, data in voiced:
                        values = samples(data)
                        level = math.sqrt(sum(v * v for v in values) / len(values)) / 32768
                        with self.cv:
                            job.speech_levels.append((stamp, level))
            else:
                raw.drain(self._interrupted)
                played = written

    def close(self):
        with self.cv:
            self.closed = True
            self.cancel()
            self.cv.notify_all()
