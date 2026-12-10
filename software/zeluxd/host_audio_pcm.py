"""Small in-process ALSA PCM binding. Handles stay on their opening worker thread."""
from __future__ import annotations

import ctypes as C
import errno
import sys
import time
from array import array
from dataclasses import dataclass
from functools import lru_cache

from .errors import ZeluxError


@dataclass(frozen=True)
class Route:
    device: str
    rate: int
    channels: int
    channel: str = "mix"

    @classmethod
    def from_config(cls, config):
        if config is None:
            config = {"device": "default"}
        if not isinstance(config, dict) or not config.get("device"):
            raise ZeluxError("所选设备缺少音频 PCM 路由", "not_ready")
        route = cls(config["device"], config.get("rate", 48000),
                    config.get("channels", 2), config.get("channel", "mix"))
        if not isinstance(route.device, str) or not route.device or "\x00" in route.device:
            raise ZeluxError("音频设备名称无效", "invalid")
        validate_format(route.rate, route.channels)
        if route.channel not in ("left", "right", "mix"):
            raise ZeluxError("录音声道配置无效", "invalid")
        return route


def validate_format(rate, channels):
    if type(rate) is not int or not 8000 <= rate <= 96000 or type(channels) is not int or channels not in (1, 2):
        raise ZeluxError("音频格式需要 8–96 kHz、单声道或双声道的 S16LE PCM", "invalid")


@lru_cache(maxsize=1)
def _asound():
    try:
        lib = C.CDLL("libasound.so.2")
    except OSError as exc:
        raise ZeluxError("无法加载 ALSA 运行库 libasound.so.2", "unavailable") from exc
    p, i, u = C.c_void_p, C.c_int, C.c_uint
    signatures = {
        "open": (i, [C.POINTER(p), C.c_char_p, i, i]),
        "type": (i, [p]),
        "set_params": (i, [p, i, i, u, u, i, u]),
        "hw_params_malloc": (i, [C.POINTER(p)]),
        "hw_params_free": (None, [p]),
        "hw_params_any": (i, [p, p]),
        "hw_params_set_access": (i, [p, p, i]),
        "hw_params_set_format": (i, [p, p, i]),
        "hw_params_set_channels": (i, [p, p, u]),
        "hw_params_set_rate": (i, [p, p, u, i]),
        "hw_params_set_period_time_near": (i, [p, p, C.POINTER(u), C.POINTER(i)]),
        "hw_params_set_buffer_time_near": (i, [p, p, C.POINTER(u), C.POINTER(i)]),
        "hw_params": (i, [p, p]),
        "readi": (C.c_long, [p, p, C.c_ulong]),
        "writei": (C.c_long, [p, p, C.c_ulong]),
        "wait": (i, [p, i]),
        "prepare": (i, [p]),
        "start": (i, [p]),
        "state": (i, [p]),
        "delay": (i, [p, C.POINTER(C.c_long)]),
        "drain": (i, [p]),
        "drop": (i, [p]),
        "close": (i, [p]),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(lib, "snd_pcm_" + name)
        fn.argtypes, fn.restype = args, result
    lib.snd_strerror.argtypes, lib.snd_strerror.restype = [i], C.c_char_p
    return lib


class AlsaPCM:
    """Non-blocking S16_LE, interleaved I/O. A stalled device cannot strand shutdown."""

    def __init__(self, route, direction):
        self.lib = _asound()
        self.route = route
        self.handle = C.c_void_p()
        self.width = 2 * route.channels
        self._check(self.lib.snd_pcm_open(C.byref(self.handle), route.device.encode(),
                                         int(direction == "capture"), 1))  # SND_PCM_NONBLOCK
        try:
            if direction == "capture":
                self._configure_capture()
                self.hardware_clocked = self.lib.snd_pcm_type(self.handle) == 0  # SND_PCM_TYPE_HW
                self._check(self.lib.snd_pcm_start(self.handle))
            else:
                self._check(self.lib.snd_pcm_set_params(self.handle, 2, 3, route.channels,
                                                       route.rate, 1, 40000))
        except BaseException:
            self.close()
            raise

    def _configure_capture(self):
        # Keep 20 ms delivery while allowing a busy board to catch up. The
        # one-call set_params chooses a period near 1/4 of its buffer, which
        # ties capture wakeup latency to how much scheduler jitter it tolerates.
        params = C.c_void_p()
        self._check(self.lib.snd_pcm_hw_params_malloc(C.byref(params)))
        pcm = self.handle
        try:
            self._check(self.lib.snd_pcm_hw_params_any(pcm, params))
            self._check(self.lib.snd_pcm_hw_params_set_access(pcm, params, 3))  # RW_INTERLEAVED
            self._check(self.lib.snd_pcm_hw_params_set_format(pcm, params, 2))  # S16_LE
            self._check(self.lib.snd_pcm_hw_params_set_channels(pcm, params, self.route.channels))
            self._check(self.lib.snd_pcm_hw_params_set_rate(pcm, params, self.route.rate, 0))
            period = C.c_uint(20000)
            buffer_time = C.c_uint(320000)
            self._check(self.lib.snd_pcm_hw_params_set_period_time_near(pcm, params, C.byref(period), None))
            self._check(self.lib.snd_pcm_hw_params_set_buffer_time_near(pcm, params, C.byref(buffer_time), None))
            self._check(self.lib.snd_pcm_hw_params(pcm, params))
        finally:
            self.lib.snd_pcm_hw_params_free(params)

    def _check(self, result):
        if result < 0:
            message = self.lib.snd_strerror(result).decode(errors="replace")
            raise ZeluxError(f"ALSA {self.route.device}: {message}", "hardware")
        return result

    def _retry(self, result, interrupted, deadline, *, capture=False):
        if interrupted():
            raise InterruptedError
        if time.monotonic() >= deadline:
            raise ZeluxError(f"ALSA {self.route.device} 读写超时", "timeout")
        if result == -errno.EPIPE:
            # Capture overrun creates a real gap. Strict voice sessions need
            # an error, not silently stitched-together words.
            if capture:
                raise ZeluxError("麦克风采样中断，请重新开始录音", "overrun")
            self._check(self.lib.snd_pcm_prepare(self.handle))
        elif result in (0, -errno.EAGAIN, -errno.EINTR):
            waited = self.lib.snd_pcm_wait(self.handle, 20)
            if waited < 0 and waited not in (-errno.EPIPE, -errno.EINTR, -errno.EAGAIN):
                self._check(waited)
        else:
            self._check(result)

    def read(self, frames, interrupted):
        buf = C.create_string_buffer(frames * self.width)
        count = 0
        deadline = time.monotonic() + 1.0
        while count < frames:
            got = self.lib.snd_pcm_readi(self.handle, C.byref(buf, count * self.width), frames - count)
            if got > 0:
                count += got
            else:
                self._retry(got, interrupted, deadline, capture=True)
        return buf.raw

    def write(self, data, interrupted):
        frames = len(data) // self.width
        buf = C.create_string_buffer(data, len(data))
        count = 0
        deadline = time.monotonic() + 1.0
        while count < frames:
            sent = self.lib.snd_pcm_writei(self.handle, C.byref(buf, count * self.width), frames - count)
            if sent > 0:
                count += sent
            else:
                self._retry(sent, interrupted, deadline)

    def delay(self):
        frames = C.c_long()
        result = self.lib.snd_pcm_delay(self.handle, C.byref(frames))
        if result == -errno.EPIPE:
            self._check(self.lib.snd_pcm_prepare(self.handle))
            return 0
        self._check(result)
        return max(0, frames.value)

    def drain(self, interrupted):
        deadline = time.monotonic() + 1.0
        while True:
            result = self.lib.snd_pcm_drain(self.handle)
            if result == 0:
                break
            if result not in (-errno.EAGAIN, -errno.EINTR):
                self._check(result)
            # snd_pcm_wait waits for read/write readiness. On AIC3104 it can
            # report POLLERR/EIO when drain finishes and the PCM enters SETUP.
            # Wait for a completed drain, keeping real XRUN/EIO visible.
            while True:
                if interrupted():
                    raise InterruptedError
                if time.monotonic() >= deadline:
                    raise ZeluxError(f"ALSA {self.route.device} 排空超时", "timeout")
                state = self.lib.snd_pcm_state(self.handle)
                if state == 1:  # SND_PCM_STATE_SETUP: the stream finished.
                    self._check(self.lib.snd_pcm_prepare(self.handle))
                    return
                time.sleep(0.005)
                if state != 5:  # SND_PCM_STATE_DRAINING
                    break
        self._check(self.lib.snd_pcm_prepare(self.handle))

    def close(self):
        if self.handle:
            self.lib.snd_pcm_drop(self.handle)
            self.lib.snd_pcm_close(self.handle)
            self.handle = None


def samples(data):
    result = array("h")
    result.frombytes(data)
    if sys.byteorder != "little":
        result.byteswap()
    return result


def encoded(values):
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


class Converter:
    """Convert signed PCM in bounded chunks, retaining resampling phase across packets."""

    def __init__(self, rate, channels, target_rate, target_channels, channel="mix"):
        self.rate = rate
        self.channels = channels
        self.target_rate = target_rate
        self.target_channels = target_channels
        self.channel = channel
        self.remaining = rate
        self.sums = [0, 0]
        self.previous = None

    def convert(self, data):
        if len(data) % (self.channels * 2):
            raise ZeluxError("PCM 数据未按完整采样帧对齐", "invalid")
        if self.rate == self.target_rate and self.channels == self.target_channels:
            return data
        values = samples(data)
        if self.channels == 2 and self.target_channels == 1:
            if self.channel in ("left", "right"):
                values = values[int(self.channel == "right")::2]
            else:
                values = array("h", ((a + b) // 2 for a, b in zip(values[::2], values[1::2])))
        intermediate_channels = min(self.channels, self.target_channels)
        if self.rate != self.target_rate:
            values = self._resample(values, intermediate_channels)
        if self.channels == 1 and self.target_channels == 2:
            stereo = array("h", [0]) * (2 * len(values))
            stereo[::2] = stereo[1::2] = values
            values = stereo
        return encoded(values)

    def _resample(self, values, channels):
        # Area averaging before downsampling (including the D1's 48k -> 16k).
        # At higher output rates interpolate between consecutive input frames.
        output = array("h")
        if self.rate > self.target_rate and self.rate % self.target_rate == 0 and self.remaining == self.rate:
            step = self.rate // self.target_rate
            if len(values) % (step * channels) == 0:
                if channels == 1 and step == 3:
                    return array("h", ((a + b + c) // 3 for a, b, c in zip(values[::3], values[1::3], values[2::3])))
                stride = step * channels
                for start in range(0, len(values), stride):
                    for c in range(channels):
                        output.append(sum(values[start+c:start+stride:channels]) // step)
                return output
        for index in range(0, len(values), channels):
            frame = values[index:index+channels]
            left = self.target_rate
            while left:
                used = min(left, self.remaining)
                if self.target_rate < self.rate:
                    for c in range(channels):
                        self.sums[c] += frame[c] * used
                left -= used
                self.remaining -= used
                if self.remaining == 0:
                    for c in range(channels):
                        if self.target_rate < self.rate:
                            output.append(self.sums[c] // self.rate)
                            self.sums[c] = 0
                        else:
                            prev = self.previous[c] if self.previous is not None else frame[c]
                            output.append(frame[c] + (prev - frame[c]) * left // self.target_rate)
                    self.remaining = self.rate
            self.previous = frame
        return output
