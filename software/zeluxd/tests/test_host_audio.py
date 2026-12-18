"""Regression coverage for the single device owner, including a Linux null-PCM smoke test."""
import asyncio
import errno
from array import array
import io
import json
from pathlib import Path
import queue
import socket
import struct
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import wave

from zeluxd.errors import ZeluxError
from zeluxd.host_audio import HostAudio
from zeluxd.host_audio_pcm import Converter
from zeluxd.host_audio_stream import Subscription, mix


class Device:
    def __init__(self, route, direction, recording):
        self.route, self.direction = route, direction
        self.recording = recording
        self.closed = False
        self.output = bytearray()

    def read(self, count, interrupted):
        while not interrupted():
            try:
                data = self.recording.get(timeout=0.01)
            except queue.Empty:
                continue
            if isinstance(data, Exception):
                raise data
            return data
        raise InterruptedError

    def write(self, data, interrupted):
        self.output.extend(data)

    def drain(self, interrupted):
        pass

    def delay(self):
        return 0

    def close(self):
        self.closed = True


class HostAudioTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.devices = []
        self.incoming = queue.Queue()
        self.channel = "right"

        async def route(direction):
            return {"device": "fake", "rate": 48000, "channels": 2, "channel": self.channel}

        def factory(route, direction):
            dev = Device(route, direction, self.incoming)
            self.devices.append(dev)
            return dev

        self.audio = HostAudio(route, socket_path=False, pcm_factory=factory)
        await self.audio.start()
        self.addAsyncCleanup(self.audio.close)

    async def test_wake_handoff_rejects_a_gap_in_the_monitor_backlog(self):
        async with self.audio.capture("mono", strict=False) as monitor:
            monitor.put(15, bytes(640))
            with self.assertRaisesRegex(ZeluxError, "丢帧"):
                async with self.audio.capture("mono", handoff=(monitor, 12)):
                    self.fail("A partial command reached the new subscriber")
            self.assertEqual(len(self.audio._capture.subscribers), 1)

    def test_hardware_capture_starts_and_playback_drains_without_writable_poll(self):
        from unittest.mock import Mock, patch
        from zeluxd.host_audio_pcm import AlsaPCM, Route

        lib = Mock()
        lib.snd_pcm_open.return_value = lib.snd_pcm_set_params.return_value = 0
        lib.snd_pcm_start.return_value = lib.snd_pcm_prepare.return_value = 0
        for operation in ("malloc", "any", "set_access", "set_format", "set_channels", "set_rate",
                          "set_period_time_near", "set_buffer_time_near"):
            getattr(lib, "snd_pcm_hw_params_" + operation).return_value = 0
        lib.snd_pcm_hw_params.return_value = 0
        lib.snd_pcm_type.return_value = 0
        route = Route("fixture", 48000, 2)
        with patch("zeluxd.host_audio_pcm._asound", return_value=lib):
            capture = AlsaPCM(route, "capture")
            playback = AlsaPCM(route, "playback")
        self.assertEqual(lib.snd_pcm_start.call_count, 1)
        self.assertTrue(capture.hardware_clocked)
        self.assertEqual(lib.snd_pcm_hw_params_set_period_time_near.call_args.args[2]._obj.value, 20000)
        self.assertEqual(lib.snd_pcm_hw_params_set_buffer_time_near.call_args.args[2]._obj.value, 320000)
        lib.snd_pcm_hw_params_free.assert_called_once()
        self.assertEqual(lib.snd_pcm_set_params.call_args.args[-1], 40000)
        with self.assertRaises(ZeluxError) as overrun:
            capture._retry(-errno.EPIPE, lambda: False, time.monotonic()+1, capture=True)
        self.assertEqual(overrun.exception.code, "overrun")
        lib.snd_pcm_drain.return_value = -errno.EAGAIN
        lib.snd_pcm_state.side_effect = [5, 5, 1]  # DRAINING -> SETUP
        playback.drain(lambda: False)
        self.assertEqual(lib.snd_pcm_state.call_count, 3)
        lib.snd_pcm_prepare.assert_called_once()
        lib.snd_pcm_wait.assert_not_called()
        lib.snd_pcm_drain.return_value = -errno.EIO
        lib.snd_strerror.return_value = b"Input/output error"
        with self.assertRaisesRegex(ZeluxError, "Input/output error"):
            playback.drain(lambda: False)

    async def test_one_capture_fans_out_both_channels_and_selected_mono(self):
        data = struct.pack("<hh", 1000, 6000) * 960
        self.assertIsNone(self.audio.status()["capture_available"])
        async with self.audio.capture(mode="native") as stereo:
            async with self.audio.capture() as speech:
                self.incoming.put(data)
                self.assertEqual(await stereo.read_frame(), (0, data))
                self.assertEqual(await speech.read_frame(), (0, struct.pack("<h", 6000) * 320))
                self.assertEqual(len(self.devices), 1)
                self.assertTrue(self.audio.status()["capture_available"])
            self.assertFalse(self.devices[0].closed)
        self.assertTrue(self.devices[0].closed)
        self.assertFalse(self.audio.status()["capture_active"])

    async def test_route_change_interrupts_idle_observers_but_not_active_dialog(self):
        async with self.audio.capture(strict=False) as observer:
            with self.assertRaises(ZeluxError):
                async with self.audio.reconfigure_capture():
                    self.fail("busy capture")
            self.audio.set_dialog_active(True)
            with self.assertRaises(ZeluxError):
                async with self.audio.reconfigure_capture(force=True):
                    self.fail("active dialog")
            self.audio.set_dialog_active(False)
            async with self.audio.reconfigure_capture(force=True):
                self.channel = "left"
            with self.assertRaises(ZeluxError):
                await observer.read()
        async with self.audio.capture() as sub:
            self.incoming.put(struct.pack("<hh", 1000, 6000) * 960)
            self.assertEqual(await sub.read(), struct.pack("<h", 1000) * 320)
        self.assertEqual(len(self.devices), 2)

    async def test_zero_selected_channel_reopens_once_and_marks_capture_gap(self):
        # Left stays live; only the selected right channel has gone digitally silent.
        dead = struct.pack("<hh", 1000, 0) * 960
        quiet = struct.pack("<hh", -1000, 1) * 960
        original = self.audio._factory
        def open_device(route, direction):
            self.assertTrue(all(dev.closed for dev in self.devices))
            return original(route, direction)
        self.audio._factory = open_device
        with patch("zeluxd.host_audio_stream._ZERO_STREAM_SECONDS", .06):
            async with self.audio.capture(strict=False) as wake, self.audio.capture() as strict:
                for seq, frame in enumerate((dead, dead, quiet, dead, dead)):
                    self.incoming.put(frame)
                    self.assertEqual((await wake.read_frame())[0], seq)
                self.assertEqual(len(self.devices), 1)
                self.incoming.put(dead)
                async with asyncio.timeout(1):
                    while self.audio.status()["capture_available"]:
                        await asyncio.sleep(.001)
                    with self.assertRaises(ZeluxError) as interrupted:
                        await strict.read()
                self.assertEqual(interrupted.exception.code, "silent_stream")
                self.incoming.put(quiet)
                self.assertEqual(await asyncio.wait_for(wake.read_frame(), 1),
                                 (6, struct.pack("<h", 1) * 320))
                self.assertTrue(self.audio.status()["capture_available"])
                self.assertEqual(len(self.devices), 2)
                self.assertFalse(self.devices[-1].closed)
        self.assertTrue(all(dev.closed for dev in self.devices))

    async def test_antiphase_stereo_and_one_live_mic_are_not_a_dead_mix(self):
        self.channel = "mix"
        with patch("zeluxd.host_audio_stream._ZERO_STREAM_SECONDS", .02):
            async with self.audio.capture(mode="native") as native:
                for left, right in ((-400, 400), (0, -1), (1, 0)):
                    frame = struct.pack("<hh", left, right) * 960
                    self.incoming.put(frame)
                    self.assertEqual(await asyncio.wait_for(native.read(), 1), frame)
                self.assertEqual(len(self.devices), 1)

    async def test_failed_reopen_releases_observers_and_allows_a_fresh_subscription(self):
        original = self.audio._factory
        def open_device(route, direction):
            if self.devices:
                self.assertTrue(self.devices[-1].closed)
                raise ZeluxError("模拟设备断开", "hardware")
            return original(route, direction)
        self.audio._factory = open_device
        with patch("zeluxd.host_audio_stream._ZERO_STREAM_SECONDS", .02):
            async with self.audio.capture(strict=False) as observer:
                self.incoming.put(bytes(3840))
                with self.assertRaisesRegex(ZeluxError, "模拟设备断开"):
                    await asyncio.wait_for(observer.read(), 1)
                self.assertFalse(self.audio.status()["capture_available"])
        self.audio._factory = original
        async with self.audio.capture() as sub:
            self.incoming.put(struct.pack("<hh", 0, 1) * 960)
            self.assertEqual(await asyncio.wait_for(sub.read(), 1), struct.pack("<h", 1) * 320)
        self.assertTrue(self.audio.status()["capture_available"])

    async def test_isolated_bounded_backpressure_and_recovery(self):
        strict = Subscription("mono", True, limit=2)
        latest = Subscription("mono", False, limit=2)
        for i in range(4):
            strict.put(i, b"x")
            latest.put(i, b"x")
        with self.assertRaises(ZeluxError) as error:
            await strict.read()
        self.assertEqual(error.exception.code, "overrun")
        self.assertEqual(await latest.read_frame(), (2, b"x"))
        async with self.audio.capture() as sub:
            self.incoming.put(ZeluxError("Capture disconnected", "hardware"))
            with self.assertRaises(ZeluxError):
                await asyncio.wait_for(sub.read(), 1)
        self.assertFalse(self.audio.status()["capture_available"])
        async with self.audio.capture() as sub:
            self.incoming.put(bytes(3840))
            self.assertEqual(await sub.read(), bytes(640))
        self.assertTrue(self.audio.status()["capture_available"])

    async def test_speech_and_music_share_one_pcm_and_duck_music(self):
        async def paused():
            await asyncio.Future()
            yield b""

        speech = asyncio.create_task(self.audio.play_stream(paused(), 48000, 2, "speech"))
        try:
            for _ in range(200):
                if self.audio.status()["speaking"]:
                    break
                await asyncio.sleep(0.005)
            self.assertTrue(self.audio.status()["speaking"])
            with self.assertRaises(ZeluxError) as conflict:
                await self.audio.play_pcm(bytes(32), 48000, 2, "test")
            self.assertEqual(conflict.exception.code, "busy")
            started = asyncio.Event()
            await self.audio.play_pcm(struct.pack("<h", 12000) * 480, 48000, 2, "music", started.set)
            self.assertTrue(started.is_set())
            self.assertEqual(len(self.devices), 1)
            self.assertEqual(self.devices[0].output, struct.pack("<h", 3000) * 480)
            self.assertEqual(self.audio.speech_level(), 0)
            self.assertEqual(self.audio.cancel("speech"), 1)
            with self.assertRaises(ZeluxError) as cancelled:
                await asyncio.wait_for(speech, 1)
            self.assertEqual(cancelled.exception.code, "cancelled")
        finally:
            speech.cancel()
            await asyncio.gather(speech, return_exceptions=True)

    async def test_wav_partial_chunks_rejection_and_saturation(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(struct.pack("<h", 2000) * 160)
        await self.audio.play_wav(buf.getvalue())
        self.assertEqual(self.devices[0].output, struct.pack("<h", 2000) * 480 * 2)
        with self.assertRaises(ZeluxError):
            await self.audio.play_pcm(b"x", 16000, 1)
        a = struct.pack("<hh", 30000, -30000)
        self.assertEqual(mix([(a, 1), (a, 1)]), struct.pack("<hh", 32767, -32768))
        raw = array("h", range(1440)).tobytes()
        for src, target in [(48000, 16000), (44100, 48000), (48000, 24001)]:
            whole = Converter(src, 1, target, 1).convert(raw)
            c = Converter(src, 1, target, 1)
            self.assertEqual(c.convert(raw[:34]) + c.convert(raw[34:]), whole)

    async def test_unknown_route_never_opens_a_different_device(self):
        async def invalid(direction):
            return {"rate": 48000, "channels": 2}

        audio = HostAudio(invalid, socket_path=False, pcm_factory=lambda *args: self.fail("opened ALSA"))
        self.addAsyncCleanup(audio.close)
        with self.assertRaises(ZeluxError) as missing:
            async with audio.capture():
                self.fail("invalid route")
        self.assertEqual(missing.exception.code, "not_ready")
        self.assertFalse(audio.status()["capture_available"])
        self.assertIsNone(audio.status()["playback_available"])
        with self.assertRaises(ZeluxError):
            await audio.play_pcm(bytes(480), 16000, 1)
        self.assertFalse(audio.status()["playback_available"])

    async def test_listener_failure_blocks_pcm_open_in_second_agent(self):
        async def no_route(direction):
            self.fail("should refuse audio before attempting the hardware route")

        with tempfile.TemporaryDirectory() as tmp:
            audio = HostAudio(no_route, Path(tmp) / "broken.sock")
            self.addAsyncCleanup(audio.close)
            with self.assertRaises(ZeluxError):
                await audio.play_pcm(bytes(64), 16000, 1)
            from unittest.mock import AsyncMock, patch
            with patch("zeluxd.host_audio_ipc.AudioSocket.start", new_callable=AsyncMock,
                       side_effect=PermissionError("not the socket owner")):
                with self.assertRaises(PermissionError):
                    await audio.start()
            self.assertFalse(audio.status()["capture_available"])
            with self.assertRaises(ZeluxError) as failed:
                async with audio.capture():
                    self.fail("opened PCM without local audio owner lock")
            self.assertEqual(failed.exception.code, "unavailable")

    async def test_raw_adc_meter_reports_both_tracks_without_exposing_pcm(self):
        from zeluxd.host_audio_ipc import AudioSocket

        server = AudioSocket(self.audio, "test-only")
        async def fill():
            while not self.audio.status()["capture_active"]:
                await asyncio.sleep(0.005)
            # Pace samples so the intentionally strict diagnostics subscriber
            # can identify a real dropped input interval.
            for _ in range(50):
                self.incoming.put(struct.pack("<hh", 600, -7000) * 960)
                await asyncio.sleep(0.003)

        levels, _ = await asyncio.gather(server._levels(), fill())
        self.assertEqual((levels["frames"], levels["rate"], levels["channels"]), (48000, 48000, 2))
        self.assertEqual(levels["tracks"], [{"channel": 1, "rms": 600.0, "peak": 600},
                                           {"channel": 2, "rms": 7000.0, "peak": 7000}])
        self.assertTrue(all(isinstance(value, (int, str, list)) for value in levels.values()))

    async def test_immediate_capture_respects_sample_clock_and_releases(self):
        class FastSource(Device):
            reads = 0

            def read(self, count, interrupted):
                self.reads += 1
                return bytes(count * 4)

        device = FastSource(None, "capture", None)
        async def route(direction):
            return {"device": "fast", "rate": 48000, "channels": 2}

        audio = HostAudio(route, socket_path=False, pcm_factory=lambda *_: device)
        self.addAsyncCleanup(audio.close)
        async with audio.capture(strict=False) as sub:
            await asyncio.wait_for(sub.read(), 1)
            count, start = device.reads, time.monotonic()
            await asyncio.sleep(0.12)
            self.assertLessEqual(device.reads-count, (time.monotonic()-start)*50+4)
        self.assertTrue(device.closed)

    async def test_buffered_hardware_periods_are_drained_without_artificial_sleep(self):
        from unittest.mock import patch
        device = Device(None, "capture", self.incoming)
        device.hardware_clocked = True
        self.audio._factory = lambda *_: device
        async with self.audio.capture(mode="native") as sub:
            cap = self.audio._capture
            with patch.object(cap.stopping, "wait", side_effect=AssertionError("hardware-paced capture slept")):
                for i in range(12):
                    self.incoming.put(struct.pack("<hh", i, i) * 960)
                for i in range(12):
                    seq, pcm = await asyncio.wait_for(sub.read_frame(), 1)
                    self.assertEqual((seq, pcm[:4]), (i, struct.pack("<hh", i, i)))

    async def test_local_protocol_refuses_oversize_playback_frame_and_recovers(self):
        from zeluxd.host_audio_ipc import AudioSocket

        server = AudioSocket(self.audio, "test-only")
        left, right = socket.socketpair()
        client, output = await asyncio.open_connection(sock=left)
        reader, writer = await asyncio.open_connection(sock=right)
        handler = asyncio.create_task(server._connection(reader, writer))
        try:
            output.write(b'{"v":1,"op":"play","rate":48000,"channels":2}\n')
            self.assertTrue(json.loads(await asyncio.wait_for(client.readline(), 0.8))["ok"])
            output.write(struct.pack(">I", 100_000))
            res = json.loads(await asyncio.wait_for(client.readline(), 0.8))
            self.assertEqual((res["ok"], res["code"]), (False, "invalid"))
            await asyncio.wait_for(handler, 0.8)
        finally:
            output.close()
            await output.wait_closed()
            handler.cancel()
            await asyncio.gather(handler, return_exceptions=True)
        self.assertFalse(self.audio.status()["playback_active"])
        await self.audio.play_pcm(bytes(400), 48000, 2)

    async def test_admission_and_buffer_capacity_are_bounded(self):
        jobs = []
        try:
            for _ in range(12):
                jobs.append(await self.audio._begin(48000, 2, "effect", None))
            with self.assertRaises(ZeluxError) as busy:
                await self.audio._begin(48000, 2, "effect", None)
            self.assertEqual(busy.exception.code, "busy")
            self.assertEqual(len(self.devices), 1)
            self.assertEqual(jobs[0].capacity, 38400)
        finally:
            self.audio.cancel("effect")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Unix socket permissions and AF_UNIX server")
    async def test_robot_ipc_stereo_effect_and_mono_capture(self):
        from zeluxd.host_audio_ipc import AudioSocket
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audio.sock"
            server = AudioSocket(self.audio, path)
            await server.start()
            try:
                duplicate = AudioSocket(self.audio, path)
                with self.assertRaises(ZeluxError) as duplicate_error:
                    await duplicate.start()
                self.assertEqual(duplicate_error.exception.code, "busy")
                r, w = await asyncio.open_unix_connection(path)
                w.write(b'{"v":1,"op":"play","rate":48000,"channels":2}\n')
                self.assertTrue(json.loads(await r.readline())["ok"])
                block = bytes(160)
                w.write(struct.pack(">I", len(block)) + block + bytes(4))
                self.assertTrue(json.loads(await r.readline())["ok"])
                self.assertEqual(self.devices[-1].output, block)
                w.close()
                await w.wait_closed()
                r, w = await asyncio.open_unix_connection(path)
                w.write(b'{"v":1,"op":"capture","kind":"pet"}\n')
                self.assertTrue(json.loads(await r.readline())["ok"])
                self.incoming.put(struct.pack("<hh", 1, 2) * 960)
                self.assertEqual(await r.readexactly(640), struct.pack("<h", 2) * 320)
                # Shutdown must revoke this live subscription and unblock the
                # reader; waiting for the client's own close would deadlock.
                await asyncio.wait_for(server.close(), 1)
                self.assertEqual(await r.read(), b"")
                w.close()
                await w.wait_closed()
            finally:
                await server.close()
            self.assertFalse(path.exists())

    @unittest.skipUnless(sys.platform.startswith("linux"), "ALSA libasound null plugin")
    async def test_real_libasound_null_in_same_process(self):
        from ctypes.util import find_library
        if not find_library("asound"):
            self.skipTest("libasound not installed")

        async def route(direction):
            return {"device": "null", "rate": 48000, "channels": 2}

        audio = HostAudio(route, socket_path=False)
        self.addAsyncCleanup(audio.close)
        # ALSA null does not use a physical device, even on a robot.
        await asyncio.wait_for(audio.play_pcm(bytes(4800 * 4), 48000, 2), 2)
        async with audio.capture(strict=False) as capture:
            self.assertEqual(len(await asyncio.wait_for(capture.read(), 1)), 640)


if __name__ == "__main__":
    unittest.main()
