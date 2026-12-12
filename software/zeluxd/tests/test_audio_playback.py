"""Consumers deliver decoded PCM to the host owner. No real sound device is needed."""
import asyncio
from contextlib import asynccontextmanager
import io
import json
import math
import os
import struct
from pathlib import Path
import queue
import shutil
import sys
import tempfile
from time import perf_counter
import unittest
from unittest.mock import AsyncMock, Mock, patch
import wave

from zeluxd import audio_playback
from zeluxd.errors import ZeluxError
from zeluxd.host_audio import HostAudio
from zeluxd.tests.test_host_audio import Device
from zeluxd.voice_capture import _speech_threshold, ac_rms
from zeluxd.tests.test_skills import FakeLLM, REAL_SKILLS, driving_fixture, make_module


def wav_bytes():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(b"\0\1" * 2400)
    return buf.getvalue()


class Audio:
    def __init__(self):
        self.opened = asyncio.Event()
        self.audio = asyncio.Queue()
        self.wav = []
        self.dialog = False
        self.failed = False

    def status(self):
        return {"capture_available": not self.failed, "capture_error": "不可用" if self.failed else ""}

    def set_dialog_active(self, state):
        self.dialog = state

    def cancel(self, kind):
        pass

    @asynccontextmanager
    async def capture(self, *, mode, strict):
        assert mode == "mono" and strict
        self.opened.set()
        yield self

    async def read(self):
        data = await self.audio.get()
        if isinstance(data, Exception):
            raise data
        return data

    async def play_wav(self, data, *, kind, on_started=None):
        assert kind == "speech"
        self.wav.append(data)
        if on_started:
            on_started()


class MediaConsumersTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mod, self.hal, self.hub = make_module(self.root, REAL_SKILLS)
        self.audio = self.hub.audio = Audio()
        self.pipe = self.mod.pipeline
        self.mod._loop = asyncio.get_running_loop()
        self.mod.registry.load_all()
        self.mod.llm = FakeLLM()
        self.pipe.runtime.probe.update(asr="sherpa", tts="resident")
        self.pipe.runtime.recognize = AsyncMock(return_value="现在几点了")
        self.addAsyncCleanup(self.pipe.stop)

    async def listen(self, owner, request, on, cancel=False):
        return await self.mod.cmd("listen", {"_client_session": owner, "request_id": request,
                                             "on": on, "cancel": cancel})

    @unittest.skipUnless(sys.platform == "linux", "Linux worker affinity")
    async def test_piper_workers_stay_on_board_cpus_after_exec_and_reuse(self):
        runtime = self.pipe.runtime
        runtime.root = self.root / "models"
        models = runtime.root / "tts"
        models.mkdir(parents=True)
        (models / "test.onnx").touch()
        (models / "test.onnx.json").touch()
        executable = self.root / "piper"
        executable.write_text(f"#!{sys.executable}\n" + """
import json, os, sys, threading, wave
from pathlib import Path
for line in sys.stdin:
    out = Path(json.loads(line)["output_file"])
    def worker():
        before = sorted(os.sched_getaffinity(0))
        try:
            os.sched_setaffinity(0, set(map(int, os.environ["TEST_PARENT_CPUS"].split(","))))
        except PermissionError:
            pass
        out.with_suffix(".json").write_text(json.dumps([before, sorted(os.sched_getaffinity(0))]))
    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    with wave.open(str(out), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(32))
    print(out, flush=True)
""", encoding="utf-8")
        executable.chmod(0o755)
        runtime.piper = str(executable)
        parent = sorted(os.sched_getaffinity(0))
        selected = parent[:1]
        with patch.dict(os.environ, ZELUX_PIPER_CPUS=str(selected[0]),
                        TEST_PARENT_CPUS=",".join(map(str, parent))):
            for filename in ("probe.wav", "answer.wav"):
                out = self.root / filename
                await runtime._piper("测试", out)
                self.assertEqual(json.loads(out.with_suffix(".json").read_text()), [selected, selected])
                if filename == "probe.wav":
                    first_pid = runtime._piper_proc.pid
                else:
                    self.assertEqual(runtime._piper_proc.pid, first_pid)
        self.assertEqual(sorted(os.sched_getaffinity(0)), parent)

    async def test_ptt_performs_one_local_turn_without_key_and_retries_after_hw_error(self):
        self.audio.failed = True
        cap = self.mod.state()["ai"]["capture"]
        self.assertTrue(cap["available"])
        self.assertFalse(cap["mic_available"])
        self.assertTrue((await self.listen("alice", "one", True))["accepted"])
        await self.audio.opened.wait()
        self.audio.audio.put_nowait(b"\0\1" * 2400)
        while not self.audio.audio.empty():
            await asyncio.sleep(0)
        task = self.pipe.capture.task
        await self.listen("alice", "one", False)
        await task
        await asyncio.sleep(0)
        self.assertFalse(self.audio.dialog)
        self.assertFalse((await self.listen("alice", "one", False))["accepted"])
        self.assertEqual(self.hub.names().count("ai.asr_final"), 1)
        self.assertEqual(self.hub.names().count("ai.reply"), 1)
        self.assertEqual(self.mod.llm.calls, 0)
        self.assertIn("点", self.hal.said[-1])

    async def test_mic_dc_offset_does_not_bias_vad_or_modify_audio(self):
        def frame(dc, amplitude):
            return struct.pack("<hh", dc - amplitude, dc + amplitude) * 160
        self.assertEqual(ac_rms(b""), 0)
        for dc in (2340, -29000, 0):
            for amplitude in (0, 55, 82, 400):
                self.assertEqual(ac_rms(frame(dc, amplitude)), amplitude)
        quiet, voice = frame(2340, 55), frame(2340, 400)
        # An onset after >12 quiet frames retains exactly the 12-frame pre-roll.
        # Real silence after the last voiced frame ends this utterance in 550 ms.
        for chunk in [quiet] * 15 + [voice] * 5 + [quiet] * 28 + [voice]:
            self.audio.audio.put_nowait(chunk)
        result = await asyncio.wait_for(self.pipe.capture._utterance(automatic=True), 1)
        self.assertEqual(result, quiet * 12 + voice * 5 + quiet * 28)
        self.assertEqual(self.audio.audio.get_nowait(), voice)

    async def test_competing_disconnected_and_late_sessions(self):
        await self.listen("a", "x", True)
        await self.audio.opened.wait()
        with self.assertRaises(ZeluxError) as err:
            await self.listen("b", "y", True)
        self.assertEqual(err.exception.code, "busy")
        await self.mod.disconnect_session("b")
        self.assertEqual(self.pipe.capture.session, "x")
        await self.mod.disconnect_session("a")
        await self.listen("b", "z", True)
        self.assertFalse((await self.listen("a", "x", False, True))["accepted"])
        await self.listen("b", "z", False, True)
        if self.pipe.capture.task:
            await asyncio.gather(self.pipe.capture.task, return_exceptions=True)
        self.pipe.runtime.recognize.assert_not_awaited()
        self.assertFalse(self.audio.dialog)

    async def test_wake_measures_ambient_before_keyword_for_near_and_far_questions(self):
        self.assertEqual(_speech_threshold([130] * 19), 220)  # cold start
        self.assertEqual(_speech_threshold([0] * 40), 220)   # absent signal
        self.assertEqual(_speech_threshold([6000] * 40), 1500)
        def frame(rms):
            return struct.pack("<hh", 2000-rms, 2000+rms) * 160
        capture = self.pipe.capture
        source = self.audio.capture
        batches = asyncio.Queue()
        class WakeFrames:
            async def read_frame(self):
                return await batches.get()
        @asynccontextmanager
        async def with_monitor(*, mode, strict):
            if strict:
                async with source(mode=mode, strict=True) as sub:
                    yield sub
            else:
                yield WakeFrames()
        self.audio.capture = with_monitor
        self.pipe.runtime.probe["wake"] = "sherpa-kws"
        keyword = frame(1000) * 4
        self.pipe.runtime.wake = AsyncMock(side_effect=lambda pcm, *_: pcm == keyword)
        self.pipe.runtime.recognize.return_value = "再见"
        self.assertFalse(self.mod.public_cfg()["adaptive_speech_threshold"])
        with self.assertRaises(ZeluxError):
            await self.mod.cmd("config", {"adaptive_speech_threshold": "on"})
        saved = await self.mod.cmd("config", {"adaptive_speech_threshold": True})
        self.assertTrue(saved["adaptive_speech_threshold"])
        reloaded, _, _ = make_module(self.root, REAL_SKILLS)
        self.assertTrue(reloaded.public_cfg()["adaptive_speech_threshold"])
        self.mod.cfg["wake_enabled"] = True
        capture.configure()
        for adaptive, ambient, speech in ((True, 60, 160), (True, 60, 900),
                                          (True, 300, 535), (True, 300, 900), (False, 60, 300)):
            with self.subTest(ambient=ambient, speech=speech):
                if not adaptive:
                    await self.mod.cmd("config", {"adaptive_speech_threshold": False})
                quiet, word = frame(ambient), frame(speech)
                self.audio.opened.clear()
                for i in range(32):
                    batches.put_nowait((i, quiet * 4 if i < 22 else frame(1300) * 4))
                batches.put_nowait((32, keyword))
                await asyncio.wait_for(self.audio.opened.wait(), 2)
                dialog = capture.task
                if not adaptive:
                    self.assertEqual(capture._wake_threshold, 220)
                # The cue is unavailable on this fake host; wait for the wake
                # handoff so the first frames are on the listening timeline.
                async with asyncio.timeout(1):
                    while capture.phase == "wake_feedback":
                        await asyncio.sleep(.001)
                for chunk in [quiet] * 16 + [word] * 6 + [quiet] * 28:
                    self.audio.audio.put_nowait(chunk)
                await asyncio.wait_for(dialog, 2)
                self.pipe.runtime.recognize.assert_awaited_with(quiet * 12 + word * 6 + quiet * 28, "sherpa")

    @unittest.skipUnless(shutil.which("ffmpeg"), "voice colour requires ffmpeg")
    async def test_duck_voice_reuses_huayan_changes_pitch_and_plays_one_wav(self):
        original = io.BytesIO()
        with wave.open(original, "wb") as wavefile:
            wavefile.setparams((1, 2, 22050, 0, "NONE", ""))
            wavefile.writeframes(b"".join(struct.pack("<h", round(6000 * math.sin(2*math.pi*440*i/22050)))
                                          for i in range(22050)))
        async def synth(op, *, output, voice, **kwargs):
            self.assertEqual((op, voice), ("tts", "local-huayan"))
            Path(output).write_bytes(original.getvalue())
        runtime = self.pipe.runtime
        runtime.request = AsyncMock(side_effect=synth)
        await self.mod.cmd("config", {"voice_id": "local-duck"})
        self.assertIn("local-duck", [v["id"] for v in self.mod.public_cfg()["voices"]])
        self.mod.config.mode = "linux"
        preview = await self.mod.cmd("voice_preview", {"voice_id": "local-duck"})
        self.assertEqual((preview["engine"], preview["requested_voice"]), ("resident", "local-duck"))
        self.assertEqual(len(self.audio.wav), 1)
        with wave.open(io.BytesIO(self.audio.wav[0])) as duck:
            rate, frames = duck.getframerate(), duck.getnframes()
            self.assertAlmostEqual(frames/rate, 1, delta=.07)
            samples = [v for v, in struct.iter_unpack("<h", duck.readframes(frames))]
            middle = samples[rate//5:rate*4//5]
            crossings = sum(a <= 0 < b for a, b in zip(middle, middle[1:]))
            self.assertAlmostEqual(crossings*rate/len(middle), 440*1.45, delta=6)
        await self.mod.cmd("say", {"text": "你好"})
        self.assertEqual(self.audio.wav[1], self.audio.wav[0])
        await self.mod.cmd("voice_preview", {"voice_id": "local-huayan"})
        self.assertEqual(self.audio.wav[-1], original.getvalue())

    async def test_duck_voice_requires_local_synthesis_and_file_renderer(self):
        runtime = self.pipe.runtime
        self.mod.config.mode = "linux"
        with patch("zeluxd.voice_runtime.shutil.which", return_value=None):
            with self.assertRaisesRegex(ZeluxError, "ffmpeg"):
                await self.mod.cmd("voice_preview", {"voice_id": "local-duck"})
        runtime.probe.pop("tts")
        runtime._espeak = True
        with self.assertRaisesRegex(ZeluxError, "华妍"):
            await self.mod.cmd("voice_preview", {"voice_id": "local-duck"})
        self.assertEqual(self.audio.wav, [])

    async def test_wake_with_no_question_waits_seven_seconds_and_skips_recognition(self):
        tail, quiet = struct.pack("<hh", 1000, 3000) * 160, bytes(640)
        elapsed = 0
        async def read():
            nonlocal elapsed
            elapsed += 0.02
            return tail if elapsed < 0.18 else quiet
        self.audio.read = read
        with patch("zeluxd.voice_capture.time") as clock:
            clock.monotonic.side_effect = lambda: elapsed
            await self.pipe.capture._dialog("keyword-only", "@wake", None)
        self.assertAlmostEqual(elapsed, 7, delta=0.021)
        self.pipe.runtime.recognize.assert_not_awaited()
        self.assertNotIn("ai.reply", self.hub.names())

    async def test_question_spoken_continuously_after_wake_preserves_its_onset(self):
        soft, loud, quiet = struct.pack("<hh", -400, 400) * 160, struct.pack("<hh", -800, 800) * 160, bytes(640)
        frames = [soft] * 8 + [quiet] * 3 + [loud] * 26 + [quiet] * 28
        for frame in frames:
            self.audio.audio.put_nowait(frame)
        pcm = await asyncio.wait_for(self.pipe.capture._utterance(True, after_wake=True), 1)
        self.assertEqual(pcm, b"".join(frames))

    async def test_followup_rejects_adc_open_clicks_then_hears_question_or_returns_to_wake(self):
        quiet = struct.pack("<hh", 2290, 2390) * 160
        click = struct.pack("<h", 30000) + struct.pack("<h", 2340) * 319
        word = struct.pack("<hh", 1400, 3200) * 160
        # Every reopen has a two-frame transient. Only the first two turns contain a question.
        inputs = [
            [quiet] * 8 + [word] * 5,
            [click] * 2 + [quiet] * 35 + [word] * 5,
            [click] * 2 + [quiet] * 32 + [click] + [quiet] * 40 + [click] * 2,
        ]
        counts = []
        @asynccontextmanager
        async def capture(*, mode, strict):
            self.assertTrue(strict)
            counts.append(0)
            yield self.audio
        async def read():
            block = counts[-1]
            counts[-1] += 1
            sequence = inputs[len(counts)-1]
            return sequence[block] if block < len(sequence) else quiet
        self.audio.capture = capture
        self.audio.read = read
        self.pipe.runtime.recognize.side_effect = ["现在几点", "今天几号"]
        with patch("zeluxd.voice_capture.time") as clock:
            clock.monotonic.side_effect = lambda: sum(counts) * .02
            clock.perf_counter.side_effect = perf_counter
            self.pipe.capture.command(True, "@wake", "followup")
            await asyncio.wait_for(self.pipe.capture.task, 2)
        self.assertEqual(self.pipe.runtime.recognize.await_count, 2)
        second, _ = self.pipe.runtime.recognize.await_args_list[1].args
        self.assertEqual(second, quiet * 12 + word * 5 + quiet * 28)
        self.assertEqual(self.hub.names().count("ai.reply"), 2)
        self.assertEqual(self.hub.names().count("ai.wake_ready"), 1)
        self.assertNotIn("ai.error", self.hub.names())
        self.assertAlmostEqual(counts[2] * .02, 7, delta=.021)
        self.assertFalse(self.pipe.capture.session)
        self.assertFalse(self.audio.dialog)

    async def test_cue_and_single_switching_click_do_not_claim_short_question(self):
        async def echo(pcm, rate, channels, kind, on_started):
            self.assertEqual((rate, channels, kind, len(pcm)), (16000, 1, "effect", 4480))
            on_started()
            for i in range(0, len(pcm), 640):
                self.audio.audio.put_nowait(pcm[i:i+640])
                await asyncio.sleep(.002)
        self.audio.play_pcm = echo
        capture = self.pipe.capture
        self.pipe.runtime.recognize.return_value = "再见"
        with self.assertLogs(self.mod.log, level="INFO") as log:
            capture.command(True, "@wake", "cue-ack")
            dialog = capture.task
            self.assertEqual(self.mod.state()["ai"]["capture"]["phase"], "wake_feedback")
            async with asyncio.timeout(1):
                while "ai.wake_ready" not in self.hub.names():
                    await asyncio.sleep(.005)
            self.assertEqual(self.hub.events[-1], ("ai.wake_ready", {"session_id": "cue-ack", "cue": "written"}))
            self.assertTrue(capture.listening)
            quiet = bytes(640)
            click = struct.pack("<h", 28000) + bytes(638)
            word = struct.pack("<hh", -800, 800) * 160
            for frame in [quiet] * 7 + [click] + [quiet] * 32 + [word] * 5 + [quiet] * 28:
                self.audio.audio.put_nowait(frame)
            await asyncio.wait_for(dialog, 1)
        self.pipe.runtime.recognize.assert_awaited_once_with(quiet * 12 + word * 5 + quiet * 28, "sherpa")
        diagnostic = "\n".join(line for line in log.output if "voice.wake" in line)
        self.assertIn("feedback=written", diagnostic)
        self.assertIn("first_turn=captured", diagnostic)
        self.assertIn("asr=nonempty", diagnostic)
        self.assertNotIn("再见", diagnostic)

    async def test_immediate_question_overlapping_feedback_keeps_voice_and_removes_tone(self):
        drained = asyncio.Event()
        word = struct.pack("<hh", -750, 750) * 160
        async def echo_and_talk(pcm, rate, channels, kind, on_started):
            on_started()
            for i in range(0, len(pcm), 640):
                mixed = [v + (-750 if j % 2 == 0 else 750) for j, (v,) in
                         enumerate(struct.iter_unpack("<h", pcm[i:i+640]))]
                self.audio.audio.put_nowait(struct.pack("<320h", *mixed))
                await asyncio.sleep(.003)
            drained.set()
        self.audio.play_pcm = echo_and_talk
        turn = asyncio.create_task(self.pipe.capture._utterance(True, after_wake=True))
        await asyncio.wait_for(drained.wait(), 1)
        for frame in [word] * 6 + [bytes(640)] * 28:
            self.audio.audio.put_nowait(frame)
            await asyncio.sleep(.001)
        pcm = await asyncio.wait_for(turn, 1)
        self.assertGreaterEqual(len(pcm), (7 + 6 + 28) * 640)
        for i in range(7):
            self.assertGreater(ac_rms(pcm[i*640:(i+1)*640]), 450)
            self.assertLess(ac_rms(pcm[i*640:(i+1)*640]), 1500)

    async def test_stalled_output_times_out_and_stop_during_cue_releases_capture(self):
        began, ended = asyncio.Event(), asyncio.Event()
        async def stuck(*args, **kwargs):
            began.set()
            try:
                await asyncio.Future()
            finally:
                ended.set()
        self.audio.play_pcm = stuck
        capture = self.pipe.capture
        with patch("zeluxd.voice_capture._CUE_TIMEOUT", .025):
            capture.command(True, "@wake", "slow")
            await asyncio.wait_for(ended.wait(), 1)
            async with asyncio.timeout(1):
                while not capture.listening:
                    await asyncio.sleep(.005)
            self.assertIn(("ai.wake_ready", {"session_id": "slow", "cue": "timeout"}), self.hub.events)
            await self.mod.stop_voice("alice")
        began.clear()
        ended.clear()
        capture.command(True, "@wake", "interrupt")
        await asyncio.wait_for(began.wait(), 1)
        await self.mod.stop_voice("alice")
        self.assertTrue(ended.is_set())
        self.assertFalse(capture.session)
        self.assertEqual(self.hub.names().count("ai.wake_ready"), 1)
        self.pipe.runtime.recognize.assert_not_awaited()

    async def test_missing_frames_discard_entire_utterance(self):
        await self.listen("a", "x", True)
        await self.audio.opened.wait()
        self.audio.audio.put_nowait(b"\0\1" * 2400)
        self.audio.audio.put_nowait(ZeluxError("丢帧，请重说", "overrun"))
        await self.pipe.capture.task
        self.pipe.runtime.recognize.assert_not_awaited()
        self.assertIn("ai.error", self.hub.names())

    async def test_preempt_slow_model_by_starting_ptt(self):
        processing = asyncio.Event()
        async def slow(*args, **kw):
            processing.set()
            await asyncio.Future()
        self.mod.llm.stream = slow
        chat = asyncio.create_task(self.mod.cmd("chat", {"text": "聊几句", "_client_session": "a"}))
        await processing.wait()
        await self.listen("a", "take", True)
        with self.assertRaises(ZeluxError) as err:
            await asyncio.wait_for(chat, .5)
        self.assertEqual(err.exception.code, "cancelled")
        await self.mod.disconnect_session("a")

    async def test_stop_waits_for_cleanup_and_skips_queued_speech(self):
        started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def speak(text):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cleaning.set()
                await release.wait()
        self.hal.speak = speak
        active = self.pipe.say_nowait("第一句")
        await started.wait()
        queued = self.pipe.say_nowait("第二句")
        stop = asyncio.create_task(self.pipe.stop())
        await cleaning.wait()
        self.assertFalse(stop.done())
        self.assertTrue((await queued)["skipped"])
        self.assertTrue((await self.pipe.say_nowait("停"))["skipped"])
        release.set()
        await stop
        self.assertTrue((await active)["skipped"])

    async def test_espeak_writes_stdout_then_submits_wav(self):
        data = wav_bytes()
        started = Mock()
        with patch.object(audio_playback.shutil, "which", return_value="espeak-ng"), \
                patch.object(audio_playback, "render", AsyncMock(return_value=data)) as render:
            await audio_playback.speak_espeak("好", self.audio, on_started=started)
            self.assertIn("--stdout", render.await_args.args[0])
            started.assert_called_once()
            self.assertEqual(self.audio.wav, [data])

    async def test_wav_music_uses_decoder_stream_and_track_gain(self):
        path = self.root / "track.wav"
        path.write_bytes(wav_bytes())
        received = bytearray()
        async def play_stream(source, rate, channels, kind, on_started):
            self.assertEqual((rate, channels, kind), (16000, 1, "music"))
            on_started()
            async for data in source:
                received.extend(data)
        self.audio.play_stream = play_stream
        track = audio_playback.MusicTrack(self.audio, asyncio.get_running_loop(), path, 50)
        await asyncio.wrap_future(track.done)
        self.assertEqual(bytes(received), b"\x80\x00" * 2400)

    async def test_model_and_voice_settings_do_not_leak_keys(self):
        saved = await self.mod.cmd("config", {"save_cloud_preset": "工作", "api_key": "private_value"})
        self.assertNotIn("private_value", str(saved))
        await self.mod.cmd("config", {"api_key": "different"})
        await self.mod.cmd("config", {"cloud_preset": "工作", "model_mode": "local"})
        self.assertEqual(self.mod.cfg["api_key"], "private_value")
        from zeluxd.modules.ai import LLMClient
        llm = LLMClient(self.mod)
        self.assertEqual(llm._url(), "http://127.0.0.1:18080/v1/chat/completions")
        self.assertNotIn("Authorization", llm._headers())
        await self.mod.handle_text("聊几句", conversation="a")
        await self.mod.handle_text("再聊一句", conversation="a")
        await self.mod.handle_text("讲个故事", conversation="b")
        self.assertEqual([len(m) for m in self.mod.llm.messages], [2, 4, 2])

    async def test_reference_settings_import_once_preserving_existing_agent(self):
        folder = self.mod.config.state_dir
        (folder/"api-models.json").write_text(json.dumps({"active": "old", "presets": {"old": {
            "name": "legacy", "base_url": "https://example.net", "model": "legacy", "api_key": "old-key"}}}), "utf8")
        (folder/"voice-style.json").write_text('{"style":"roast"}', "utf8")
        self.mod.save_store({"model": "mine", "api_key": "mine-key"})
        upgraded, _, _ = make_module(self.root, REAL_SKILLS)
        self.assertEqual((upgraded.cfg["model"], upgraded.cfg["api_key"]), ("mine", "mine-key"))
        self.assertEqual(upgraded.cfg["voice_style"], "roast")
        self.assertNotIn("old-key", str(upgraded.public_cfg()))
        (folder/"voice-style.json").write_text('{"style":"normal"}', "utf8")
        restarted, _, _ = make_module(self.root, REAL_SKILLS)
        self.assertEqual(restarted.cfg["voice_style"], "roast")

    async def test_wake_pauses_during_speech_and_ends_after_exit_phrase(self):
        frames = asyncio.Queue()
        frames_read = asyncio.Event()
        class WakeSub:
            async def read_frame(self):
                value = await frames.get()
                frames_read.set()
                return value
        @asynccontextmanager
        async def capture(*, mode, strict):
            self.assertFalse(strict)
            yield WakeSub()
        self.audio.capture = capture
        self.audio.status = Mock(return_value={"speaking": True})
        self.mod.cfg["wake_enabled"] = True
        self.pipe.runtime.probe["wake"] = "sherpa-kws"
        self.pipe.runtime.wake = AsyncMock(return_value=True)
        self.pipe.runtime.recognize.side_effect = ["现在几点", "再见"]
        self.pipe.capture._utterance = AsyncMock(return_value=b"\0\1" * 2400)
        self.pipe.capture.configure()
        frames.put_nowait((1, bytes(2560)))
        await asyncio.wait_for(frames_read.wait(), .5)
        self.pipe.runtime.wake.assert_not_awaited()
        self.audio.status.return_value = {"speaking": False}
        frames.put_nowait((2, bytes(2560)))
        while not self.pipe.capture.task:
            await asyncio.sleep(0)
        await asyncio.wait_for(self.pipe.capture.task, 1)
        self.assertEqual(self.hub.names().count("ai.wake"), 1)
        self.assertEqual(self.hub.names().count("ai.reply"), 2)
        self.assertEqual(self.mod.registry.get("datetime").calls, 1)
        self.assertEqual(self.mod.llm.calls, 0)

    async def wake_at_handoff(self):
        incoming, devices = queue.Queue(), []
        route = AsyncMock(return_value={"device": "fixture", "rate": 16000, "channels": 1})
        def factory(selected, direction):
            device = Device(selected, direction, incoming)
            devices.append(device)
            return device
        audio = self.hub.audio = HostAudio(route, socket_path=False, pcm_factory=factory)
        await audio.start()
        self.addAsyncCleanup(audio.close)
        self.addAsyncCleanup(self.pipe.capture.stop)
        original = audio.capture
        entering, allow, registered = asyncio.Event(), asyncio.Event(), asyncio.Event()
        @asynccontextmanager
        async def capture(*, mode, strict):
            if strict:
                entering.set()
                await allow.wait()
            async with original(mode=mode, strict=strict) as sub:
                if strict:
                    registered.set()
                yield sub
        audio.capture = capture
        self.mod.cfg["wake_enabled"] = True
        self.pipe.runtime.probe["wake"] = "sherpa-kws"
        self.pipe.runtime.wake = AsyncMock(return_value=True)
        self.pipe.capture.configure()
        incoming.put(bytes(2560))
        await asyncio.wait_for(entering.wait(), 2)
        return audio, devices, route, incoming, allow, registered

    async def test_wake_to_question_shares_pcm_without_an_external_subscriber(self):
        audio, devices, route, incoming, allow, registered = await self.wake_at_handoff()
        dialog = self.pipe.capture.task
        monitor = self.pipe.capture.monitor
        self.mod.cfg["wake_enabled"] = False
        self.pipe.capture.configure()
        await asyncio.sleep(0)
        self.assertFalse(devices[0].closed)
        allow.set()
        await asyncio.wait_for(registered.wait(), 1)
        await asyncio.gather(monitor, return_exceptions=True)
        self.assertTrue(audio.status()["capture_active"])
        self.assertEqual(sum(device.direction == "capture" for device in devices), 1)
        self.assertEqual([call.args for call in route.await_args_list].count(("capture",)), 1)
        self.pipe.runtime.recognize.return_value = "再见"
        onset, quiet = struct.pack("<hh", -400, 400) * 160, bytes(640)
        tail = struct.pack("<hh", -850, 850) * 160
        for chunk in [tail] * 8 + [quiet] * 28 + [onset] * 5 + [quiet] * 28:
            incoming.put(chunk)
        await asyncio.wait_for(dialog, 3)
        self.pipe.runtime.recognize.assert_awaited_once_with(quiet * 12 + onset * 5 + quiet * 28, "sherpa")
        self.assertTrue(devices[0].closed)

    async def test_stopping_during_wake_handoff_releases_last_subscriber(self):
        audio, devices, _, _, _, _ = await self.wake_at_handoff()
        await asyncio.wait_for(self.pipe.capture.stop(), 1)
        self.assertFalse(audio.status()["capture_active"])
        self.assertTrue(devices[0].closed)
        self.pipe.runtime.recognize.assert_not_awaited()

    async def run_wake_confirmation(self, answer):
        driving_fixture(self.mod)
        self.mod.voice_motion.execute = AsyncMock(return_value={"speech": "前进指令已结束。"})
        audio, devices, _, incoming, allow, _ = await self.wake_at_handoff()
        capture = self.pipe.capture
        dialog = capture.task
        self.pipe.runtime.wake.return_value = False
        self.pipe.runtime.recognize.side_effect = ["向前走", "确认执行"]
        quiet = bytes(640)
        voice = struct.pack("<hh", -750, 750) * 160
        prompt_echo = struct.pack("<hh", -4900, 4900) * 160
        prompt_played = False
        capture_devices_at_confirmation = []
        async def speak(text):
            nonlocal prompt_played
            self.hal.said.append(text)
            if "听到滴声" in text:
                prompt_played = True
                for _ in range(8):
                    incoming.put(prompt_echo)
                await asyncio.sleep(.23)
            else:
                capture.finish = True
            return True
        async def cue(tone, rate, channels, *, kind, on_started):
            on_started()
            if not prompt_played:
                for frame in [quiet] * 9 + [voice] * 6 + [quiet] * 28:
                    incoming.put(frame)
                return
            capture_devices_at_confirmation.extend(d for d in devices if d.direction == "capture" and not d.closed)
            for offset in range(0, len(tone), 640):
                block = tone[offset:offset+640]
                if answer:
                    mixed = [v + (-750 if i % 2 == 0 else 750)
                             for i, (v,) in enumerate(struct.iter_unpack("<h", block))]
                    block = struct.pack("<320h", *mixed)
                incoming.put(block)
                await asyncio.sleep(.02)
            for frame in ([voice] * 4 if answer else []) + [quiet] * 28:
                incoming.put(frame)
        self.hal.speak = speak
        audio.play_pcm = cue
        allow.set()
        await asyncio.wait_for(dialog, 13)
        self.assertEqual(capture_devices_at_confirmation, [devices[0]])
        self.assertTrue(prompt_played)
        self.assertEqual(self.mod.llm.calls, 0)
        self.assertFalse(self.mod._pending_actions)
        self.assertNotIn("ai.error", self.hub.names())

    async def test_confirm_spoken_over_the_listen_cue_executes_once(self):
        await self.run_wake_confirmation(answer=True)
        self.mod.voice_motion.execute.assert_awaited_once()
        self.assertEqual(self.pipe.runtime.recognize.await_count, 2)
        pcm, _ = self.pipe.runtime.recognize.await_args_list[1].args
        self.assertNotIn(struct.pack("<hh", -4900, 4900) * 160, pcm)
        self.assertGreater(ac_rms(pcm[:640]), 450)
        self.assertIn("前进指令已结束。", self.hal.said)

    async def test_prompt_echo_and_confirmation_cue_alone_cancel_the_action(self):
        await self.run_wake_confirmation(answer=False)
        self.mod.voice_motion.execute.assert_not_awaited()
        self.pipe.runtime.recognize.assert_awaited_once()
        self.assertIn("没有听到确认，动作已取消。", self.hal.said)

    async def test_last_wake_turn_can_confirm_and_an_ambiguous_reply_cannot_execute(self):
        driving_fixture(self.mod)
        capture = self.pipe.capture
        submit = self.mod.voice_motion.execute = AsyncMock(return_value={"speech": "动作已结束。"})
        for answer, expected in (("不要确认执行", 0), ("确认执行", 1)):
            with self.subTest(answer=answer):
                capture._utterance = AsyncMock(return_value=bytes(3200))
                self.pipe.runtime.recognize.side_effect = ["现在几点"] * 5 + ["前进", answer]
                capture.command(True, "@wake", f"last-{expected}")
                await asyncio.wait_for(capture.task, 4)
                self.assertEqual(capture._utterance.await_count, 7)
                self.assertTrue(capture._utterance.await_args.kwargs["confirmation"])
                self.assertEqual(submit.await_count, expected)
                self.assertEqual(self.mod.llm.calls, 0)
                self.assertFalse(self.mod._pending_actions)
                self.assertNotIn("ai.error", self.hub.names())

    async def test_motion_confirmation_is_bound_to_owner_and_not_replayed(self):
        await self.mod.handle_text("点头", conversation="a")
        await self.mod.handle_text("确认", conversation="b")
        self.assertEqual(self.hal.goals, [])
        await self.mod.disconnect_session("a")
        response = await self.mod.handle_text("确认", conversation="a")
        self.assertIn("没有待确认", response["speech"])

    async def test_voice_stop_ends_only_owned_capture_and_preserves_other_services(self):
        self.audio.cancel = Mock()
        await self.listen("alice", "one", True)
        await self.audio.opened.wait()
        self.audio.cancel.reset_mock()
        with self.assertRaises(ZeluxError) as err:
            await self.mod.cmd("voice_stop", {"_client_session": "bob"})
        self.assertEqual(err.exception.code, "busy")
        self.assertEqual(self.pipe.capture.session, "one")
        self.assertTrue((await self.mod.cmd("voice_stop", {"_client_session": "alice"}))["stopped"])
        self.assertEqual(self.pipe.capture.session, "")
        self.assertFalse(self.pipe._ending)
        self.assertFalse(self.mod._stop_flag.is_set())
        self.assertEqual(self.hal.moves, [])
        self.audio.cancel.assert_not_called()

    async def test_voice_stop_interrupts_slow_model_and_keeps_other_queued_speech(self):
        active, utterances = asyncio.Event(), []
        async def slow(text):
            utterances.append(text)
            if text == "alice":
                active.set()
                await asyncio.Future()
            return True
        self.hal.speak = slow
        current = self.pipe.say_nowait("alice", owner="alice")
        await active.wait()
        skipped = self.pipe.say_nowait("alice second", owner="alice")
        other = self.pipe.say_nowait("bob", owner="bob")
        with self.assertRaises(ZeluxError) as err:
            await self.mod.stop_voice("eve")
        self.assertEqual(err.exception.code, "busy")
        await self.mod.stop_voice("alice")
        self.assertTrue((await current)["skipped"])
        self.assertTrue((await skipped)["skipped"])
        self.assertEqual((await other)["engine"], "hal")
        self.assertEqual(utterances, ["alice", "bob"])
        self.assertEqual(self.hal.moves, [])
        streaming = asyncio.Event()
        async def stream(*a, **kw):
            streaming.set()
            await asyncio.Future()
        self.mod.llm.stream = stream
        chat = asyncio.create_task(self.mod.cmd("chat", {"text":"聊聊天", "_client_session":"alice"}))
        await streaming.wait()
        await self.mod.stop_voice("alice")
        with self.assertRaises(ZeluxError) as err:
            await chat
        self.assertEqual(err.exception.code, "cancelled")
        self.assertEqual(self.hal.moves, [])

    async def test_voice_stop_can_end_background_wake_without_stopping_monitor(self):
        self.mod.cfg["wake_enabled"] = True
        self.pipe.capture.configure()
        monitor = self.pipe.capture.monitor
        self.pipe.capture.command(True, "@wake", "wake-event")
        await self.audio.opened.wait()
        result = await self.mod.cmd("voice_stop", {"_client_session":"alice"})
        self.assertTrue(result["stopped"])
        self.assertFalse(monitor.done())
        self.assertIs(self.pipe.capture.monitor, monitor)
        self.assertFalse(self.audio.dialog)
        self.assertEqual(self.hal.moves, [])
