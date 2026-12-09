import asyncio
import logging
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from skills.music import handler as music
from zeluxd import audio_playback
from zeluxd.errors import ZeluxError
from zeluxd.hal.radxa import RadxaHal
from zeluxd.modules import ai


PCM = "plughw:CARD=sample,DEV=2"


class PlayerRoutingTest(unittest.TestCase):
    def test_commands_keep_player_options_and_override_only_the_child(self):
        with patch.dict(os.environ, {"SDL_AUDIO_DEVICE_NAME": "HDMI", "AUDIODEV": "other"}), \
                patch.object(audio_playback.subprocess, "Popen") as spawn:
            for player in ("mpv", "ffplay", "aplay"):
                with self.subTest(player=player):
                    command = [player, "input.wav"]
                    audio_playback.start_player(command, None)
                    self.assertEqual(spawn.call_args.args[0], command)
                    self.assertIsNone(spawn.call_args.kwargs["env"])
                    audio_playback.start_player(command, PCM)
                    args = spawn.call_args.args[0]
                    if player == "mpv":
                        self.assertIn(f"--audio-device=alsa/{PCM}", args)
                    elif player == "aplay":
                        self.assertEqual(args[1:3], ["-D", PCM])
                    else:
                        env = spawn.call_args.kwargs["env"]
                        self.assertEqual(env["AUDIODEV"], PCM)
                        self.assertEqual(env["SDL_AUDIODRIVER"], "alsa")
                        self.assertNotIn("SDL_AUDIO_DEVICE_NAME", env)
                    self.assertEqual(args[-1], "input.wav")
            self.assertEqual(os.environ["AUDIODEV"], "other")
            with self.assertRaises(ValueError):
                audio_playback.start_player(["paplay", "input.wav"], PCM)


class MediaConsumersTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mod = SimpleNamespace(
            ctx=object(), _loop=asyncio.get_running_loop(), _stop_flag=asyncio.Event(),
            log=logging.getLogger("test.audio"),
            config=SimpleNamespace(state_dir=self.root, models_dir=self.root),
            skill_cfg=lambda _: {}, cfg={}, hal=Mock(),
        )
        self.pipeline = ai.Pipeline(self.mod)

    async def test_music_resolves_each_spawn_including_next_and_keeps_stop_available(self):
        song_dir = self.root / "music"
        song_dir.mkdir()
        (song_dir / "one.wav").touch()
        (song_dir / "two.wav").touch()
        ctx = ai.SkillContext(self.mod, SimpleNamespace(id="music"))
        with patch.object(music, "_which", return_value="mpv"):
            player = music._Player(ctx)
        with patch.object(music, "threading", Thread=Mock()), \
                patch.object(ai.hardware, "playback_device", new_callable=AsyncMock) as route, \
                patch.object(ai, "start_player") as spawn:
            route.side_effect = [None, PCM, ZeluxError("扬声器不可用", "unavailable")]
            await asyncio.to_thread(player.play)
            self.assertIsNone(spawn.call_args.args[1])
            first = spawn.return_value
            first.wait.return_value = 0
            await asyncio.to_thread(player._watch, first)
            self.assertEqual(spawn.call_args.args[1], PCM)
            self.assertEqual(player.track.stem, "two")
            with self.assertRaisesRegex(ZeluxError, "扬声器不可用"):
                await asyncio.to_thread(player.next)
            player.stop()
            self.assertEqual(spawn.call_count, 2)
            self.assertEqual(route.await_count, 3)
            self.assertTrue(player.stopped)

    async def test_blocked_tts_route_never_invokes_hal_or_piper(self):
        with patch.object(ai.hardware, "playback_device", side_effect=ZeluxError("未部署")), \
                patch.object(self.pipeline, "capabilities") as cap, \
                patch.object(self.pipeline, "_play_piper", new_callable=AsyncMock) as piper:
            try:
                for mode in ("text", "piper"):
                    cap.return_value = {"tts": {"mode": mode}}
                    result = await self.pipeline.say("测试")
                    self.assertEqual((result["engine"], result["reason"]), ("error", "未部署"))
                piper.assert_not_called()
                self.mod.hal.speak.assert_not_called()
            finally:
                await self.pipeline.stop()

    async def test_ai_say_preserves_route_error_and_default_output(self):
        self.mod.pipeline = self.pipeline
        self.mod.hal.speak = AsyncMock(return_value=True)
        with patch.object(ai.hardware, "playback_device", new_callable=AsyncMock) as route, \
                patch.object(self.pipeline, "capabilities", return_value={"tts": {"mode": "text"}}):
            route.side_effect = [ZeluxError("部署中", "not_ready"), None, PCM]
            try:
                with self.assertRaises(ZeluxError) as failed:
                    await ai.Module.cmd(self.mod, "say", {"text": "测试"})
                self.assertEqual((str(failed.exception), failed.exception.code), ("部署中", "not_ready"))
                self.mod.hal.speak.assert_not_awaited()
                await ai.Module.cmd(self.mod, "say", {"text": "默认输出"})
                self.mod.hal.speak.assert_awaited_with("默认输出")
                await ai.Module.cmd(self.mod, "say", {"text": "配置输出"})
                self.mod.hal.speak.assert_awaited_with("配置输出", playback_device=PCM)
            finally:
                await self.pipeline.stop()

    async def test_stop_waits_for_output_cleanup_and_skips_queued_speech(self):
        speaking, cleaning, released = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def speak(*args, **kwargs):
            speaking.set()
            try:
                await asyncio.Future()
            finally:
                cleaning.set()
                await released.wait()

        self.mod.hal.speak = AsyncMock(side_effect=speak)
        with patch.object(ai.hardware, "playback_device", return_value=PCM), \
                patch.object(self.pipeline, "capabilities", return_value={"tts": {"mode": "text"}}):
            current = self.pipeline.say_nowait("第一句")
            await asyncio.wait_for(speaking.wait(), 1)
            queued = self.pipeline.say_nowait("第二句")
            stopping = asyncio.create_task(self.pipeline.stop())
            try:
                await asyncio.wait_for(cleaning.wait(), 1)
                self.assertFalse(stopping.done())
                self.assertTrue((await queued)["skipped"])
                self.assertTrue((await self.pipeline.say_nowait("停止时"))["skipped"])
            finally:
                released.set()
                await asyncio.wait_for(stopping, 1)
            self.assertTrue((await current)["skipped"])
            self.mod.hal.speak.assert_awaited_once()

    async def test_piper_uses_selected_pcm_and_reaps_synth_if_output_fails(self):
        with patch.object(self.pipeline, "capabilities", return_value={"tts": {"rate": 22050}}), \
                patch.object(ai, "_which", side_effect=lambda name: name), \
                patch.object(ai, "_newest", return_value=self.root / "model.onnx"), \
                patch.object(ai.subprocess, "Popen") as synth, \
                patch.object(ai, "start_player") as start:
            synth.return_value.wait.return_value = 0
            start.return_value.wait.return_value = 0
            await self.pipeline._play_piper("测试", 0, Mock(), PCM)
            cmd, device = start.call_args.args
            self.assertEqual(device, PCM)
            self.assertEqual(cmd, ["aplay", "-q", "-r", "22050", "-f", "S16_LE", "-t", "raw", "-"])
            self.assertIs(start.call_args.kwargs["stdin"], synth.return_value.stdout)
            synth.return_value.wait.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "Piper 语音合成失败"):
                await self.pipeline._play_piper("测试", 0, Mock(), PCM)
            start.side_effect = OSError("player gone")
            with self.assertRaises(OSError):
                await self.pipeline._play_piper("测试", 0, Mock(), PCM)
            self.assertEqual(synth.return_value.kill.call_count, 3)
            self.assertEqual(self.pipeline._procs, [])

    async def test_edge_rechecks_route_after_synthesis(self):
        edge = Mock()
        edge.Communicate.return_value.save = AsyncMock()
        with patch.dict("sys.modules", {"edge_tts": edge}), \
                patch.object(ai, "_which", side_effect=lambda name: name if name == "ffplay" else None), \
                patch.object(ai.hardware, "playback_device", new_callable=AsyncMock) as route, \
                patch.object(ai, "start_player") as start:
            route.side_effect = [PCM, ZeluxError("部署中", "unavailable")]
            start.return_value.wait.return_value = 0
            await self.pipeline._play_edge("测试", 0, Mock())
            cmd, device = start.call_args.args
            self.assertEqual((cmd[0], device), ("ffplay", PCM))
            with self.assertRaises(ZeluxError):
                await self.pipeline._play_edge("测试", 0, Mock())
            self.assertEqual(start.call_count, 1)
            self.assertEqual(edge.Communicate.return_value.save.await_count, 2)

    async def test_espeak_synthesizes_to_wav_for_explicit_device(self):
        process = MagicMock(returncode=0)
        process.wait = AsyncMock(return_value=0)
        with patch("shutil.which", return_value="espeak-ng"), \
                patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process) as spawn:
            hal = RadxaHal.__new__(RadxaHal)
            self.assertTrue(await hal.speak("测试", playback_device=PCM))
            synth, play = spawn.await_args_list
            self.assertIn("--stdout", synth.args)
            self.assertEqual(play.args, ("aplay", "-D", PCM, "-q"))
            self.assertIs(play.kwargs["stdin"], synth.kwargs["stdout"])
            spawn.reset_mock()
            self.assertTrue(await hal.speak("测试"))
            self.assertEqual(spawn.await_count, 1)
            self.assertNotIn("--stdout", spawn.await_args.args)
            process.wait.side_effect = [0, 1]
            with self.assertRaisesRegex(RuntimeError, "无法向所选扬声器播放"):
                await hal.speak("测试", playback_device=PCM)
        with patch("shutil.which", return_value=None):
            self.assertFalse(await hal.speak("测试", playback_device=PCM))
