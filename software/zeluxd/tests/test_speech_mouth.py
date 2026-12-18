"""Replay PCM through the real mixer and pad, without opening a device."""
import asyncio
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from zeluxd.errors import ZeluxError
from zeluxd.host_audio import HostAudio
from zeluxd.modules.pad import Module as Pad
from zeluxd.modules.robot import Module as Robot
from zeluxd.robotd_motion import RobotdMotion, RobotdRefused


class BufferedPCM:
    """Hold the whole fixture in the device buffer until the test ends it."""

    def __init__(self):
        self.frames = 0
        self.draining = asyncio.Event()
        self.loop = asyncio.get_running_loop()
        self.finish = threading.Event()

    def write(self, data, interrupted):
        self.frames += len(data) // 4

    def delay(self):
        return self.frames

    def drain(self, interrupted):
        self.loop.call_soon_threadsafe(self.draining.set)
        while not self.finish.wait(.005):
            if interrupted():
                raise InterruptedError

    def close(self):
        pass


class SpeechMouthTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.now = 100.0
        clock = SimpleNamespace(monotonic=lambda: self.now)
        for module in ("host_audio_stream", "modules.pad", "modules.robot"):
            self.enterContext(patch("zeluxd." + module + ".time", clock))
        self.pcm = BufferedPCM()
        route = AsyncMock(return_value={"device": "fake", "rate": 48000, "channels": 2})
        self.audio = HostAudio(route, socket_path=False, pcm_factory=lambda *_: self.pcm)
        await self.audio.start()
        self.addAsyncCleanup(self.audio.close)
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.hal = SimpleNamespace(move=AsyncMock(), drive_mouth=AsyncMock(), held_mouth=AsyncMock(),
                                   drive=AsyncMock(return_value={"accepted": True}))
        self.hub = SimpleNamespace(estop={"state": "ready"}, audio=self.audio, log_line=Mock())
        ctx = SimpleNamespace(hub=self.hub, hal=self.hal,
                              config=SimpleNamespace(mode="linux", state_dir=Path(root)))
        self.robot, self.pad = Robot(ctx), Pad(ctx)
        self.hub.modules = {"robot": self.robot, "pad": self.pad}
        self.feedback()

    def feedback(self, policy="walk", **execution):
        self.robot._accept({"method": "robot.state", "params": {
            "joints": [0] * 15, "policy": policy, "t_ns": int(self.now * 1e9),
            "execution": {"state": "policy", "policy_enabled": True, **execution}}})

    async def enable(self):
        result = await self.pad.cmd("drive", {"on": True, "_client_session": "web"})
        self.owner = {"_client_session": "web", "lease_generation": result["lease_generation"]}

    async def play(self, levels, kind="speech", ipc=False):
        data = b"".join(struct.pack("<hh", value, -value) * 480 for value in levels)
        if ipc:
            job = await self.audio._begin(48000, 2, kind, None)
            await self.audio._mixer.put(job, data)
            self.audio._mixer.end(job)
            self.playing = job.done
        else:
            self.playing = asyncio.create_task(self.audio.play_pcm(data, 48000, 2, kind))
        self.addAsyncCleanup(self.end_playback)
        await asyncio.wait_for(self.pcm.draining.wait(), 2)

    async def end_playback(self):
        self.pcm.finish.set()
        await asyncio.gather(self.playing, return_exceptions=True)

    async def tick(self, ms):
        self.now = 100.0 + ms / 1000
        await self.pad._send_speed(0, 0, 0)
        return self.pad._mouth_sent

    def resting(self, phase="idle", state="holding", armed=True, fallen=False):
        self.robot._accept({"method": "robot.state", "params": {
            "joints": [0] * 15, "t_ns": int(self.now * 1e9), "policy": "walk" if phase == "standing" else "held",
            "safety": {"fallen": fallen, "limp": False}}})
        self.robot._accept_health({"result": {"healthy": True, "imu": {"ready": True},
            "control_loop": {"last_tick_age_ms": 5}, "execution": {"state": state, "policy_enabled": False,
                "driver": {"armed": armed}, "ground_recovery": {
                    "phase": phase, "request_id": 17, "walk_ready": phase == "standing"}}}}, self.now)

    async def test_held_home_follows_speech_without_browser_or_velocity(self):
        self.resting()
        await self.pad._held_speech_tick()
        await self.play([900] * 16)
        for offset in (.005, .050, .095):
            self.now = 100 + offset
            await self.pad._held_speech_tick()
        frames = self.hal.held_mouth.await_args_list
        self.assertEqual(len(frames), 3)  # refresh even at constant level
        self.assertTrue(all(f.args[0] >= .2 and f.args[1] is None for f in frames))
        self.audio.cancel("speech")
        await self.pad._held_speech_tick()
        self.hal.held_mouth.assert_awaited_with(0, None)
        self.hal.drive.assert_not_awaited()
        self.hal.move.assert_not_awaited()
        self.hal.drive_mouth.assert_not_awaited()

    async def test_confirmed_stand_without_start_walk_and_no_replay_after_stop(self):
        self.hub.estop = {"state": "pending"}
        self.hal.robot_init = AsyncMock(return_value={"accepted": True, "ground_recovery": {"request_id": 17}})
        await self.pad._op_init({"_client_session": "web", "ground_recovery": True})
        self.resting("recovering")
        await self.pad._held_speech_tick()
        self.assertEqual(self.hub.estop["state"], "pending")
        self.resting("standing")
        await self.pad._held_speech_tick()
        await self.play([12000] * 17)
        self.now += .02
        await self.pad._held_speech_tick()
        self.hal.held_mouth.assert_awaited_once_with(.25, 17)
        self.pad.inhibit()
        await self.pad._held_speech_tick()
        self.assertEqual(self.hal.held_mouth.await_count, 1)
        self.hal.drive.assert_not_awaited()

    async def test_unarmed_recovery_fault_and_stale_holds_never_move(self):
        await self.play([8000] * 18)
        for args in ({"state": "limp"}, {"armed": False}, {"state": "fault"}, {"fallen": True},
                     {"phase": "failed"}, {"state": "parking"}, {"phase": "recovering"}):
            self.resting(**args)
            await self.pad._held_speech_tick()
            self.assertIsNone(self.pad._held_epoch)
        self.now += .04
        self.resting()
        await self.pad._held_speech_tick()  # no replay of a job that started while limp
        self.robot._sample_at -= 1
        await self.pad._held_speech_tick()
        self.hal.held_mouth.assert_not_awaited()
        self.assertIsNone(self.pad._held_epoch)

    async def test_hold_rpc_never_acquires_or_drops_driving_connection(self):
        motion = RobotdMotion("/unused")
        motion._call_once = AsyncMock()
        await motion.held_mouth(.25, None)
        motion._call_once.assert_awaited_once_with("robot.mouth", {"open": .25})
        reader, writer = object(), object()
        motion._drive_reader, motion._drive_writer, motion._stand_id = reader, writer, 17
        motion._exchange = AsyncMock(side_effect=RobotdRefused("Stand still in progress"))
        with self.assertRaises(RobotdRefused):
            await motion.held_mouth(.25, 17)
        self.assertIs(motion._drive_writer, writer)
        motion.enabled = True
        with self.assertRaises(RobotdRefused):
            await motion.held_mouth(.25, 17)
        motion._exchange.assert_awaited_once_with(reader, writer, "robot.mouth", {"open": .25})

    async def test_pcm_clock_volume_silence_and_completion(self):
        await self.enable()
        stamp = self.pad.voice_control_stamp()
        await self.play([0, 2048, 8192, 0, 0, 0, 0, 96, 16384])
        self.assertEqual(await self.tick(5), 0)  # Future samples are already buffered.
        quiet = await self.tick(15)
        self.assertGreater(quiet, 0)
        self.assertEqual(await self.tick(25), quiet)  # Rate limit the servo.
        self.assertGreater(await self.tick(56), quiet)
        self.assertEqual(await self.tick(65), 0)
        self.assertGreater(await self.tick(85), 0)
        self.pcm.finish.set()
        await self.playing
        self.assertEqual(await self.tick(86), 0)
        self.assertEqual(self.pad.voice_control_stamp(), stamp)
        self.assertTrue(all(c.args == (0, 0, 0) for c in self.hal.move.await_args_list))

    async def test_cancel_closes_immediately_unless_a_trigger_is_held(self):
        await self.enable()
        await self.play([20000] * 14)
        self.assertEqual(await self.tick(1), .25)
        self.assertEqual(await self.tick(45), .5)
        self.assertEqual(await self.tick(90), .6)
        await self.pad.cmd("sticks", {**self.owner, "seq": 1, "lt": .1})
        self.assertEqual(await self.tick(91), .1)
        self.audio.cancel("speech")
        with self.assertRaises(ZeluxError):
            await self.playing
        self.assertEqual(await self.tick(92), .1)
        await self.pad.cmd("sticks", {**self.owner, "seq": 2})
        self.assertEqual(await self.tick(93), 0)

    async def test_interrupt_drops_buffered_audio_and_stalled_playback_expires(self):
        await self.enable()
        await self.play([8000] + [0] * 5 + [8000] * 3)
        self.assertGreater(await self.tick(1), 0)
        self.assertEqual(await self.tick(45), 0)
        self.assertGreater(await self.tick(65), 0)
        self.audio.cancel()
        self.assertEqual(await self.tick(66), 0)
        self.assertEqual(await self.tick(85), 0)

    async def test_action_fault_stale_feedback_and_estop_override_speech(self):
        await self.enable()
        await self.play([8000] * 14)
        self.assertGreater(await self.tick(1), 0)
        self.feedback("ground_pick")
        self.assertEqual(await self.tick(2), 0)
        await self.pad.cmd("sticks", {**self.owner, "seq": 1, "rt": .9})
        self.assertEqual(await self.tick(3), .9)
        await self.pad.cmd("sticks", {**self.owner, "seq": 2})
        self.assertEqual(await self.tick(4), 0)
        self.feedback("roulade")
        self.assertEqual(await self.tick(5), 0)
        self.feedback(policy_enabled=False)
        self.assertEqual(await self.tick(6), 0)
        self.feedback(fault="error")
        self.assertEqual(await self.tick(7), 0)
        self.feedback()
        self.robot._sample_at -= 1
        self.assertEqual(await self.tick(8), 0)
        self.feedback()
        self.assertGreater(await self.tick(9), 0)
        self.hub.estop["state"] = "pending"
        self.assertEqual(await self.tick(10), 0)
        self.pad.inhibit("维护接管")
        self.assertEqual(await self.tick(11), 0)

    async def test_speech_cannot_arm_or_cross_into_a_new_session(self):
        await self.play([10000] * 10)
        self.assertEqual(await self.tick(1), 0)
        self.hal.drive.assert_not_awaited()
        await self.enable()
        self.assertEqual(await self.tick(10), 0)
        self.hal.drive_mouth.assert_not_awaited()

    async def test_lost_heartbeat_does_not_replay_the_same_utterance(self):
        await self.enable()
        await self.play([10000] * 10)
        self.assertGreater(await self.tick(1), 0)
        self.pad._last_sticks -= 1
        self.assertEqual(await self.tick(2), 0)
        await self.pad.cmd("sticks", {**self.owner, "seq": 1})
        self.assertEqual(await self.tick(3), 0)

    async def test_unconfirmed_jaw_command_neutralizes_and_drops_utterance(self):
        await self.enable()
        await self.play([10000] * 10)
        self.hal.drive_mouth.side_effect = [asyncio.TimeoutError(), None]
        self.assertIsNone(await self.tick(1))
        self.assertEqual(await self.tick(2), 0)
        self.assertEqual(await self.tick(60), 0)
        self.assertEqual(self.hal.drive_mouth.await_count, 2)

    async def test_observer_failure_cannot_break_driving_or_manual_control(self):
        await self.enable()
        await self.play([10000] * 10)
        self.assertGreater(await self.tick(1), 0)
        self.hub.audio = SimpleNamespace(speech_level=Mock(side_effect=RuntimeError("offline")))
        with self.assertLogs("zeluxd.pad", level="WARNING"):
            self.assertEqual(await self.tick(2), 0)
        await self.pad.cmd("sticks", {**self.owner, "seq": 1, "rt": .8})
        self.assertEqual(await self.tick(3), .8)
        self.assertTrue(self.pad._armed)

    async def test_speed_failure_and_new_heartbeat_do_not_replay_speech(self):
        await self.enable()
        await self.play([10000] * 10)
        self.assertGreater(await self.tick(1), 0)
        self.hal.move.side_effect = [asyncio.TimeoutError(), None]
        self.assertEqual(await self.tick(2), 0)
        await self.pad.cmd("sticks", {**self.owner, "seq": 1})
        self.assertEqual(await self.tick(3), 0)

    async def test_wake_effect_does_not_move_mouth(self):
        await self.enable()
        await self.play([16000], "effect")
        self.assertEqual(await self.tick(5), 0)
        self.hal.drive_mouth.assert_not_awaited()

    async def test_external_audio_kind_does_not_grant_motion(self):
        await self.enable()
        await self.play([16000], ipc=True)
        self.assertEqual(await self.tick(5), 0)
        self.hal.drive_mouth.assert_not_awaited()
