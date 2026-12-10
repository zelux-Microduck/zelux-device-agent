import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from zelux_drivers.radxa.servo import simulation_center_profile
from zeluxd.errors import ZeluxError
from zeluxd.hal.base import JOINT_IDS
from zeluxd.hub import Hub
from zeluxd.modules.servos import Module, pose_ticks
from zeluxd.servo_pose import PoseMove, SETTLED_TICKS, STEP, TOLERANCE


class FeedbackBus:
    def __init__(self):
        self.pos = dict.fromkeys(JOINT_IDS, 1400)
        self.goal = dict(self.pos)
        self.torque = dict.fromkeys(JOINT_IDS, False)
        self.limits = dict.fromkeys(JOINT_IDS, (0, 4095))
        self.trace = []
        self.first_write = asyncio.Event()
        self.stuck = set()
        self.deadband = {}
        self.missing = None

    def snapshot_servos(self):
        return {"maintenance": simulation_center_profile()}

    async def read_all(self):
        for sid in JOINT_IDS:
            if self.torque[sid] and sid not in self.stuck:
                delta = self.goal[sid] - self.pos[sid]
                travel = min(20, max(0, abs(delta) - self.deadband.get(sid, 0)))
                self.pos[sid] += travel if delta > 0 else -travel
        self.trace.append(("sample", dict(self.pos)))
        return {"source": "robotd", "leg_ids_mirrored": True, "items": [
            {"id": sid, "pos": self.pos[sid], "torque": self.torque[sid], "model_direction": -1,
             "speed": 0, "load": 3.0}
            for sid in JOINT_IDS if sid != self.missing]}

    async def servo_pose_limits(self, sid):
        return self.limits[sid]

    async def servo_torque(self, on, ids=None):
        ids = list(JOINT_IDS) if ids is None else ids
        self.trace.append(("on" if on else "off", ids))
        for sid in ids:
            self.torque[sid] = on
            self.goal[sid] = self.pos[sid]

    async def write_goal_batch(self, goals, speed):
        assert 0 < speed <= 200 and len(goals) <= 2
        for sid, value in goals.items():
            assert self.torque[sid]
            assert abs(self.goal[sid] - value) <= STEP
            assert abs(self.pos[sid] - value) <= STEP
        self.trace.append(("goals", goals.copy()))
        self.goal.update(goals)
        self.first_write.set()

    async def relax(self):
        await self.servo_torque(False)


class PoseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = SimpleNamespace(state_dir=Path(directory.name))
        self.bus = FeedbackBus()
        self.hub = Hub(config)
        self.hub.hal = self.bus
        mod = Module(SimpleNamespace(hal=self.bus, hub=self.hub, config=config, state={}))
        self.hub.modules["servos"] = mod
        self.hub.locks["servos"] = asyncio.Lock()
        await mod.start()
        mod._session = {"since": 1}
        self.enterContext(patch("zeluxd.servo_pose.INTERVAL", 0.001))
        self.enterContext(patch("zeluxd.servo_pose.STILL_INTERVAL", 0.001))

    def pose(self, name="zero"):
        return self.hub.dispatch("servo.pose", {"name": name})

    async def test_zero_uses_bounded_pairs_and_confirms_measured_positions_twice(self):
        result = await self.pose()
        self.assertTrue(result["confirmed"])
        self.assertTrue(all(abs(pos - 2048) <= TOLERANCE for pos in result["positions"].values()))
        self.assertTrue(all(self.bus.torque.values()))
        groups = [ids for op, ids in self.bus.trace if op == "on"]
        self.assertEqual(sorted(sid for ids in groups for sid in ids), JOINT_IDS)
        self.assertTrue(all(len(ids) <= 2 for ids in groups))
        self.assertEqual([op for op, _ in self.bus.trace[-2:]], ["sample", "sample"])

    async def test_stand_preserves_runtime_direction_and_leg_mirroring(self):
        result = await self.pose("stand")
        targets = pose_ticks("stand", dict.fromkeys(JOINT_IDS, -1), leg_ids_mirrored=True)
        self.assertEqual([result["goals"][str(sid)] for sid in JOINT_IDS], targets)

    async def test_fourteen_tick_lag_in_both_directions_keeps_advancing(self):
        self.bus.pos[10] = 1959  # first goal 1991, measured position settles at 1977
        self.bus.pos[20] = 2137
        self.bus.deadband.update({10: 14, 20: 14})
        result = await self.pose()
        self.assertTrue(result["confirmed"])
        self.assertEqual(result["positions"]["10"], 2048 - 14)
        self.assertEqual(result["positions"]["20"], 2048 + 14)
        self.assertEqual([self.bus.goal[sid] for sid in (10, 20)], [2048, 2048])

    async def test_persistent_error_outside_final_window_is_not_confirmed(self):
        self.bus.deadband[10] = SETTLED_TICKS + 1
        with patch("zeluxd.servo_pose.STALL_SECONDS", 0.035):
            with self.assertRaisesRegex(ZeluxError, "10 号.*指令 2048.*已全部卸力"):
                await self.pose()
        self.assertFalse(any(self.bus.torque.values()))

    async def test_previous_group_drift_must_recover_before_confirmation(self):
        for duration in (1, 10000):
            with self.subTest(duration=duration):
                self.bus.pos = dict.fromkeys(JOINT_IDS, 2048)
                self.bus.torque = dict.fromkeys(JOINT_IDS, False)
                read = self.bus.read_all
                samples = 0

                async def drift():
                    nonlocal samples
                    snap = await read()
                    if self.bus.torque[34] and samples < duration:
                        samples += 1
                        next(row for row in snap["items"] if row["id"] == 10)["pos"] += SETTLED_TICKS + 1
                    return snap

                with patch.object(self.bus, "read_all", drift), patch("zeluxd.servo_pose.STALL_SECONDS", 0.035):
                    if duration == 1:
                        result = await self.pose()
                        self.assertEqual(result["positions"]["10"], 2048)
                    else:
                        with self.assertRaisesRegex(ZeluxError, "10 号.*偏离.*已全部卸力"):
                            await self.pose()
                        self.assertFalse(any(self.bus.torque.values()))

    async def test_stall_stops_before_next_group_and_unloads(self):
        self.bus.stuck.add(10)
        with patch("zeluxd.servo_pose.STALL_SECONDS", 0.035):
            with self.assertRaisesRegex(ZeluxError, "10 号.*未跟上.*已全部卸力"):
                await self.pose()
        self.assertEqual(len([1 for op, _ in self.bus.trace if op == "on"]), 1)
        self.assertFalse(any(self.bus.torque.values()))

    async def test_sit_and_fold_finish_from_reported_hip_yaw_position(self):
        for name in ("sit", "fold"):
            with self.subTest(name=name):
                self.bus.pos = dict.fromkeys(JOINT_IDS, 2048)
                self.bus.torque = dict.fromkeys(JOINT_IDS, False)
                self.bus.pos[10] = 2028
                self.bus.deadband[10] = 20
                result = await self.pose(name)
                self.assertTrue(result["confirmed"])
                self.assertEqual(result["positions"]["10"], 2028)
                self.assertEqual(result["goals"]["10"], 2048)
                for sid in JOINT_IDS:
                    self.assertEqual(self.bus.goal[sid], result["goals"][str(sid)])
                if name == "sit":
                    self.assertEqual(abs(self.bus.goal[31] - 2048), 1024)

    def test_near_goal_requires_continuous_light_stationary_feedback(self):
        move = PoseMove(self.bus)
        row = {"pos": 2028, "speed": 0, "load": -2.0}
        def arrived(t, **changes):
            return move.at_final_goal(10, {**row, **changes}, 2048, t)
        for t in (0, .1, .2):
            self.assertFalse(arrived(t))
        self.assertTrue(arrived(.3))
        for key, value in (("speed", 1), ("load", -11), ("load", None), ("load", float("nan")),
                           ("speed", None), ("pos", 2025)):
            self.assertFalse(arrived(.31, **{key: value}))
            self.assertFalse(arrived(.32))
        self.assertFalse(arrived(.50))  # feedback gap resets the window
        self.assertFalse(arrived(.60, pos=2031))  # motion inside the window restarts it too
        self.assertFalse(arrived(.70, pos=2031))
        self.assertFalse(arrived(.80, pos=2031))
        self.assertTrue(arrived(.90, pos=2031))

    async def test_invalid_late_joint_refuses_before_any_torque(self):
        self.bus.limits[34] = (100, 2000)
        with self.assertRaisesRegex(ZeluxError, "34 号.*限位"):
            await self.pose()
        self.bus.limits[34] = (0, 4095)
        self.bus.pos[34] = 65500
        with self.assertRaisesRegex(ZeluxError, "34 号.*单圈"):
            await self.pose()
        self.assertFalse(any(op in ("on", "goals") for op, _ in self.bus.trace))

    async def test_missing_feedback_during_motion_unloads(self):
        job = asyncio.create_task(self.pose())
        await self.bus.first_write.wait()
        self.bus.missing = 34
        with self.assertRaisesRegex(ZeluxError, "完整.*已全部卸力"):
            await job
        self.assertEqual(self.bus.trace[-1][0], "off")

    async def test_already_moving_joint_refuses_before_powering_another(self):
        self.bus.torque[34] = True
        self.bus.goal[34] = 2000
        with self.assertRaisesRegex(ZeluxError, "34 号.*移动"):
            await self.pose()
        self.assertFalse(any(op in ("on", "off", "goals") for op, _ in self.bus.trace))

    async def test_stop_requests_preempt_and_never_rearm(self):
        for command, args in (("servo.torque", {"on": False}), ("relax", {})):
            with self.subTest(command=command):
                self.bus.trace.clear()
                self.bus.first_write.clear()
                job = asyncio.create_task(self.pose())
                await self.bus.first_write.wait()
                result = await self.hub.dispatch(command, args)
                self.assertTrue(result["ok"])
                with self.assertRaisesRegex(ZeluxError, "中止"):
                    await job
                self.assertEqual(self.bus.trace[-1][0], "off")
                self.assertFalse(any(self.bus.torque.values()))

    async def test_websocket_cancellation_drains_and_unloads(self):
        job = asyncio.create_task(self.pose())
        await self.bus.first_write.wait()
        job.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await job
        self.assertEqual(self.bus.trace[-1][0], "off")
        self.assertFalse(self.hub.locks["servo"].locked())
