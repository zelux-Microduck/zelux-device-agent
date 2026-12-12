"""CAD telemetry must be read-only, timestamped and independent of maintenance."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from zeluxd.modules.robot import Module


class RobotTelemetryTests(unittest.IsolatedAsyncioTestCase):
    def make(self):
        return Module(SimpleNamespace(hal=None, config=SimpleNamespace(mode="radxa", robotd_socket="/run/robotd.sock")))

    def message(self, stamp=123):
        return {"method": "robot.state", "params": {"joints": [0.1] * 15, "t_ns": stamp, "safety": {"gravity": [0, 0, -1]}}}

    def test_new_samples_not_repeated_frames_determine_freshness(self):
        module = self.make()
        with patch("zeluxd.modules.robot.time.monotonic", return_value=10):
            module._accept(self.message())
            self.assertTrue(module.state()["robot"]["telemetry"]["fresh"])
        with patch("zeluxd.modules.robot.time.monotonic", return_value=10.3):
            module._accept(self.message())
            self.assertIsNone(module.state()["robot"]["state"])
            module._accept(self.message(124))
            self.assertIsNotNone(module.state()["robot"]["state"])

    def test_invalid_frames_never_publish_pose(self):
        module = self.make()
        for message in [None, [], {}, {"method": "other"}, self.message(0)]:
            module._accept(message)
        frame = self.message()
        frame["params"]["joints"][0] = float("nan")
        module._accept(frame)
        self.assertIsNone(module.state()["robot"]["state"])

    def test_motion_diagnostics_are_forwarded_only_while_sample_is_fresh(self):
        module = self.make()
        message = self.message()
        message['params']['move'] = {'requested': [.2, 0, 0], 'applied': [.05, 0, 0],
                                     'limited_by': ['trial']}
        message['params']['policy'] = 'walk'
        message['params']['loop'] = {'achieved_hz': 50}
        with patch('zeluxd.modules.robot.time.monotonic', return_value=10):
            module._accept(message)
            self.assertEqual(module.state()['robot']['state']['move'], message['params']['move'])
            self.assertEqual(module.state()['robot']['state']['loop'], message['params']['loop'])
        with patch('zeluxd.modules.robot.time.monotonic', return_value=10.3):
            self.assertIsNone(module.state()['robot']['state'])

    async def test_subscription_uses_ipc_only_and_closes_on_cancel(self):
        module = self.make()
        reader = asyncio.StreamReader()
        writer = SimpleNamespace(write=lambda value: sent.append(value), drain=AsyncMock(), close=lambda: closed.append(True), wait_closed=AsyncMock())
        sent, closed = [], []
        reader.feed_data((json.dumps(self.message()) + "\n").encode())
        with patch("asyncio.open_unix_connection", AsyncMock(return_value=(reader, writer)), create=True):
            task = asyncio.create_task(module._stream())
            for _ in range(10):
                await asyncio.sleep(0)
                if module._frame:
                    break
            self.assertIsNotNone(module._frame)
            self.assertEqual(json.loads(sent[0])["method"], "robot.subscribe")
            self.assertEqual(json.loads(sent[0])["params"], {})
            query = json.loads(sent[1])
            self.assertEqual(query["method"], "robot.health")
            recovery = {"request_id": 19, "phase": "standing", "walk_ready": True}
            reply = {"id": query["id"], "result": {"execution": {"ground_recovery": recovery},
                     "control_loop": {"last_tick_age_ms": 8}, "healthy": True, "imu": {"ready": True}}}
            for message in [{**reply, "id": query["id"] + 20}, reply]:
                reader.feed_data((json.dumps(message) + "\n").encode())
                for _ in range(10):
                    await asyncio.sleep(0)
                frame = module.state()["robot"]["state"]
                if message is reply:
                    self.assertEqual(frame["execution"]["ground_recovery"], recovery)
                else:
                    self.assertNotIn("execution", frame)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(closed)
        self.assertIsNone(module.state()["robot"]["state"])
        self.assertIsNone(module._execution)

    def test_walk_fault_uses_live_health_even_without_a_recovery_request(self):
        module = self.make()
        execution = {"state": "fault", "policy_enabled": False, "fault": "walk IMU feedback timed out"}
        health = {"execution": execution, "control_loop": {"last_tick_age_ms": 20}}
        with patch("zeluxd.modules.robot.time.monotonic", return_value=10):
            module._accept(self.message())
            module._accept_health({"result": health}, 10)
            self.assertEqual(module.state()["robot"]["state"]["execution"], execution)
        with patch("zeluxd.modules.robot.time.monotonic", return_value=10.24):
            module._accept(self.message(124))
            self.assertNotIn("execution", module.state()["robot"]["state"])

    def test_health_cannot_outlive_its_tick_or_enable_walking_without_ready_sensors(self):
        module = self.make()
        health = {"execution": {"ground_recovery": {"phase": "standing", "walk_ready": True}},
                  "control_loop": {"last_tick_age_ms": 75}, "healthy": True, "imu": {"ready": False}}
        with patch("zeluxd.modules.robot.time.monotonic", return_value=10.1):
            module._accept(self.message())
            module._accept_health({"result": health}, 10)
            self.assertFalse(module.state()["robot"]["state"]["execution"]["ground_recovery"]["walk_ready"])
        with patch("zeluxd.modules.robot.time.monotonic", return_value=10.18):
            module._accept(self.message(124))
            self.assertNotIn("execution", module.state()["robot"]["state"])
            health["control_loop"]["last_tick_age_ms"] = 101
            module._accept_health({"result": health}, 10.18)
            self.assertNotIn("execution", module.state()["robot"]["state"])

    def test_rate_counts_distinct_samples(self):
        module = self.make()
        for index in range(51):
            with patch("zeluxd.modules.robot.time.monotonic", return_value=10 + index / 50):
                module._accept(self.message(index + 1))
                module._accept(self.message(index + 1))
        with patch("zeluxd.modules.robot.time.monotonic", return_value=11):
            self.assertEqual(module.state()["robot"]["telemetry"]["sample_hz"], 50)
