import asyncio
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from zeluxd.errors import ZeluxError
from zeluxd.modules.sysmod import Module


class HostWifiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = SimpleNamespace(mode="linux", robotd_socket="/run/robotd.sock")
        self.module = Module(SimpleNamespace(config=self.config, hub=Mock(), hal=Mock()))
        self.robot = self.enterContext(patch("zeluxd.host_wifi.RobotdMotion", autospec=True)).return_value
        self.robot.read_health.return_value = {"execution": {"state": "limp", "policy_enabled": False}}
        self.robot.call.return_value = {"active": False}
        self.connect = self.enterContext(patch("asyncio.open_unix_connection", create=True, new_callable=AsyncMock))
        self.reader, self.writer = AsyncMock(), AsyncMock()
        self.writer.write, self.writer.close = Mock(), Mock()
        self.connect.return_value = self.reader, self.writer
        self.args = {"confirm": True, "ssid": "test #1", "password": " example#1 "}
        self.trial = "f" * 32

    async def test_only_explicit_target_reaches_wifi_service_after_idle_check(self):
        result = {"trial": self.trial, "phase": "starting", "target": "test #1"}
        self.reader.readline.return_value = json.dumps({"ok": True, "result": result}).encode()
        reply = await self.module.cmd("wifi_connect", {**self.args, "path": "/elsewhere"})
        self.assertEqual(reply, result)
        self.robot.read_health.assert_awaited_once()
        self.robot.call.assert_awaited_once_with("robot.servoSession", {"action": "status"})
        self.connect.assert_awaited_once_with("/run/zelux-wifi/control.sock")
        self.assertEqual(json.loads(self.writer.write.call_args.args[0]),
                         {"action": "connect", "ssid": "test #1", "password": " example#1 "})
        self.module.ctx.hub.log_line.assert_not_called()
        self.writer.close.assert_called_once()

    async def test_no_trial_during_drive_or_maintenance_or_unknown_state(self):
        for state in ["policy", "holding", "parking", "fault", None]:
            self.robot.read_health.return_value = {"execution": {"state": state, "policy_enabled": False}}
            with self.assertRaises(ZeluxError):
                await self.module.cmd("wifi_connect", self.args)
        self.robot.read_health.return_value = {"execution": {"state": "limp", "policy_enabled": False}}
        for session in ({"active": True}, {}):
            self.robot.call.return_value = session
            with self.assertRaises(ZeluxError):
                await self.module.cmd("wifi_connect", self.args)
        self.robot.call.side_effect = asyncio.TimeoutError()
        with self.assertRaises(ZeluxError):
            await self.module.cmd("wifi_connect", self.args)
        self.connect.assert_not_called()

    async def test_confirmation_and_limited_trial_operations(self):
        for op, args in [("wifi_connect", {**self.args, "confirm": 1}), ("wifi_keep", {}),
                         ("wifi_revert", {"trial": "expired"})]:
            with self.assertRaises(ZeluxError):
                await self.module.cmd(op, args)
        self.connect.assert_not_called()
        self.reader.readline.return_value = b'{"ok":true,"result":{}}\n'
        for action in ("status", "scan", "keep", "revert"):
            await self.module.cmd("wifi_" + action, {**self.args, "trial": self.trial})
            message = json.loads(self.writer.write.call_args.args[0])
            expected = {"action": action}
            if action in ("keep", "revert"):
                expected["trial"] = self.trial
            self.assertEqual(message, expected)
        self.robot.read_health.assert_not_awaited()
        self.config.mode = "sim"
        with self.assertRaises(ZeluxError):
            await self.module.cmd("wifi_connect", self.args)
        self.assertEqual(self.connect.await_count, 4)

    async def test_missing_service_or_invalid_response_never_reports_success(self):
        self.reader.readline.return_value = b"invalid"
        with self.assertRaises(ZeluxError):
            await self.module.cmd("wifi_connect", self.args)
        self.connect.side_effect = FileNotFoundError()
        with self.assertRaisesRegex(ZeluxError, "配套"):
            await self.module.cmd("wifi_connect", self.args)
