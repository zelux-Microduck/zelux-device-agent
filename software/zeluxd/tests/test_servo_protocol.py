"""Protocol selection crosses robotd IPC, never opens or probes serial hardware."""
import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from zeluxd.modules.servos import Module
from zeluxd.errors import ZeluxError


class ServoProtocolTests(IsolatedAsyncioTestCase):
    async def test_rpc_errors_distinguish_missing_method_from_other_failures(self):
        for error, expected in (({"code": -32601, "message": "unknown method"}, "缺少 robot.servoProtocol"),
                                ({"code": -32602, "message": "invalid action"}, "invalid action"),
                                ({"code": -32000, "message": "busy"}, "busy")):
            reader = SimpleNamespace(readline=AsyncMock(return_value=json.dumps({"id": 1, "error": error}).encode()))
            writer = SimpleNamespace(write=lambda _: None, drain=AsyncMock(), close=lambda: None, wait_closed=AsyncMock())
            with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True, return_value=(reader, writer)) as connect:
                with self.assertRaisesRegex(ZeluxError, expected):
                    await self.module()._protocol({"action": "status"})
                self.assertEqual(connect.await_count, 1, "live errors must never fall back to an offline write")

    async def test_missing_socket_uses_offline_helper_without_replaying_a_live_request(self):
        for action in ('status', 'save'):
            offline = {"accepted": True, "schema": "zelux.servo-protocol/v1", "daemon_running": False,
                       "runtime": None, "saved": "feetech-sts", "pending_restart": False, "pending_start": True}
            writes = []
            reader = SimpleNamespace(readline=AsyncMock(return_value=json.dumps({"ok": True, "result": offline}).encode()))
            writer = SimpleNamespace(write=writes.append, drain=AsyncMock(), close=lambda: None, wait_closed=AsyncMock())
            args = {"action": action}
            if action == 'save':
                args.update(protocol='feetech-sts', expected='dynamixel2', confirmed=True)
            with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True,
                       side_effect=[FileNotFoundError(), (reader, writer)]) as connect:
                self.assertEqual(await self.module()._protocol(args), offline)
                self.assertEqual(connect.call_args_list[1].args, ('/run/zelux/robot-config.sock',))
            self.assertEqual(json.loads(writes[0]), args)

    async def test_live_failure_after_connect_never_falls_back_to_offline(self):
        reader = SimpleNamespace(readline=AsyncMock(side_effect=ConnectionRefusedError()))
        writer = SimpleNamespace(write=lambda _: None, drain=AsyncMock(), close=lambda: None, wait_closed=AsyncMock())
        with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True, return_value=(reader, writer)) as connect:
            with self.assertRaises(ZeluxError):
                await self.module()._protocol({"action": "save", "protocol": "feetech-sts",
                                               "expected": "dynamixel2", "confirmed": True})
            self.assertEqual(connect.await_count, 1)

    async def test_no_offline_fallback_on_permission_error_or_restart_or_custom_path(self):
        for error in (PermissionError(), TimeoutError()):
            with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True, side_effect=error) as connect:
                with self.assertRaises(ZeluxError):
                    await self.module()._protocol({"action": "status"})
                self.assertEqual(connect.await_count, 1)
        with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True, side_effect=FileNotFoundError()) as connect:
            with self.assertRaises(ZeluxError):
                await self.module()._protocol({"action": "restart", "expected": "feetech-sts",
                    "instance_id": "old", "confirmed": True, "supported": True})
            self.assertEqual(connect.await_count, 1)
        module = self.module()
        module.config.robotd_socket = '/run/custom.sock'
        with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True, side_effect=FileNotFoundError()) as connect:
            with self.assertRaises(ZeluxError):
                await module._protocol({"action": "status"})
            self.assertEqual(connect.await_count, 1)

    def module(self):
        module = object.__new__(Module)
        module.config = SimpleNamespace(robotd_socket="/run/robotd.sock")
        return module

    async def test_invalid_parameters_never_connect(self):
        for args in ({"action": "restart"}, {"action": "save"},
                     {"action": "save", "protocol": "scs", "expected": "feetech-sts", "confirmed": True},
                     {"action": "status", "path": "/etc/robot/robotd.toml"}):
            with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True) as connect:
                with self.assertRaises(ZeluxError):
                    await self.module()._protocol(args)
                connect.assert_not_called()

    async def test_save_is_forwarded_and_result_must_be_confirmed(self):
        for result in ({"accepted": True, "schema": "zelux.servo-protocol/v1", "pending_restart": True},
                       {"accepted": False, "reason": "incompatible IMU"}, {"accepted": True}):
            writes = []
            reader = SimpleNamespace(readline=AsyncMock(return_value=json.dumps({"id": 1, "result": result}).encode()))
            writer = SimpleNamespace(write=writes.append, drain=AsyncMock(), close=lambda: None, wait_closed=AsyncMock())
            with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True, return_value=(reader, writer)):
                call = self.module()._protocol({"action": "save", "protocol": "dynamixel2", "expected": "feetech-sts", "confirmed": True})
                if result.get("schema"):
                    self.assertTrue((await call)["pending_restart"])
                else:
                    with self.assertRaises(ZeluxError):
                        await call
            request = json.loads(writes[0])
            self.assertEqual(request["method"], "robot.servoProtocol")
            self.assertEqual(request["params"]["protocol"], "dynamixel2")
            writer.wait_closed.assert_awaited_once()

    async def test_restart_requires_support_confirmation_and_forwards_revision(self):
        args = {"action": "restart", "expected": "dynamixel2", "instance_id": "old",
                "confirmed": True, "supported": True}
        for missing in ("expected", "instance_id", "confirmed", "supported"):
            invalid = {key: value for key, value in args.items() if key != missing}
            with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True) as connect:
                with self.assertRaises(ZeluxError):
                    await self.module()._protocol(invalid)
                connect.assert_not_called()
        writes = []
        reader = SimpleNamespace(readline=AsyncMock(return_value=json.dumps({"id": 1, "result": {
            "accepted": True, "schema": "zelux.servo-protocol/v1", "restart_requested": True}}).encode()))
        writer = SimpleNamespace(write=writes.append, drain=AsyncMock(), close=lambda: None, wait_closed=AsyncMock())
        with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True, return_value=(reader, writer)):
            self.assertTrue((await self.module()._protocol(args))["restart_requested"])
        self.assertEqual(json.loads(writes[0])["params"], args)
