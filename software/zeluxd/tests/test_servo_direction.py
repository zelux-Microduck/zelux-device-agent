"""Software directions cross the robotd IPC boundary, never the serial bus."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from zeluxd.modules.servos import Module
from zeluxd.errors import ZeluxError


class ServoDirectionTests(unittest.IsolatedAsyncioTestCase):
    def make(self):
        module = object.__new__(Module)
        module.config = SimpleNamespace(robotd_socket="/run/robotd.sock")
        return module

    async def test_invalid_requests_never_connect(self):
        for args in ({"action": "other"}, {"action": "save"},
                     {"action": "save", "confirmed": True, "expected": [True] * 15},
                     {"action": "save", "confirmed": True, "expected": [1] * 15, "id": 254, "direction": -1},
                     {"action": "save", "confirmed": True, "expected": [1] * 15, "id": 30, "direction": True}):
            with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True) as connect:
                with self.assertRaises(ZeluxError):
                    await self.make()._direction(args)
                connect.assert_not_called()

    async def test_save_is_forwarded_unchanged_and_connection_closed(self):
        result = {"accepted": True, "pending_restart": True}
        reader = SimpleNamespace(readline=AsyncMock(return_value=json.dumps({"id": 1, "result": result}).encode()))
        writes = []
        writer = SimpleNamespace(write=writes.append, drain=AsyncMock(), close=lambda: writes.append(b"closed"), wait_closed=AsyncMock())
        with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True, return_value=(reader, writer)):
            response = await self.make()._direction({"action": "save", "id": 30, "direction": -1,
                                                    "expected": [1] * 15, "confirmed": True})
        self.assertEqual(response, result)
        request = json.loads(writes[0])
        self.assertEqual(request["method"], "robot.servoDirections")
        self.assertEqual(request["params"], {"action": "save", "servo_id": 30, "direction": -1,
                                             "expected": [1] * 15, "confirmed": True})
        self.assertEqual(writes[-1], b"closed")

    async def test_refusal_or_unknown_method_is_not_success(self):
        for response in ({"result": {"accepted": False, "reason": "stale"}},
                         {"error": {"message": "unknown method"}}):
            reader = SimpleNamespace(readline=AsyncMock(return_value=json.dumps({"id": 1, **response}).encode()))
            writer = SimpleNamespace(write=lambda _: None, drain=AsyncMock(), close=lambda: None, wait_closed=AsyncMock())
            with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True, return_value=(reader, writer)):
                with self.assertRaises(ZeluxError):
                    await self.make()._direction({"action": "status"})

    async def test_restart_needs_confirmation_and_forwards_expected_revision(self):
        reader = SimpleNamespace(readline=AsyncMock(return_value=b'{"id":1,"result":{"accepted":true,"restart_requested":true}}'))
        writes = []
        writer = SimpleNamespace(write=writes.append, drain=AsyncMock(), close=lambda: None, wait_closed=AsyncMock())
        with patch("asyncio.open_unix_connection", new_callable=AsyncMock, create=True, return_value=(reader, writer)):
            result = await self.make()._direction({"action": "restart", "confirmed": True, "expected": [-1] * 15})
        self.assertTrue(result["restart_requested"])
        self.assertEqual(json.loads(writes[0])["params"], {"action": "restart", "expected": [-1] * 15, "confirmed": True})
