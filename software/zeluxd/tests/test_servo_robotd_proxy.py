"""Production servo HAL must proxy operations through robotd, never open the UART."""
import asyncio
import importlib.util
import logging
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from zeluxd.hal.radxa_servo import RadxaServo
from zeluxd.modules.servos import Module as ServoModule
from zeluxd.errors import ZeluxError


class ServoRobotdProxyTests(unittest.IsolatedAsyncioTestCase):
    def make_servo(self):
        with patch.dict(os.environ, {"ZELUX_SERVO_SIM": "0"}):
            servo = RadxaServo(SimpleNamespace(config=SimpleNamespace(), log=logging.getLogger("test")))
        servo._session_id = "session-token"
        servo._taken = True
        return servo

    async def test_register_write_is_typed_robotd_command(self):
        servo = self.make_servo()
        calls = []
        servo._robotd_call_sync = lambda params: calls.append(params) or {"data": [111]}
        await servo.servo_write(20, 31, -2, eeprom=True, confirmed=True)
        self.assertEqual(calls[0]["action"], "command")
        self.assertEqual(calls[0]["session_id"], "session-token")
        self.assertEqual(calls[0]["command"], {
            "op": "write_register", "servo_id": 20, "address": 31,
"data": [2, 128], "eeprom": True, "confirmed": True,
        })

    async def test_unconfirmed_ram_write_is_forwarded_as_unconfirmed(self):
        servo = self.make_servo()
        calls = []
        servo._robotd_call_sync = lambda params: calls.append(params) or {"data": [111]}
        await servo.servo_write(20, 21, 12)
        self.assertFalse(calls[0]["command"]["confirmed"])

    async def test_calibration_direction_and_offset_confirm_robotd_writes(self):
        servo = self.make_servo()
        calls = []
        def rpc(params):
            calls.append(params)
            if params["command"]["op"] == "read_register":
                return {"data": [0]}
            return {"data": [111]}
        servo._robotd_call_sync = rpc
        await servo.set_direction(20, -1)
        await servo.save_offsets([(20, -2)])
        writes = [call["command"] for call in calls if call["command"]["op"] == "write_register"]
        self.assertEqual([(w["address"], w["eeprom"], w["confirmed"]) for w in writes],
                         [(18, True, True), (31, True, True)])

    async def test_generic_dangerous_register_requires_operator_confirmation(self):
        servo = self.make_servo()
        calls = []
        servo._robotd_call_sync = lambda params: calls.append(params) or {"data": [111]}
        with tempfile.TemporaryDirectory() as state_dir:
            module = ServoModule(SimpleNamespace(
                hal=servo, config=SimpleNamespace(state_dir=state_dir), state={},
                hub=SimpleNamespace(posture=None, log_line=lambda *args, **kwargs: None),
            ))
            module._session = {"since": 0, "online": 15}
            with self.assertRaises(ZeluxError):
                await module.cmd("write", {"id": 20, "reg": 18, "value": 1, "eeprom": True})
            self.assertEqual(calls, [])
            with patch("zeluxd.modules.servos._write_json"):
                result = await module.cmd("write", {
                    "id": 20, "reg": 18, "value": 1, "eeprom": True, "confirm": True,
                })
            self.assertTrue(result["ok"])
            self.assertTrue(calls[0]["command"]["confirmed"])

    async def test_torque_and_synchronized_goals_are_proxied(self):
        servo = self.make_servo()
        calls = []
        servo._robotd_call_sync = lambda params: calls.append(params) or {"data": [111]}
        await servo.servo_torque(False, [10, 20])
        await servo.servo_sync_goal({10: 2048})
        self.assertEqual(calls[0]["command"], {
            "op": "set_torque", "on": False, "servo_ids": [10, 20],
        })
        goal = calls[1]["command"]["goals"][0]
        self.assertEqual((goal["servo_id"], goal["position"]), (10, 2048))
        self.assertGreaterEqual(goal["speed"], 0)

    async def test_take_releases_lease_when_initial_snapshot_fails(self):
        servo = self.make_servo()
        servo._taken = False
        servo._session_id = None
        calls = []
        def rpc(params):
            calls.append(params)
            if params["action"] == "begin":
                return {"session_id": "lease-1", "bus_protocol": "feetech-sts"}
            if params["action"] == "command":
                raise RuntimeError("snapshot failed")
            return {"active": False}
        servo._robotd_call_sync = rpc
        with self.assertRaises(RuntimeError):
            await servo.take()
        self.assertEqual([c["action"] for c in calls], ["begin", "command", "end"])
        self.assertFalse(servo._taken)
        self.assertIsNone(servo._session_id)
        self.assertEqual(servo._cache["bus"], "shared")

    async def test_take_ends_unsupported_protocol_before_refusing(self):
        servo = self.make_servo()
        servo._taken = False
        servo._session_id = None
        calls = []
        def rpc(params):
            calls.append(params)
            return {"session_id": "lease-1", "bus_protocol": "dynamixel2"}
        servo._robotd_call_sync = rpc
        with self.assertRaisesRegex(Exception, "does not support dynamixel2"):
            await servo.take()
        self.assertEqual([c["action"] for c in calls], ["begin", "end"])
        self.assertFalse(servo._taken)
        self.assertIsNone(servo._session_id)

    async def test_explicit_support_confirmation_reaches_robotd(self):
        servo = self.make_servo()
        servo._taken = False
        servo._session_id = None
        calls = []
        def rpc(params):
            calls.append(params)
            if params["action"] == "begin":
                return {"session_id": "lease-1", "bus_protocol": "feetech-sts"}
            return {"data": list(b'{"items": []}')}
        servo._robotd_call_sync = rpc
        with patch.object(servo, "_start_poll"):
            await servo.take(supported=True)
        self.assertEqual(calls[0], {"action": "begin", "supported": True})

    async def test_production_transport_refuses_direct_uart(self):
        servo = self.make_servo()
        with self.assertRaises(Exception):
            servo._make_link()


@unittest.skipIf(importlib.util.find_spec("zelux_drivers") is None,
                 "independent drivers package not installed")
class PackagedServoRobotdProxyTests(ServoRobotdProxyTests):
    """Repeat the proxy contract through HAL's real selected package factory."""

    def make_servo(self):
        from zeluxd.hal.radxa import RadxaHal
        from pathlib import Path
        cfg = SimpleNamespace(i2c_bus=3, tof_addr=0x52, state_dir=Path(tempfile.gettempdir()))
        with patch.dict(os.environ, {"ZELUX_SERVO_SIM": "0"}):
            hal = RadxaHal(SimpleNamespace(config=cfg, log=logging.getLogger("test")))
        servo = hal.servo
        self.assertEqual(type(servo).__module__, "zelux_drivers.radxa.servo")
        self.assertFalse(hal.driver_report["servo"]["fallback"])
        servo._session_id = "session-token"
        servo._taken = True
        return servo


class ServoSupportModuleTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_literal_true_is_forwarded_as_confirmation(self):
        from pathlib import Path
        from unittest.mock import AsyncMock
        for value in (True, False, None, "true", 1):
            with tempfile.TemporaryDirectory() as directory:
                hal = SimpleNamespace(servo_take=AsyncMock(return_value={"online": 15}),
                                      snapshot_servos=lambda: {"online": 15})
                ctx = SimpleNamespace(hal=hal, config=SimpleNamespace(state_dir=Path(directory)),
                                      state={}, hub=SimpleNamespace(modules={}),
                                      log_event=lambda *a, **k: None)
                module = ServoModule(ctx)
                with patch.object(module, "log_event"):
                    await module._bus({"op": "take", "supported": value})
                hal.servo_take.assert_awaited_once_with(supported=value is True)


if __name__ == "__main__":
    unittest.main()
