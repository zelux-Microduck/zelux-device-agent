import asyncio
import json
import logging
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from zeluxd.hal.power import fuel_gauge, maintenance_battery, robotd_battery
from zeluxd.hal.linux import LinuxHal
from zeluxd.hub import Client, Hub
from zeluxd.robotd_motion import RobotdMotion


def health():
    return {"healthy": False, "imu_runtime": {"simulated": False},
            "battery": {"percent": 48.6, "volts": 7.38},
            "execution": {"battery_raw_v": 7.45, "battery_age_ms": 300},
            "control_loop": {"ticks": 2100, "last_tick_age_ms": 20}}


def maintenance():
    return {"source": "robotd", "bus": "taken", "ts": time.time(), "online": 2,
            "items": [{"id": 1, "volt": 7.3}, {"id": 2, "volt": 7.5}]}


class PowerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.hal = object.__new__(LinuxHal)
        self.hal._power = None
        self.hal.log = logging.getLogger("test.power")
        self.hal._robot_motion = Mock(read_health=AsyncMock(return_value=health()))
        self.hal.snapshot_servos = Mock(return_value={"bus": "shared", "items": []})
        self.gauge = self.enterContext(patch("zeluxd.hal.radxa.fuel_gauge", return_value=None))

    def test_sysfs_reads_present_system_battery_and_voltage_from_same_device(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            devices = [
                {"type": "USB", "capacity": "80", "voltage_now": "5000000"},
                {"type": "Battery", "scope": "Device", "capacity": "53"},
                {"type": "Battery", "present": "0", "capacity": "0"},
                {"type": "Battery", "capacity": "120"},
                {"type": "Battery", "scope": "System", "present": "1", "capacity": "0"},
            ]
            for index, attrs in enumerate(devices):
                node = root / str(index)
                node.mkdir()
                for key, value in attrs.items():
                    (node / key).write_text(value)
            self.assertEqual(fuel_gauge(root), {"pct": 0, "v": None, "source": "fuel_gauge"})
            (node / "voltage_now").write_text("6590000")
            self.assertEqual(fuel_gauge(root)["v"], 6.59)
            (node / "capacity").write_text("invalid")
            self.assertEqual(fuel_gauge(root), {"pct": None, "v": 6.59, "source": "fuel_gauge"})
            (node / "voltage_now").unlink()
            self.assertIsNone(fuel_gauge(root))

    async def test_valid_gauge_wins_without_asking_robotd(self):
        self.gauge.return_value = {"pct": 0, "v": None, "source": "fuel_gauge"}
        self.hal._power = await self.hal._read_power()
        self.assertEqual(self.hal.snapshot_power(), self.gauge.return_value)
        self.hal._robot_motion.read_health.assert_not_awaited()

    async def test_voltage_only_gauge_yields_to_full_robotd_sample_and_survives_its_loss(self):
        self.gauge.return_value = {"pct": None, "v": 7.92, "source": "fuel_gauge"}
        self.hal._robot_motion.read_health.side_effect = [health(), TimeoutError("offline"), {}]
        self.hal._power = await self.hal._read_power()
        self.assertEqual(self.hal.snapshot_power()["v"], 7.38)
        self.assertEqual(self.hal.snapshot_power()["source"], "servo_volt")
        for _ in range(2):
            self.hal._power = await self.hal._read_power()
            self.assertEqual(self.hal.snapshot_power(), self.gauge.return_value)

    async def test_live_bus_uses_robotd_percentage_without_maintenance(self):
        hub = Hub(None)
        hub.hal = self.hal
        self.hal._temp = None
        overview = Client(None, "test")
        overview.focus = "overview"
        for pct in (48.6, 0):
            report = health()
            report["battery"]["percent"] = pct
            self.hal._robot_motion.read_health.return_value = report
            self.hal._power = await self.hal._read_power()
            with patch("zeluxd.hub._primary_ip", return_value="127.0.0.1"):
                reading = hub._for_client(hub.snapshot(), overview)["battery"]
            self.assertEqual((reading["v"], reading["pct"], reading["source"]), (7.38, pct, "servo_volt"))
        self.hal.snapshot_servos.assert_not_called()
        with patch("zeluxd.hal.radxa.time.monotonic", return_value=self.hal._power[1] + .1):
            self.assertIsNone(self.hal.snapshot_power()["pct"])

    def test_invalid_and_stale_health_samples_are_unknown(self):
        for section, key, value in [
            ("battery", "volts", 0), ("battery", "volts", float("nan")), ("battery", "volts", 20),
            ("battery", "percent", -1), ("battery", "percent", True), ("battery", "percent", 101),
            ("execution", "battery_raw_v", float("inf")), ("execution", "battery_age_ms", 1990),
            ("execution", "battery_age_ms", None), ("execution", "battery_age_ms", -100),
            ("control_loop", "last_tick_age_ms", 1800), ("control_loop", "ticks", 0),
        ]:
            with self.subTest(section=section, key=key, value=value):
                report = health()
                report[section][key] = value
                self.assertIsNone(robotd_battery(report, time.monotonic()))

    async def test_maintenance_fallback_requires_live_physical_samples(self):
        report = health()
        del report["execution"]
        self.hal._robot_motion.read_health.return_value = report
        self.hal.snapshot_servos.return_value = maintenance()
        self.hal._power = await self.hal._read_power()
        self.assertEqual(self.hal.snapshot_power()["pct"], 50)
        for runtime in ({"simulated": True}, {}, None):
            report["imu_runtime"] = runtime
            self.assertIsNone(await self.hal._read_power())
        for fields in ({"bus": "shared"}, {"source": "sim"}, {"ts": time.time() - 3},
                       {"ts": time.time() + 10}, {"online": 0}, {"items": [{"volt": 0}]},
                       {"items": [{"online": False, "volt": 7.4}]}):
            with self.subTest(fields=fields):
                self.assertIsNone(maintenance_battery({**maintenance(), **fields}))

    async def test_lost_health_clears_snapshot_and_recovers_on_next_poll(self):
        self.hal._robot_motion.read_health.side_effect = [health(), TimeoutError("offline"), health()]
        observed = []

        async def after_poll(_delay):
            observed.append(self.hal.snapshot_power())
            if len(observed) == 3:
                raise asyncio.CancelledError()

        with patch("zeluxd.hal.radxa.asyncio.sleep", after_poll):
            with self.assertRaises(asyncio.CancelledError):
                await self.hal._poll_power()
        self.assertEqual([s["pct"] for s in observed], [48.6, None, 48.6])
        self.assertEqual(observed[1], {"v": None, "pct": None, "source": "none"})

    async def test_health_uses_an_independent_temporary_socket(self):
        client = RobotdMotion("/test/robotd.sock")
        client.enabled = True
        client._drive_reader, client._drive_writer = Mock(), Mock()
        reader = asyncio.StreamReader()
        reader.feed_data((json.dumps({"id": 1, "result": health()}) + "\n").encode())
        writer = Mock(drain=AsyncMock(), wait_closed=AsyncMock())
        with patch("asyncio.open_unix_connection", AsyncMock(return_value=(reader, writer)), create=True):
            async with client._drive_rpc_lock:
                self.assertEqual(await client.read_health(), health())
                with self.assertRaises(TimeoutError):
                    await client.read_health()
        methods = [json.loads(call.args[0])["method"] for call in writer.write.call_args_list]
        self.assertEqual(methods, ["robot.health", "robot.health"])
        self.assertEqual(writer.close.call_count, 2)
        client._drive_writer.write.assert_not_called()
        client._drive_writer.close.assert_not_called()
        self.assertTrue(client.enabled)
