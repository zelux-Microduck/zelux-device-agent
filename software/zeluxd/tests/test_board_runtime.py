"""Non-Radxa hardware must retain real control semantics, never simulation."""
import logging
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from zeluxd.config import Config
from zeluxd.hal import create_hal
from zeluxd.hal.linux import LinuxHal
from zeluxd.modules.pad import Module as Pad


class BoardRuntimeTests(unittest.TestCase):
    def test_generic_runtime_requires_serial_and_has_no_radxa_defaults(self):
        with patch.dict(os.environ, {"ZELUX_MODE": "linux"}, clear=True):
            with self.assertRaisesRegex(ValueError, "explicit board serial"):
                Config()
        with patch.dict(os.environ, {"ZELUX_MODE": "linux", "ZELUX_SERVO_PORT": "/dev/ttyS1"}, clear=True):
            config = Config()
        self.assertEqual(config.board_id, "generic-linux")
        self.assertEqual(config.servo_port, "/dev/ttyS1")
        self.assertEqual(config.i2c_bus, -1)
        self.assertFalse(config.pwm_setup_profile)
        self.assertTrue(config.robotd_imu_publish)

    def test_legacy_radxa_and_sim_keep_existing_defaults(self):
        for mode in ("radxa", "sim"):
            with patch.dict(os.environ, {"ZELUX_MODE": mode}, clear=True):
                config = Config()
            self.assertEqual(config.servo_port, "/dev/ttyS2")
            self.assertEqual(config.i2c_bus, 3)
        with patch.dict(os.environ, {"ZELUX_MODE": "typo"}, clear=True):
            with self.assertRaises(ValueError):
                Config()

    def test_factory_uses_shared_linux_hal_and_does_not_fall_back_to_sim(self):
        ctx = SimpleNamespace(config=SimpleNamespace(mode="linux"))
        with patch("zeluxd.hal.linux.LinuxHal", return_value="hardware") as factory:
            self.assertEqual(create_hal(ctx), "hardware")
            factory.assert_called_once_with(ctx, selection=None)
        with patch("zeluxd.hal.linux.LinuxHal", side_effect=RuntimeError("bad board")):
            with self.assertRaisesRegex(RuntimeError, "bad board"):
                create_hal(ctx)

    def test_unconfigured_i2c_never_constructs_or_probes_adapters(self):
        made = []
        class Part:
            def info(self):
                return {"available": True}
        config = SimpleNamespace(i2c_bus=-1, tof_addr=0x52, fan_channels=[],
                                 board_id="generic-linux", board_name="Manual board")
        ctx = SimpleNamespace(config=config, log=logging.getLogger("test.board"))
        def factory(driver, *_args, **_kwargs):
            made.append(driver)
            return Part()
        hal = LinuxHal(ctx, factory=factory)
        self.assertIsNone(hal.imu)
        self.assertIsNone(hal.tof)
        self.assertIsNone(hal.fan)
        self.assertFalse(hal.snapshot_fan()["available"])
        self.assertFalse(any("fan" in item for item in made))
        self.assertFalse(any("imu" in item or "tof" in item for item in made))
        self.assertFalse(hal.snapshot_imu()["available"])
        self.assertFalse(hal.snapshot_tof()["available"])
        self.assertEqual(hal.info()["backend"], "linux")
        self.assertEqual(hal.info()["board"]["id"], "generic-linux")

    def test_orangepi_reuses_socket_fan_driver_without_enabling_i2c(self):
        made = []
        class Part:
            def info(self):
                return {"available": True}
        config = SimpleNamespace(i2c_bus=-1, tof_addr=0x52, fan_channels=[],
                                 board_id="custom", board_name="PWM-capable board", pwm_setup_profile="verified-pwm")
        ctx = SimpleNamespace(config=config, log=logging.getLogger("test.board"))
        def factory(driver, *_args, **_kwargs):
            made.append(driver)
            return Part()
        hal = LinuxHal(ctx, factory=factory)
        self.assertIsNotNone(hal.fan)
        self.assertTrue(any("fan" in item for item in made))
        self.assertIsNone(hal.imu)
        self.assertIsNone(hal.tof)


class LinuxControlTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        ctx = SimpleNamespace(config=SimpleNamespace(mode="linux", state_dir=None),
                              hal=SimpleNamespace())
        self.pad = Pad(ctx)
        self.pad.log_event = Mock()

    async def test_linux_cannot_simulate_policy_enable_from_stick_input(self):
        self.pad._drive_owner = "tab-a"
        self.pad._drive_generation = 1
        result = self.pad._op_sticks({"seq": 1, "ly": -1,
            "_client_session": "tab-a", "lease_generation": 1})
        self.assertFalse(result["accepted"])
        self.assertFalse(self.pad._armed)
        self.assertEqual(self.pad._target, (0, 0, 0))

    async def test_linux_cannot_stop_another_owner(self):
        self.pad._drive_owner = "tab-a"
        self.pad._drive_generation = 1
        with self.assertRaises(Exception):
            await self.pad._op_drive({"on": False, "_client_session": "tab-b",
                                      "lease_generation": 1})
        self.assertEqual(self.pad._drive_owner, "tab-a")


if __name__ == "__main__":
    unittest.main()
