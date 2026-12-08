"""Merged UI features must use the selected driver's connection-bound session."""
import json
import logging
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock

from zeluxd.hal.radxa_servo import RadxaServo
from zeluxd.modules.servos import Module, pose_ticks
from zeluxd.hal.base import JOINT_IDS
from zeluxd.errors import ZeluxError


class MergedServoTests(unittest.IsolatedAsyncioTestCase):
    driver = RadxaServo
    driver_error = ZeluxError

    def make(self):
        with patch.dict(os.environ, {"ZELUX_SERVO_SIM": "0"}):
            driver = self.driver(SimpleNamespace(config=SimpleNamespace(), log=logging.getLogger("merge")))
        driver._taken = True
        driver._session_id = "owner-token"
        return driver

    async def test_slider_is_single_typed_goal_without_implicit_torque(self):
        driver = self.make()
        calls = []
        driver._robotd_call_sync = lambda params: calls.append(params) or {}
        await driver.servo_goal(20, 2100)
        self.assertEqual(len(calls), 1)
        command = calls[0]["command"]
        self.assertEqual(command["op"], "sync_goals")
        self.assertEqual(command["goals"], [{"servo_id": 20, "position": 2100, "speed": 200}])
        self.assertEqual(calls[0]["session_id"], "owner-token")

    async def test_offset_is_confirmed_compare_and_set(self):
        driver = self.make()
        calls = []
        result = {"offset_before": -2, "offset_after": -12}
        driver._robotd_call_sync = lambda params: calls.append(params) or {"data": list(json.dumps(result).encode())}
        self.assertEqual(await driver._offset_compare_set(20, -2, -12, 2058), result)
        self.assertEqual(calls[0]["command"], {"op": "set_offset", "servo_id": 20,
            "expected_offset": -2, "offset": -12, "expected_position": 2058, "confirmed": True})

    async def test_inactive_or_out_of_range_center_never_writes(self):
        driver = self.make()
        driver._servo_command_sync = lambda *a, **kw: self.fail("unexpected write")
        with self.assertRaises(self.driver_error):
            await driver._offset_compare_set(20, 0, 2048)
        driver._taken = False
        with self.assertRaises(self.driver_error):
            await driver._offset_compare_set(20, 0, 1)

    async def test_backup_refuses_energized_servo(self):
        driver = self.make()
        driver._read_center_sample = lambda sid: {"pos": 2048, "offset": 0, "torque": True}
        with self.assertRaises(self.driver_error):
            await driver.center_backup([20])

    async def test_partial_batch_failure_rolls_back_completed_servos(self):
        driver = self.make()
        calls = []
        async def cas(sid, old, new, position=None):
            calls.append((sid, old, new, position))
            if sid == 21:
                raise ZeluxError("readback mismatch", "hardware")
            return {"offset_before": old, "offset_after": new}
        driver._offset_compare_set = cas
        with self.assertRaises(self.driver_error):
            await driver.center_servos([20, 21], backup={20: {"pos": 2050, "offset": 0}, 21: {"pos": 2049, "offset": 0}})
        self.assertEqual(calls, [(20, 0, 2, 2050), (21, 0, 1, 2049), (20, 2, 0, None)])

    async def test_center_uses_subtracted_offset_and_validates_full_batch(self):
        driver = self.make()
        driver._offset_compare_set = AsyncMock(return_value={"offset_after": 125})
        await driver.center_servos([20], backup={20: {"pos": 2173, "offset": 0}})
        driver._offset_compare_set.assert_awaited_once_with(20, 0, 125, 2173)
        driver._offset_compare_set.reset_mock()
        with self.assertRaises(ValueError):
            await driver.center_servos([20, 21], backup={20: {"pos": 2173, "offset": 0}, 21: {"pos": 0, "offset": 0}})
        driver._offset_compare_set.assert_not_awaited()

    async def test_restore_stays_limp_and_does_not_enable_torque(self):
        driver = self.make()
        driver.servo_read = AsyncMock(return_value={"torque": False, "offset": -20})
        driver._offset_compare_set = AsyncMock(return_value={})
        driver.servo_torque = AsyncMock()
        result = await driver.restore_center_backup({"20": {"offset": 5}})
        self.assertEqual(result["restored"], [20])
        driver._offset_compare_set.assert_awaited_once_with(20, -20, 5)
        driver.servo_torque.assert_not_awaited()

    async def test_restore_rejects_malformed_backup_without_hardware_access(self):
        driver = self.make()
        driver.servo_read = AsyncMock()
        driver._offset_compare_set = AsyncMock()
        invalid = [None, [], {}, {"20": None}, {"20": {"offset": True}},
                   {"20": {"offset": 1.5}}, {"20": {"offset": "1"}},
                   {"020": {"offset": 0}}, {True: {"offset": 0}},
                   {20.1: {"offset": 0}}, {"99": {"offset": 0}},
                   {"20": {"offset": 0}, 20: {"offset": 1}},
                   {"20": {"offset": 0}, "21": {"offset": 2048}}]
        for backup in invalid:
            with self.subTest(backup=backup), self.assertRaises(self.driver_error):
                await driver.restore_center_backup(backup)
        driver.servo_read.assert_not_awaited()
        driver._offset_compare_set.assert_not_awaited()

    async def test_restore_failure_reports_completed_ids_and_preserves_input(self):
        driver = self.make()
        driver.servo_read = AsyncMock(return_value={"torque": False, "offset": 5})
        driver._offset_compare_set = AsyncMock(side_effect=[{}, self.driver_error("readback mismatch")])
        backup = {"20": {"offset": 0}, "21": {"offset": 0}}
        original = json.dumps(backup)
        with self.assertRaises(self.driver_error) as error:
            await driver.restore_center_backup(backup)
        self.assertIn("21", str(error.exception))
        self.assertIn("[20]", str(error.exception))
        self.assertEqual(json.dumps(backup), original)

    async def test_negative_field_backup_restores_without_extra_write(self):
        driver = self.make()
        def command(op, **params):
            if params["address"] == 56:
                return {"data": [49, 8, 0, 0, 0, 0, 78, 32]}
            return {"data": {31: [99, 128], 40: [0], 18: [0]}[params["address"]]}
        driver._servo_command_sync = command
        driver._offset_compare_set = AsyncMock()
        result = await driver.restore_center_backup({"10": {"offset": -99}})
        self.assertEqual(result["restored"], [10])
        driver._offset_compare_set.assert_not_awaited()

    async def test_restore_checks_entire_batch_before_writing(self):
        driver = self.make()
        driver.servo_read = AsyncMock(side_effect=[{"torque": False, "offset": 10}, self.driver_error("invalid offset", "hardware")])
        driver._offset_compare_set = AsyncMock()
        with self.assertRaises(self.driver_error):
            await driver.restore_center_backup({"20": {"offset": 0}, "21": {"offset": 0}})
        driver._offset_compare_set.assert_not_awaited()

    async def test_invalid_offset_read_reports_id_and_raw_without_writing(self):
        driver = self.make()
        def reply(**params):
            if params["address"] == 56:
                return {"data": [0, 8, 0, 0, 0, 0, 78, 32]}
            return {"data": {40: [0], 31: [125, 8], 18: [0]}[params["address"]]}
        driver._servo_command_sync = lambda op, **params: reply(**params)
        driver._offset_compare_set = AsyncMock()
        with self.assertRaises(self.driver_error) as error:
            await driver.restore_center_backup({"20": {"offset": 0}})
        self.assertIn("20", str(error.exception))
        self.assertIn("0x087d", str(error.exception))
        driver._offset_compare_set.assert_not_awaited()

    async def test_restore_already_rolled_back_offset_avoids_eeprom_write(self):
        driver = self.make()
        driver.servo_read = AsyncMock(return_value={"torque": False, "offset": 5})
        driver._offset_compare_set = AsyncMock()
        result = await driver.restore_center_backup({"20": {"offset": 5}})
        self.assertEqual(result["restored"], [20])
        driver._offset_compare_set.assert_not_awaited()

    async def test_restore_archives_original_record(self):
        driver = self.make()
        driver.restore_center_backup = AsyncMock(return_value={"restored": [10]})
        with tempfile.TemporaryDirectory() as state_dir:
            module = Module(SimpleNamespace(hal=driver, config=SimpleNamespace(state_dir=state_dir), state={}, hub=SimpleNamespace(log_line=lambda *a, **kw: None)))
            module._session = {"since": 0}
            record = {"status": "failed", "backup": {"10": {"offset": -99}}}
            module.center_backup_path.write_text(json.dumps(record))
            result = await module.cmd("center_undo", {"confirm": True})
            from pathlib import Path
            self.assertEqual(json.loads(Path(result["backup_archive"]).read_text()), record)
            self.assertFalse(module.center_backup_path.exists())

    async def test_center_failure_preserves_persistent_backup(self):
        driver = self.make()
        driver.center_backup = AsyncMock(return_value={20: {"pos": 2050, "offset": 0, "torque": False}})
        driver.center_servos = AsyncMock(side_effect=ZeluxError("write failure", "hardware"))
        with tempfile.TemporaryDirectory() as state_dir:
            module = Module(SimpleNamespace(hal=driver, config=SimpleNamespace(state_dir=state_dir), state={}, hub=SimpleNamespace()))
            module._session = {"since": 0}
            with self.assertRaises(ZeluxError):
                await module.cmd("center", {"ids": [20], "confirm": True})
            record = json.loads(module.center_backup_path.read_text())
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["backup"]["20"]["offset"], 0)
            with self.assertRaises(ZeluxError):
                await module.cmd("center", {"ids": [20], "confirm": True})
            self.assertEqual(driver.center_backup.await_count, 1)
            with self.assertRaises(ZeluxError):
                await module.cmd("center_undo", {})

    def center_module(self, driver, state_dir):
        ctx = SimpleNamespace(hal=driver, config=SimpleNamespace(state_dir=state_dir), state={},
                              hub=SimpleNamespace(log_line=lambda *args, **kwargs: None))
        module = Module(ctx)
        module._session = {"since": 0}
        return module

    async def test_center_uses_verified_full_angle_feedback_and_raw_cas(self):
        driver = self.make()
        positions = {11: 4136, 12: 4164, 13: 4210, 23: 32862, 31: 4198}
        single_turn = {11: 40, 12: 68, 13: 114, 23: 4002, 31: 102}
        setup = bytearray(32)
        setup[2:4] = (4095).to_bytes(2, "little")
        setup[18-9], setup[33-9] = 52, 4
        writes = []
        def command(op, **params):
            if op == "set_offset":
                writes.append((params["servo_id"], params["expected_position"], params["offset"]))
                self.assertTrue(params["confirmed"])
                return {"data": json.dumps({"offset_after": params["offset"]}).encode()}
            self.assertEqual(op, "read_register")
            data = {56: positions[params["servo_id"]].to_bytes(2, "little"), 9: setup,
                    0: [3, 46, 0, 10, 31]}[params["address"]]
            self.assertEqual(params["length"], len(data))
            return {"data": data}
        driver._servo_command_sync = command
        with tempfile.TemporaryDirectory() as state_dir:
            module = self.center_module(driver, state_dir)
            request = {"ids": list(positions)}
            preview = await module.cmd("center_plan", request)
            for row in preview["rows"]:
                self.assertEqual(row["pos"], single_turn[row["id"]])
                self.assertEqual(row["raw_pos"], positions[row["id"]])
                self.assertEqual(row["diff_deg"], round((2048-row["pos"])*360/4096, 1))
            self.assertEqual(writes, [])
            setup[18-9] = 0   # Configuration changes after preview. Forged client metadata cannot override it.
            for op in ("center_plan", "center"):
                with self.subTest(op=op), self.assertRaises((ZeluxError, self.driver_error)) as error:
                    await module.cmd(op, {**request, "confirm": True, "phase": 52, "raw_pos": 2048})
                for sid, pos in positions.items():
                    self.assertIn(f"{sid} 号寄存器 56 原始值 {pos}（0x{pos:04X}）", str(error.exception))
                self.assertIn("解码位置 -94", str(error.exception))
                self.assertFalse(module.center_backup_path.exists())
                self.assertEqual(writes, [])
            setup[18-9] = 52
            await module.cmd("center", {**request, "confirm": True})
            self.assertEqual(writes, [(sid, raw, single_turn[sid]-2048) for sid, raw in positions.items()])
            backup = json.loads(module.center_backup_path.read_text())["backup"]["23"]
            self.assertEqual((backup["pos"], backup["phase"], backup["identity"]), (32862, 52, [3,46,0,10,31]))

    async def test_legacy_preflight_failure_archived_only_after_live_offset_checks(self):
        driver = self.make()
        samples = {20: {"pos": 2050, "offset": 0, "torque": False},
                   21: {"pos": 4150, "offset": -7, "torque": False}}
        driver._read_center_sample = lambda sid: dict(samples[sid])
        driver.servo_read = AsyncMock(side_effect=lambda sid: dict(samples[sid]))
        driver._offset_compare_set = AsyncMock(return_value={"offset_after": 2})
        record = {"status": "failed", "ids": [20, 21], "ts": 1234.5, "target": 2048, "results": {},
                  "error": "invalid STS center preview", "backup": {
                      "20": {"pos": 4147, "offset": 0, "torque": False},
                      "21": {"pos": 4162, "offset": -8, "torque": False}}}
        with tempfile.TemporaryDirectory() as state_dir:
            module = self.center_module(driver, state_dir)
            module.center_backup_path.write_text(json.dumps(record))
            args = {"ids": [20], "confirm": True}
            await module.cmd("center_plan", {"ids": [20]})
            with self.assertRaisesRegex(ZeluxError, "21 号当前偏移"):
                await module.cmd("center", args)
            self.assertEqual(json.loads(module.center_backup_path.read_text()), record)
            self.assertFalse(list(module.center_backup_path.parent.glob("*.preflight-*.json")))
            driver._offset_compare_set.assert_not_awaited()
            samples[21]["offset"] = -8
            await module.cmd("center", args)
            archive, = module.center_backup_path.parent.glob("*.preflight-*.json")
            self.assertEqual(json.loads(archive.read_text()), record)
            completed = json.loads(module.center_backup_path.read_text())
            self.assertEqual(completed["status"], "complete")
            self.assertEqual(completed["ids"], [20])
            driver._offset_compare_set.assert_awaited_once_with(20, 0, 2, 2050)

    async def test_rejects_uncertain_legacy_failures_without_touching_journal(self):
        driver = self.make()
        driver.servo_read = AsyncMock()
        driver._offset_compare_set = AsyncMock()
        base = {"status": "failed", "ids": [20], "ts": 1.0, "target": 2048, "results": {},
                "error": "invalid STS center preview", "backup": {"20": {"pos": 4147, "offset": 0, "torque": False}}}
        invalid = [{"error": "write failed"}, {"results": {"20": {"offset_after": 0}}},
                   {"ids": [20, 21]}, {"ids": [20, 20]}, {"status": "prepared"},
                   {"backup": {"20": {"pos": 2048, "offset": 0, "torque": False}}},
                   {"backup": {"20": {"pos": 4147, "offset": True, "torque": False}}}]
        with tempfile.TemporaryDirectory() as state_dir:
            module = self.center_module(driver, state_dir)
            for change in invalid:
                record = {**base, **change}
                module.center_backup_path.write_text(json.dumps(record))
                with self.subTest(change=change), self.assertRaisesRegex(ZeluxError, "未完成"):
                    await module.cmd("center", {"ids": [20], "confirm": True})
                self.assertEqual(json.loads(module.center_backup_path.read_text()), record)
            driver.servo_read.assert_not_awaited()
            driver._offset_compare_set.assert_not_awaited()

    async def test_successive_centers_keep_first_backup(self):
        driver = self.make()
        driver.center_backup = AsyncMock(side_effect=[{20: {"pos": 2050, "offset": 0, "torque": False}},
            {20: {"pos": 2049, "offset": -2, "torque": False}}])
        driver.center_servos = AsyncMock(side_effect=[{"results": {20: {"offset_after": -2}}}, {"results": {20: {"offset_after": -3}}}])
        with tempfile.TemporaryDirectory() as state_dir:
            module = Module(SimpleNamespace(hal=driver, config=SimpleNamespace(state_dir=state_dir), state={},
                hub=SimpleNamespace(log_line=lambda *a, **kw: None)))
            module._session = {"since": 0}
            await module.cmd("center", {"ids": [20], "confirm": True})
            await module.cmd("center", {"ids": [20], "confirm": True})
            record = json.loads(module.center_backup_path.read_text())
            self.assertEqual(record["backup"]["20"]["offset"], 0)
            self.assertEqual(record["results"]["20"]["offset_after"], -3)

    async def test_unconfirmed_eeprom_is_not_silently_confirmed(self):
        driver = self.make()
        calls = []
        driver._robotd_call_sync = lambda params: calls.append(params) or {}
        await driver.servo_write(20, 31, -2, eeprom=True)
        self.assertFalse(calls[0]["command"]["confirmed"])
        self.assertEqual(calls[0]["command"]["data"], [2, 128])

    async def test_pose_respects_per_joint_directions(self):
        forward = pose_ticks("stand", {sid: 1 for sid in JOINT_IDS})
        reverse = pose_ticks("stand", {sid: -1 for sid in JOINT_IDS})
        self.assertTrue(all(a + b == 4096 for a, b in zip(forward, reverse)))


try:
    from zelux_drivers.radxa.servo import RadxaServo as PackagedServo
except ImportError:
    PackagedServo = None


@unittest.skipIf(PackagedServo is None, "independent package not installed")
class PackagedMergedServoTests(MergedServoTests):
    driver = PackagedServo
    if PackagedServo is not None:
        from zelux_drivers.errors import DriverHardwareError as driver_error
