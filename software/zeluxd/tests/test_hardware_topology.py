import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from zeluxd.errors import ZeluxError
from zeluxd.modules.hardware import Module, load_catalog, atomic_json


class Driver:
    def __init__(self):
        self.instances = []
        self.created = []
        self.deleted = []
        self.ready = True
        self.calls = []
    async def refresh(self):
        return {"inventory": {"instances": copy.deepcopy(self.instances)}}
    async def pwm_setup(self, op, **args):
        self.calls.append((op, args))
        return {"ok": True, "pwm_setup": {"mapped_pins": [{"id": "orangepi-zero3w-pin21-pwm0-pe3",
                "chip": 10, "channel": 0, "ready": self.ready}]}}
    async def create_instance(self, instance):
        self.created.append(copy.deepcopy(instance))
        self.instances.append(copy.deepcopy(instance))
        return {"ok": True}
    async def delete_instance(self, identifier):
        self.deleted.append(identifier)
        self.instances = [i for i in self.instances if i["id"] != identifier]
        return {"ok": True}


class HardwareTopologyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        tree = self.root / "proc/device-tree"
        tree.mkdir(parents=True)
        (tree / "compatible").write_bytes(b"xunlong,orangepi-zero3w\0arm,sun60iw2p1\0")
        self.driver = Driver()
        self.ctx = SimpleNamespace(config=SimpleNamespace(state_dir=self.root / "state", hardware_root=self.root),
            hal=SimpleNamespace(fan=self.driver), hub=SimpleNamespace(modules={}))
        self.module = Module(self.ctx)
        self.ctx.hub.modules["hardware"] = self.module
        self.topology = {"schema": "zelux.hardware-topology/v1", "hats": [{"id": "hat-1", "profile_id": "elec-rpi-robot-hat-d1",
            "upstream": {"board_header": "main-40pin", "wiring": "standard"}}], "bindings": [{"device_id": "fan-1",
            "hat_id": "hat-1", "connector": "J7", "usage": "fan-pwm-with-optional-tach", "tach": False}]}
        self.request = {"topology": self.topology, "electrical_confirmed": True,
            "fan": {"name": "J7 风扇", "active_low": True, "period_ns": 40000, "pulses_per_rev": 2}}

    async def preview(self, request=None):
        return await self.module.cmd("preview", {"request": request or self.request})

    async def commit(self, request=None):
        preview = await self.preview(request)
        return await self.module.cmd("apply", {"token": preview["token"], "confirm": True})

    async def test_read_only_preview_then_create_disabled_and_explicit_enable_guard(self):
        status = await self.module.cmd("status", {})
        self.assertEqual(status["hardware"]["board"]["status"], "manual")
        preview = await self.preview()
        self.assertFalse(self.module.path.exists())
        self.assertEqual(self.driver.created, [])
        await self.module.cmd("apply", {"token": preview["token"], "confirm": True})
        self.assertFalse(self.driver.created[0]["enabled"])
        self.assertTrue(self.driver.created[0]["active_low"])
        self.assertEqual(self.driver.created[0]["pwm"]["chip"], 10)
        await self.module.validate_instance(self.driver.instances[0])
        with self.assertRaises(ZeluxError):
            await self.module.cmd("apply", {"token": preview["token"], "confirm": True})
        self.assertTrue(list((self.module.path.parent / "hardware-backups").glob("hardware-*.json")))

    async def test_hat_backup_never_uses_root_installer_backup_directory(self):
        self.module.path.parent.mkdir(parents=True)
        system_backup = self.module.path.parent / "backup"
        # A non-directory sentinel makes any accidental traversal fail on all platforms.
        system_backup.write_text("root-only system backups", encoding="utf-8")
        await self.commit()
        self.assertEqual(system_backup.read_text("utf-8"), "root-only system backups")
        snapshots = list((self.module.path.parent / "hardware-backups").glob("hardware-*.json"))
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(json.loads(snapshots[0].read_text("utf-8"))["hats"], [])

    async def test_backup_or_journal_denial_prevents_any_fan_write(self):
        for denied_name in ("hardware-backups", "hardware-operation.json"):
            with self.subTest(denied_name=denied_name):
                def write(path, data):
                    if denied_name in Path(path).parts:
                        raise PermissionError(13, "Permission denied", str(path))
                    return atomic_json(path, data)
                with patch("zeluxd.modules.hardware.atomic_json", side_effect=write):
                    with self.assertRaisesRegex(ZeluxError, "尚未修改风扇或拓扑") as error:
                        await self.commit()
                self.assertEqual(error.exception.code, "storage_unavailable")
                self.assertEqual(self.driver.created, [])
                self.assertFalse(self.module.path.exists())
                self.assertFalse(self.module.path.with_name("hardware-operation.json").exists())

    async def test_unknown_board_drafts_allowed_but_outputs_unchanged(self):
        (self.root / "proc/device-tree/compatible").write_bytes(b"unknown,board\0")
        await self.module.cmd("save_draft", {"request": self.request})
        with self.assertRaises(ZeluxError):
            await self.preview()
        self.assertEqual(self.driver.created, [])

    async def test_client_cannot_supply_board_or_create_c1(self):
        with self.assertRaises(ZeluxError):
            await self.module.cmd("preview", {"request": self.request, "board_id": "radxa-zero3w"})
        self.request["topology"]["board_id"] = "radxa-zero3w"
        with self.assertRaises(ZeluxError):
            await self.preview()
        self.request["topology"].pop("board_id")
        self.request["topology"]["hats"][0]["profile_id"] = "elec-rpi-robot-hat-c1"
        with self.assertRaises(ZeluxError):
            await self.preview()

    async def test_inventory_and_board_changes_invalidate_confirmation(self):
        preview = await self.preview()
        self.driver.instances.append({"id": "other", "enabled": False})
        with self.assertRaisesRegex(ZeluxError, "变化"):
            await self.module.cmd("apply", {"token": preview["token"], "confirm": True})
        self.driver.instances.clear()
        preview = await self.preview()
        (self.root / "proc/device-tree/compatible").write_bytes(b"radxa,zero-3w\0")
        with self.assertRaises(ZeluxError):
            await self.module.cmd("apply", {"token": preview["token"], "confirm": True})
        self.assertEqual(self.driver.created, [])

    async def test_overlay_not_ready_does_not_create_or_export_and_wrapper_uses_j7(self):
        self.driver.ready = False
        with self.assertRaisesRegex(ZeluxError, "尚未就绪"):
            await self.preview()
        await self.module.cmd("pwm_preview", {"topology": self.topology, "device_id": "fan-1"})
        self.assertEqual(self.driver.calls[-1][1]["pin_id"], "orangepi-zero3w-pin21-pwm0-pe3")
        self.assertEqual(self.driver.created, [])

    async def test_expired_token_and_external_topology_edit_are_rejected(self):
        preview = await self.preview()
        expiry, request, signature = self.module.tokens[preview["token"]]
        self.module.tokens[preview["token"]] = (0, request, signature)
        with self.assertRaises(ZeluxError):
            await self.module.cmd("apply", {"token": preview["token"], "confirm": True})
        preview = await self.preview()
        self.module.path.parent.mkdir(parents=True, exist_ok=True)
        self.module.path.write_text(json.dumps({"schema": "zelux.hardware-topology/v1", "hats": [], "bindings": [], "external": True}))
        with self.assertRaisesRegex(ZeluxError, "变化"):
            await self.module.cmd("apply", {"token": preview["token"], "confirm": True})
        self.assertEqual(self.driver.created, [])

    async def test_binding_existing_fan_preserves_every_parameter_and_active_output(self):
        await self.commit()
        original = copy.deepcopy(self.driver.instances[0])
        self.driver.instances[0]["enabled"] = True
        self.request.pop("fan")
        await self.commit()
        self.assertEqual(len(self.driver.created), 1)
        self.assertTrue(self.driver.instances[0]["enabled"])
        self.assertTrue(self.driver.instances[0]["active_low"])
        empty = {"topology": {"schema": "zelux.hardware-topology/v1", "hats": [], "bindings": []}}
        with self.assertRaisesRegex(ZeluxError, "禁用"):
            await self.commit(empty)
        self.driver.instances[0]["enabled"] = False
        await self.commit(empty)
        self.assertEqual(self.driver.instances[0], original)

    async def test_polarity_confirmation_and_resource_conflict(self):
        self.request["fan"].pop("active_low")
        with self.assertRaises(ZeluxError):
            await self.preview()
        self.request["fan"]["active_low"] = True
        self.request["electrical_confirmed"] = False
        with self.assertRaises(ZeluxError):
            await self.preview()
        self.request["electrical_confirmed"] = True
        self.driver.instances.append({"id": "other", "enabled": False, "pwm": {"chip": 10, "channel": 0}})
        with self.assertRaisesRegex(ZeluxError, "占用"):
            await self.preview()

    async def test_fg_uses_dynamic_chip_base_and_is_optional(self):
        self.topology["bindings"][0]["tach"] = True
        with self.assertRaisesRegex(ZeluxError, "FG"):
            await self.preview()
        gpio = self.root / "sys/class/gpio/gpiochip512"
        gpio.mkdir(parents=True)
        (gpio / "label").write_text("2000000.pinctrl")
        (gpio / "base").write_text("512")
        (gpio / "ngpio").write_text("352")
        await self.commit()
        self.assertEqual(self.driver.instances[0]["tach_gpio"], 640)

    async def test_failure_compensates_only_created_disabled_fan_and_retains_journal(self):
        from zeluxd.modules import hardware
        original = hardware.atomic_json
        def fail_topology(path, value):
            if Path(path) == self.module.path:
                raise OSError("disk full")
            return original(path, value)
        with patch.object(hardware, "atomic_json", side_effect=fail_topology):
            with self.assertRaises(OSError):
                await self.commit()
        self.assertEqual(self.driver.deleted, ["fan-1"])
        self.assertFalse(self.module.path.exists())
        self.assertTrue((await self.module.status())["pending_operation"])
        await self.module.cmd("reconcile", {})
        self.assertFalse((await self.module.status())["pending_operation"])

    async def test_ambiguous_create_is_not_replayed_or_reported_successful(self):
        async def ambiguous(instance):
            self.driver.instances.append(copy.deepcopy(instance))
            raise ZeluxError("timeout", "outcome_unknown")
        self.driver.create_instance = ambiguous
        with self.assertRaises(ZeluxError):
            await self.commit()
        with self.assertRaises(ZeluxError):
            await self.module.cmd("reconcile", {})
        with self.assertRaises(ZeluxError):
            await self.preview()

    async def test_bound_instance_cannot_change_hardware_or_bypass_via_delete(self):
        await self.commit()
        changed = {**self.driver.instances[0], "active_low": False}
        with self.assertRaises(ZeluxError):
            await self.module.validate_instance(changed)
        from zeluxd.modules.fan import Module as FanModule
        # The guard executes before touching driver/temperature state.
        fan = object.__new__(FanModule); fan.ctx = self.ctx
        with self.assertRaisesRegex(ZeluxError, "绑定"):
            await fan._instance_delete({"instance_id": "fan-1", "confirm": True})
