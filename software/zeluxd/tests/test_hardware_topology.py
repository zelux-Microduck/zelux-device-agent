import copy
import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from zeluxd.errors import ZeluxError
from zeluxd.modules.hardware import Module, load_catalog, atomic_json, playback_device, audio_route, hardware_lock
from zeluxd.modules.fan import Module as FanModule


class Driver:
    driver_id = "zelux.fan.radxa-pwm"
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
        self.speaker = SimpleNamespace(
            playback_device="plughw:CARD=test,DEV=1", status=AsyncMock(return_value={"available": True}),
            set_volume=AsyncMock(), set_muted=AsyncMock(), test_signal=AsyncMock(return_value=({}, b"test-wave")))
        self.ctx = SimpleNamespace(config=SimpleNamespace(state_dir=self.root / "state", hardware_root=self.root),
            hal=SimpleNamespace(fan=self.driver, get_speaker=AsyncMock(return_value=self.speaker)),
            hub=SimpleNamespace(modules={}, audio=SimpleNamespace(play_wav=AsyncMock())))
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

    def install_speaker_profile(self):
        # Existing v3 profiles have no runtime driver ID field.
        self.module.hats = self.root / "hats"
        profile_path = self.module.hats / "elec-rpi-robot-hat-d1.json"
        profile = {"schema": "zelux.hat-profile/v1", "id": "elec-rpi-robot-hat-d1",
                   "version": 3, "model": "D1", "connectors": {}, "speaker": {
                       "codec": "tlv320aic3104", "amplifier": "pam8406d", "output": "line",
                       "i2c": {"address": 24, "sda": 3, "scl": 5},
                       "i2s": {"bclk": 12, "wclk": 35, "host_out": 40, "host_in": 38},
                   }}
        atomic_json(profile_path, profile)

    async def test_speaker_requires_applied_d1_and_same_board(self):
        self.install_speaker_profile()
        request = {"topology": {**self.topology, "bindings": []}}
        await self.module.cmd("save_draft", {"request": request})
        self.assertIsNone(await playback_device(self.ctx))
        self.assertFalse((await self.module.cmd("speaker_status", {}))["speaker"]["available"])
        self.ctx.hal.get_speaker.assert_not_called()

        await self.commit(request)
        self.assertTrue((await self.module.cmd("speaker_status", {}))["speaker"]["available"])
        self.ctx.hal.get_speaker.assert_awaited_once_with("zelux.speaker.aic3104")
        self.speaker.status.return_value.update(muted=True, can_test=False)
        self.assertEqual(await playback_device(self.ctx), self.speaker.playback_device)
        await self.module.cmd("speaker_volume", {"volume": 30})
        self.speaker.set_volume.assert_awaited_once_with(30)
        await self.module.cmd("speaker_mute", {"muted": True})
        self.speaker.set_muted.assert_awaited_once_with(True)
        await self.module.cmd("speaker_test", {})
        self.speaker.test_signal.assert_awaited_once_with()
        self.ctx.hub.audio.play_wav.assert_awaited_once_with(b"test-wave", kind="test")

        self.ctx.config.mode = "sim"
        self.assertIsNone(await playback_device(self.ctx))
        self.ctx.config.mode = "linux"
        stored = self.module._stored()
        stored["board_fingerprint"] = "different-board"
        atomic_json(self.module.path, stored)
        with self.assertRaisesRegex(ZeluxError, "主控身份或档案已变化"):
            await self.module.cmd("speaker_test", {})
        with self.assertRaisesRegex(ZeluxError, "主控身份或档案已变化"):
            await playback_device(self.ctx)
        self.speaker.test_signal.assert_awaited_once_with()

    async def test_microphone_select_persists_only_after_routing_succeeds(self):
        self.install_speaker_profile()
        await self.commit({"topology": {**self.topology, "bindings": []}})
        inputs = SimpleNamespace(default="mk1", apply=AsyncMock(), describe=lambda s: {"channel": s},
                                 options=lambda: [{"id": "mk1", "name": "MK1"}, {"id": "j2", "name": "J2"}])
        self.speaker.inputs = inputs
        @asynccontextmanager
        async def reconfigure(*, force):
            self.assertTrue(force)
            self.assertFalse(hardware_lock(self.ctx).locked())
            yield
        self.ctx.hub.audio.reconfigure_capture = reconfigure
        self.assertEqual((await self.module.cmd("microphone_status", {}))["microphone"]["source"], "mk1")
        inputs.apply.assert_not_called()
        await self.module.cmd("microphone_select", {"source": "j2"})
        await audio_route(self.ctx, "capture")
        inputs.apply.assert_awaited_with("j2")
        with patch("zeluxd.modules.hardware.atomic_json", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(ZeluxError, "disk full"):
                await self.module.cmd("microphone_select", {"source": "mk1"})
        self.assertEqual([c.args for c in inputs.apply.await_args_list[-2:]], [("mk1",), ("j2",)])
        self.assertEqual((await self.module.cmd("microphone_status", {}))["microphone"]["source"], "j2")

    async def test_applied_hat_notifies_deployment_and_reads_boot_status(self):
        self.install_speaker_profile()
        self.ctx.hal.fan = None
        runtime = self.root / "run/zelux-hat-audio"
        runtime.mkdir(parents=True)
        trigger = runtime / "request"
        trigger.touch()
        unit = self.root / "etc/systemd/system/zelux-hat-audio.path"
        unit.parent.mkdir(parents=True)
        unit.touch()
        topology = {"topology": {**self.topology, "bindings": []}}
        await self.preview(topology)
        await self.module.cmd("save_draft", {"request": topology})
        self.assertEqual(trigger.read_bytes(), b"")
        await self.commit(topology)
        self.assertEqual(trigger.read_bytes(), b"1")
        fingerprint = self.module._stored()["board_fingerprint"]
        status = await self.module.cmd("speaker_status", {})
        self.assertEqual(status["speaker"]["deployment"], "queued")
        for phase in ("preparing", "reboot_required", "error"):
            atomic_json(runtime / "status.json", {"state": phase, "board_fingerprint": fingerprint,
                                                  "detail": "matching headers missing"})
            state = (await self.module.cmd("speaker_status", {}))["speaker"]
            self.assertEqual(state["deployment"], phase)
            self.assertFalse(state["available"])
            with self.assertRaises(ZeluxError):
                await self.module.cmd("speaker_test", {})
            with self.assertRaises(ZeluxError):
                await playback_device(self.ctx)
        self.assertIn("matching headers missing", state["reason"])
        original = self.module.path.read_bytes()
        trigger.write_bytes(b"")
        retry = await self.module.cmd("speaker_retry", {})
        self.assertEqual(retry["speaker"]["deployment"], "queued")
        self.assertEqual(trigger.read_bytes(), b"1")
        self.assertEqual(self.module.path.read_bytes(), original)
        atomic_json(runtime / "status.json", {"state": "ready", "board_fingerprint": "another-board"})
        self.assertEqual((await self.module.cmd("speaker_status", {}))["speaker"]["deployment"], "queued")
        with self.assertRaises(ZeluxError):
            await self.module.cmd("speaker_retry", {})
        self.ctx.hal.get_speaker.assert_not_called()
        atomic_json(runtime / "status.json", {"state": "ready", "board_fingerprint": fingerprint})
        self.assertTrue((await self.module.cmd("speaker_status", {}))["speaker"]["available"])
        self.assertEqual(await playback_device(self.ctx), self.speaker.playback_device)

        trigger.write_bytes(b"")
        await self.commit({"topology": {**self.topology, "hats": [], "bindings": []}})
        self.assertEqual(trigger.read_bytes(), b"1")
        self.assertIsNone(await playback_device(self.ctx))
        with self.assertRaises(ZeluxError):
            await self.module.cmd("speaker_retry", {})

    async def test_applied_legacy_d1_without_speaker_rejects_audio(self):
        self.module.hats = self.root / "hats"
        atomic_json(self.module.hats / "elec-rpi-robot-hat-d1.json", {
            "schema": "zelux.hat-profile/v1", "id": "elec-rpi-robot-hat-d1",
            "version": 2, "model": "D1", "connectors": {},
        })
        await self.commit({"topology": {**self.topology, "bindings": []}})
        result = await self.module.cmd("speaker_status", {})
        self.assertFalse(result["speaker"]["available"])
        with self.assertRaisesRegex(ZeluxError, "带板载扬声器档案"):
            await self.module.cmd("speaker_test", {})
        self.assertIsNone(await playback_device(self.ctx))
        self.ctx.hal.get_speaker.assert_not_called()

    async def test_unavailable_selected_output_never_uses_system_default(self):
        self.install_speaker_profile()
        await self.commit({"topology": {**self.topology, "bindings": []}})
        self.speaker.status.return_value = {"available": False, "reason": "声卡不存在"}
        with self.assertRaisesRegex(ZeluxError, "声卡不存在"):
            await playback_device(self.ctx)

        self.ctx.hal.get_speaker.side_effect = ZeluxError("请更新设备驱动包", "unavailable")
        self.assertFalse((await self.module.cmd("speaker_status", {}))["speaker"]["available"])
        with self.assertRaisesRegex(ZeluxError, "请更新设备驱动包"):
            await playback_device(self.ctx)

        legacy_catalog = load_catalog(self.ctx.config)
        if hasattr(legacy_catalog, "resolve_applied_speaker"):
            del legacy_catalog.resolve_applied_speaker
        with patch("zeluxd.modules.hardware.load_catalog", return_value=legacy_catalog):
            self.ctx.hal.get_speaker.side_effect = None
            self.speaker.status.return_value = {"available": True}
            self.assertEqual(await playback_device(self.ctx), self.speaker.playback_device)
        del legacy_catalog.speaker_driver_id
        with patch("zeluxd.modules.hardware.load_catalog", return_value=legacy_catalog):
            with self.assertRaisesRegex(ZeluxError, "更新设备镜像组件"):
                await playback_device(self.ctx)

    async def test_speaker_route_ignores_fan_errors_and_rejects_stale_deployment(self):
        self.install_speaker_profile()
        await self.commit({"topology": {**self.topology, "bindings": []}})
        stored = self.module._stored()
        stored["bindings"] = [dict(self.topology["bindings"][0], connector="retired-port")]
        atomic_json(self.module.path, stored)
        self.assertTrue((await self.module.status())["binding_error"])
        catalog = load_catalog(self.ctx.config)
        route = {"board_fingerprint": stored["board_fingerprint"], "route_fingerprint": "current-route",
                 "driver_id": "zelux.speaker.fixture", "deployment_id": "fixture-audio",
                 "accepts_legacy_status": False}
        # Agent also runs against older companion images. Inject the new catalog
        # contract here so this status check exercises the same cases on each image.
        catalog.resolve_applied_speaker = lambda board, profiles, applied: route
        self.enterContext(patch("zeluxd.modules.hardware.load_catalog", return_value=catalog))
        unit = self.root / "etc/systemd/system/zelux-hat-audio.path"
        unit.parent.mkdir(parents=True)
        unit.touch()
        path = self.root / "run/zelux-hat-audio/status.json"
        record = {key: route[key] for key in ("board_fingerprint", "route_fingerprint", "deployment_id", "driver_id")}
        atomic_json(path, {**record, "state": "ready", "route_fingerprint": "previous-route"})
        self.assertEqual((await self.module.cmd("speaker_status", {}))["speaker"]["deployment"], "queued")
        with self.assertRaises(ZeluxError):
            await playback_device(self.ctx)
        self.ctx.hal.get_speaker.assert_not_called()
        atomic_json(path, {"state": "ready", "board_fingerprint": stored["board_fingerprint"]})
        self.assertEqual((await self.module.cmd("speaker_status", {}))["speaker"]["deployment"], "queued")
        atomic_json(path, {**record, "state": "ready"})
        self.assertEqual(await playback_device(self.ctx), self.speaker.playback_device)
        self.ctx.hal.get_speaker.assert_awaited_once_with("zelux.speaker.fixture")
        route["deployment_id"] = None
        atomic_json(path, {**record, "state": "error"})
        self.assertEqual(await playback_device(self.ctx), self.speaker.playback_device)

    async def test_read_only_preview_then_create_disabled_and_explicit_enable_guard(self):
        status = await self.module.cmd("status", {})
        self.assertEqual(status["hardware"]["board"]["status"], "manual")
        preview = await self.preview()
        self.assertFalse(self.module.path.exists())
        self.assertEqual(self.driver.created, [])
        await self.module.cmd("apply", {"token": preview["token"], "confirm": True})
        self.assertFalse(self.driver.created[0]["enabled"])
        self.assertTrue(self.driver.created[0]["active_low"])
        self.assertEqual(self.driver.created[0]["driver_id"], self.driver.driver_id)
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

    async def test_shared_pwm_switch_rechecks_enabled_inventory_on_both_api_paths(self):
        pin7 = "orangepi-zero3w-pin7-pwm0-pb4"
        pin21 = "orangepi-zero3w-pin21-pwm0-pe3"
        self.topology["bindings"][0]["connector"] = "J6"
        self.driver.ready = False
        old = {"id": "old-fan", "pwm_pin": pin21, "enabled": False, "pwm": {"chip": 10, "channel": 0}}
        self.driver.instances.append(old)
        fan = FanModule(self.ctx)
        for module, prefix, args in ((fan, "pwm_setup_", {"pin_id": pin7}),
                                     (self.module, "pwm_", {"device_id": "fan-1", "topology": self.topology})):
            old["enabled"] = False
            await module.cmd(prefix + "preview", args)
            old["enabled"] = True
            for action in ("preview", "apply"):
                opts = {**args, "token": "old-token", "confirm": True} if action == "apply" else args
                before = len(self.driver.calls)
                with self.assertRaises(ZeluxError) as caught:
                    await module.cmd(prefix + action, opts)
                self.assertEqual(caught.exception.code, "resource_busy")
                self.assertNotIn(action, [op for op, _ in self.driver.calls[before:]])
        # Legacy chip/channel-only instances have no stable physical pin ID.
        del old["pwm_pin"]
        with self.assertRaisesRegex(ZeluxError, "共享 PWM"):
            await fan.cmd("pwm_setup_preview", {"pin_id": pin21})
        old["pwm"]["channel"] = 1
        await fan.cmd("pwm_setup_preview", {"pin_id": pin21})
        old.update(pwm_pin=pin7)
        with self.assertRaisesRegex(ZeluxError, "共享 PWM"):
            await fan.cmd("pwm_setup_rollback", {"pin_id": pin7, "confirm": True})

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

    async def test_bound_hat_can_be_renamed_without_fan_service_or_audio_preparation(self):
        await self.commit()
        self.driver.pwm_setup = AsyncMock(side_effect=RuntimeError("setup offline"))
        self.driver.refresh = AsyncMock(side_effect=RuntimeError("fan offline"))
        renamed = copy.deepcopy(self.topology)
        renamed["hats"][0]["name"] = "Carrier"
        with patch("zeluxd.modules.hardware.hat_speaker.notify_deployment") as notify:
            result = await self.commit({"topology": renamed})
        notify.assert_not_called()
        self.driver.pwm_setup.assert_not_awaited()
        self.driver.refresh.assert_not_awaited()
        self.assertEqual(result["hardware"]["topology"], renamed)
        self.assertNotIn("ready", result["hardware"]["resolved"][0])

    async def test_browsing_hat_catalog_never_probes_a_bound_fan(self):
        await self.commit()
        self.driver.pwm_setup = AsyncMock(side_effect=RuntimeError("setup offline"))
        state = (await self.module.cmd("catalog", {}))["hardware"]
        self.driver.pwm_setup.assert_not_awaited()
        self.assertEqual(state["resolved"][0]["device_id"], "fan-1")
        self.assertNotIn("ready", state["resolved"][0])

    async def test_last_disabled_binding_can_be_removed_with_setup_service_offline(self):
        await self.commit()
        self.driver.pwm_setup = AsyncMock(side_effect=RuntimeError("setup offline"))
        unbound = {"topology": {**self.topology, "bindings": []}}
        good_refresh = self.driver.refresh
        self.driver.refresh = AsyncMock(return_value={})
        with self.assertRaisesRegex(ZeluxError, "清单"):
            await self.preview(unbound)
        self.driver.refresh = good_refresh
        result = await self.commit(unbound)
        self.driver.pwm_setup.assert_not_awaited()
        self.assertEqual(result["hardware"]["topology"]["bindings"], [])
        self.assertFalse(self.driver.instances[0]["enabled"])

    async def test_active_driver_identity_and_legacy_pwm_pin_metadata(self):
        self.driver.driver_id = "test.custom-pwm"
        await self.commit()
        instance = self.driver.instances[0]
        self.assertEqual(instance["driver_id"], self.driver.driver_id)
        updated = copy.deepcopy(instance)
        instance["pwm"]["pin_id"] = instance["pwm_pin"]
        await self.module.validate_instance(updated)

    async def test_fg_uses_dynamic_chip_base_and_is_optional(self):
        self.topology["bindings"][0]["tach"] = True
        with self.assertRaisesRegex(ZeluxError, "FG"):
            await self.preview()
        gpio = self.root / "sys/class/gpio/gpiochip512"
        gpio.mkdir(parents=True)
        (gpio / "label").write_text("2000000.pinctrl")
        (gpio / "base").write_text("512")
        (gpio / "ngpio").write_text("352")
        # Physical pin numbers come from the setup service, not substrings in opaque IDs.
        pins = (await self.driver.pwm_setup("status"))["pwm_setup"]["mapped_pins"]
        pins.extend([{"id": "alternate-route", "pin": 24, "chip": 3, "channel": 0},
                     {"id": "old-pin24-label", "pin": 17, "chip": 7, "channel": 0}])
        self.driver.pwm_setup = AsyncMock(return_value={"pwm_setup": {"mapped_pins": pins}})
        other = {"id": "other", "enabled": False, "pwm_pin": "alternate-route", "pwm": {"chip": 3, "channel": 0}}
        self.driver.instances.append(other)
        with self.assertRaisesRegex(ZeluxError, "占用"):
            await self.preview()
        other.update(pwm_pin="legacy-alias")
        with self.assertRaisesRegex(ZeluxError, "占用"):
            await self.preview()
        other.update(pwm_pin="old-pin24-label", pwm={"chip": 7, "channel": 0})
        await self.commit()
        self.assertEqual(self.driver.created[0]["tach_gpio"], 640)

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
