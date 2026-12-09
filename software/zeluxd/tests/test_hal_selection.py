"""保存的驱动选择必须真正决定 HAL 实例，并能逐设备回退。"""
from __future__ import annotations

import asyncio
import json
import logging
import unittest
from unittest.mock import AsyncMock, patch
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from zeluxd.errors import ZeluxError
from zeluxd.hal import load_driver_selection
from zeluxd.hal.radxa import DEFAULT_DRIVER_IDS, RadxaHal


class _Part:
    def __init__(self, driver_id: str, fail_start: bool = False) -> None:
        self.driver_id = driver_id
        self.fail_start = fail_start

    async def start(self) -> None:
        if self.fail_start:
            raise RuntimeError("selected driver failed")

    async def stop(self) -> None:
        pass

    def info(self) -> dict:
        return {"driver": self.driver_id, "available": True}


def _ctx():
    config = SimpleNamespace(i2c_bus=3, tof_addr=0x52)
    return SimpleNamespace(config=config, log=logging.getLogger("test.hal"))


class HalSelectionTests(unittest.TestCase):
    def test_selection_file_is_sanitized(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "selection.json"
            path.write_text(json.dumps({"tof": "zelux.tof.vl53l5cx", "bad": "ignored"}), "utf-8")
            self.assertEqual(load_driver_selection(path), {"tof": "zelux.tof.st-vl53l5cx"})

    def test_selected_factory_controls_each_hal_part(self):
        made = []

        def factory(driver_id, *_args, **_kwargs):
            made.append(driver_id)
            return _Part(driver_id)

        hal = RadxaHal(_ctx(), selection={"tof": "zelux.tof.custom"}, factory=factory)
        self.assertEqual(hal.tof.driver_id, "zelux.tof.custom")
        self.assertEqual(hal.servo.driver_id, DEFAULT_DRIVER_IDS["servo"])
        self.assertIn("zelux.tof.custom", made)
        self.assertEqual(hal.driver_report["tof"]["loaded"], "zelux.tof.custom")
        self.assertFalse(hal.driver_report["tof"]["fallback"])

    def test_metadata_failure_does_not_discard_constructed_driver(self):
        def factory(driver_id, *_args, **_kwargs):
            return _Part(driver_id)

        with patch("zeluxd.hal.radxa.driver_descriptor", side_effect=RuntimeError("catalog offline")):
            hal = RadxaHal(_ctx(), selection={"imu": "test.imu.custom"}, factory=factory)
        self.assertEqual(hal.imu.driver_id, "test.imu.custom")
        report = hal.driver_report["imu"]
        self.assertFalse(report["fallback"])
        self.assertIsNone(report["version"])
        self.assertIsNone(report["error"])
        self.assertEqual(report["metadata_error"], "catalog offline")

    def test_hat_speaker_driver_is_lazy_and_missing_driver_is_reported(self):
        speaker = SimpleNamespace(start=AsyncMock(), stop=AsyncMock())
        made = []

        def factory(driver_id, *_args, **_kwargs):
            made.append(driver_id)
            if driver_id == "speaker.missing":
                raise KeyError(driver_id)
            return speaker if driver_id == "speaker.test" else _Part(driver_id)

        async def run():
            hal = RadxaHal(_ctx(), factory=factory)
            self.assertNotIn("speaker.test", made)
            with self.assertRaisesRegex(ZeluxError, "无法加载扬声器驱动"):
                await hal.get_speaker("speaker.missing")
            self.assertIs(await hal.get_speaker("speaker.test"), speaker)
            self.assertIs(await hal.get_speaker("speaker.test"), speaker)
            self.assertEqual(made.count("speaker.test"), 1)
            speaker.start.assert_awaited_once()
            await hal.stop()
            speaker.stop.assert_awaited_once()

        asyncio.run(run())

    def test_registered_metadata_still_reports_version(self):
        descriptor = SimpleNamespace(version="3.2.1")
        with patch("zeluxd.hal.radxa.driver_descriptor", return_value=descriptor):
            hal = RadxaHal(_ctx(), factory=lambda driver_id, *_args, **_kwargs: _Part(driver_id))
        self.assertEqual(hal.driver_report["imu"]["version"], "3.2.1")
        self.assertIsNone(hal.driver_report["imu"]["metadata_error"])

    def test_selected_camera_is_not_replaced_after_load_or_start_failure(self):
        requested = "zelux.camera.fixture"
        for phase in ("construct", "start"):
            with self.subTest(phase=phase):
                made = []
                camera = _Part(requested, fail_start=True)
                camera.stop = AsyncMock()
                def factory(identifier, *_args, **_kwargs):
                    made.append(identifier)
                    if identifier == requested:
                        if phase == "construct":
                            raise RuntimeError("fixture dependency missing")
                        return camera
                    return _Part(identifier)

                async def run():
                    hal = RadxaHal(_ctx(), selection={"camera": requested}, factory=factory)
                    await hal.start()
                    try:
                        self.assertIsNone(hal.camera)
                        self.assertNotIn(DEFAULT_DRIVER_IDS["camera"], made)
                        report = hal.driver_report["camera"]
                        self.assertEqual(report["requested"], requested)
                        self.assertIsNone(report["loaded"])
                        self.assertFalse(report["fallback"])
                        reason = "fixture dependency missing" if phase == "construct" else "selected driver failed"
                        self.assertIn(reason, hal.snapshot_camera()["reason"])
                        with self.assertRaisesRegex(ZeluxError, reason):
                            await hal.camera_snapshot("unused.png")
                    finally:
                        await hal.stop()
                asyncio.run(run())
                if phase == "start":
                    camera.stop.assert_awaited_once()

    def test_start_failure_falls_back_only_failed_device(self):
        def factory(driver_id, *_args, **_kwargs):
            return _Part(driver_id, fail_start=driver_id == "zelux.tof.broken")

        async def run():
            hal = RadxaHal(_ctx(), selection={"tof": "zelux.tof.broken"}, factory=factory)
            await hal.start()
            try:
                self.assertEqual(hal.tof.driver_id, DEFAULT_DRIVER_IDS["tof"])
                self.assertTrue(hal.driver_report["tof"]["fallback"])
                self.assertIn("启动失败", hal.driver_report["tof"]["error"])
                self.assertFalse(hal.driver_report["servo"]["fallback"])
            finally:
                await hal.stop()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
