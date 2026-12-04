import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from zeluxd.modules.vision import Module
from zeluxd.errors import ZeluxError


class PreviewTests(unittest.TestCase):
    def test_preview_uses_one_file_and_no_shot_history(self):
        with TemporaryDirectory() as directory:
            module = Module.__new__(Module)
            module.config = SimpleNamespace(state_dir=Path(directory))
            async def capture(path):
                Path(path).write_bytes(b'png')
                return True
            module.hal = SimpleNamespace(camera_snapshot=capture)
            for _ in range(2):
                result = asyncio.run(module.cmd('preview', {}))
                self.assertEqual(result['url'], '/api/camera/preview')
            self.assertEqual(len(list(Path(directory).iterdir())), 1)
            self.assertTrue(module._last_preview)

    def test_preview_failure_surfaces_driver_error(self):
        with TemporaryDirectory() as directory:
            module = Module.__new__(Module)
            module.config = SimpleNamespace(state_dir=Path(directory))
            async def capture(path):
                return False
            module.hal = SimpleNamespace(camera_snapshot=capture, camera=SimpleNamespace(last_error='sensor pipeline unavailable'))
            with self.assertRaisesRegex(ZeluxError, 'sensor pipeline unavailable'):
                asyncio.run(module.cmd('preview', {}))
