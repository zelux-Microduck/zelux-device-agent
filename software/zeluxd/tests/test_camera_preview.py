import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock

from zeluxd.modules.vision import Module
from zeluxd.errors import ZeluxError
from zeluxd.hal.radxa import RadxaHal
from zeluxd.hal.sim import SimHal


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
            self.assertTrue(module._captured_frame)

    def test_preview_failure_surfaces_driver_error(self):
        with TemporaryDirectory() as directory:
            module = Module.__new__(Module)
            module.config = SimpleNamespace(state_dir=Path(directory))
            async def capture(path):
                return False
            module.hal = RadxaHal.__new__(RadxaHal)
            module.hal.camera = SimpleNamespace(snapshot=capture, last_error='sensor pipeline unavailable')
            with self.assertRaisesRegex(ZeluxError, 'sensor pipeline unavailable'):
                asyncio.run(module.cmd('preview', {}))

    def test_failed_capture_keeps_last_published_frame_and_no_history_entry(self):
        with TemporaryDirectory() as directory:
            module = Module.__new__(Module)
            module.config = SimpleNamespace(state_dir=Path(directory))
            module.shots_dir = Path(directory) / 'shots'
            published = Path(directory) / 'camera-preview.png'
            published.write_bytes(b'complete')
            async def capture(path):
                Path(path).write_bytes(b'partial')
                return False
            module.hal = SimpleNamespace(camera_snapshot=capture)
            for op in ('preview', 'snapshot'):
                with self.assertRaises(ZeluxError):
                    asyncio.run(module.cmd(op, {}))
            self.assertEqual(published.read_bytes(), b'complete')
            self.assertEqual(list(module.shots_dir.iterdir()), [])

    def test_concurrent_snapshots_each_publish_their_own_bytes(self):
        with TemporaryDirectory() as directory:
            module = Module.__new__(Module)
            module.shots_dir = Path(directory)
            module.log_event = Mock()
            async def capture(path):
                await asyncio.sleep(0)
                Path(path).write_bytes(Path(path).name.encode())
                return True
            module.hal = SimpleNamespace(camera_snapshot=capture)
            async def shots():
                return await asyncio.gather(*(module.cmd('snapshot', {}) for _ in range(4)))
            result = asyncio.run(shots())
            names = {item['name'] for item in result}
            self.assertEqual(len(names), 4)
            for name in names:
                self.assertEqual((module.shots_dir / name).read_bytes(), name.encode())

    def test_state_uses_cached_driver_capabilities_and_status_refreshes_them(self):
        with TemporaryDirectory() as directory:
            hal = RadxaHal.__new__(RadxaHal)
            hal.camera = SimpleNamespace(info=Mock(return_value={'available': True}), preview_frames=Mock())
            hal._camera_info = {}
            module = Module(SimpleNamespace(hal=hal, config=SimpleNamespace(
                state_dir=Path(directory), shots_dir=Path(directory), models_dir=Path(directory))))
            for _ in range(3):
                self.assertNotIn('preview_available', module.state()['vision'])
            hal.camera.info.assert_not_called()
            old = asyncio.run(module.cmd('status', {}))['vision']
            self.assertNotIn('snapshot_available', old)
            self.assertNotIn('preview_available', old)
            hal.camera.info.return_value = {'available': False, 'snapshot_available': True, 'preview_available': False}
            state = asyncio.run(module.cmd('status', {}))['vision']
            self.assertEqual(state['camera'], 'unknown')
            self.assertTrue(state['snapshot_available'])
            self.assertFalse(state['preview_available'])
            self.assertEqual(hal.camera.info.call_count, 2)
            module._captured_frame = True
            hal.camera.info.return_value = {'available': False, 'snapshot_available': False,
                                           'preview_available': False, 'reason': 'USB disconnected'}
            state = asyncio.run(module.cmd('status', {}))['vision']
            self.assertEqual((state['camera'], state['camera_reason']), ('offline', 'USB disconnected'))
            hal.camera.info.return_value = {'available': True, 'snapshot_available': True, 'preview_available': True}
            self.assertEqual(asyncio.run(module.cmd('status', {}))['vision']['camera'], 'unknown')
            del hal.camera.preview_frames
            hal.camera.info.return_value = {'available': True}
            self.assertFalse(asyncio.run(module.cmd('status', {}))['vision']['preview_available'])
            module.hal = SimHal.__new__(SimHal)
            self.assertTrue(module.state()['vision']['snapshot_available'])
            self.assertFalse(module.state()['vision']['preview_available'])

    def test_missing_driver_and_empty_stream_report_actionable_errors(self):
        hal = RadxaHal.__new__(RadxaHal)
        hal.camera = None
        hal.driver_report = {'camera': {'error': '未安装摄像头驱动'}}
        module = Module.__new__(Module)
        module.hal = hal
        module._captured_frame = False
        self.assertFalse(hal.snapshot_camera()['available'])
        with self.assertRaisesRegex(ZeluxError, '未安装摄像头驱动'):
            asyncio.run(hal.camera_snapshot('unused'))
        with self.assertRaisesRegex(ZeluxError, '未安装摄像头驱动'):
            asyncio.run(anext(module.preview_frames()))
        async def empty():
            for frame in ():
                yield frame
        hal.camera = SimpleNamespace(preview_frames=empty, wait_preview_closed=AsyncMock())
        with self.assertRaisesRegex(ZeluxError, '未返回首帧'):
            asyncio.run(anext(module.preview_frames()))
        self.assertIn('未返回首帧', module._cam_err)
        hal.camera.wait_preview_closed.assert_awaited_once()

        module._captured_frame = True
        module._cam_err = ''
        with self.assertRaisesRegex(ZeluxError, '未返回首帧'):
            asyncio.run(anext(module.preview_frames()))
        self.assertEqual(module._cam_err, '')
