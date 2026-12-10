import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from zeluxd.modules.pad import Module as Pad
from zeluxd.robotd_motion import RobotdMotion
from zeluxd.hal.radxa import RadxaHal
from zeluxd.hub import Hub


class PadInitTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_releases_pad_while_voice_is_still_stopping(self):
        release_voice, pad_released = asyncio.Event(), asyncio.Event()
        async def stop_voice(_):
            await release_voice.wait()
        async def stop_pad(_):
            pad_released.set()
        hub = SimpleNamespace(modules={"ai": SimpleNamespace(disconnect_session=stop_voice),
                                       "pad": SimpleNamespace(disconnect_session=stop_pad)}, locks={})
        cleanup = asyncio.create_task(Hub.disconnect_client(hub, "tab"))
        try:
            await asyncio.wait_for(pad_released.wait(), 1)
        finally:
            release_voice.set()
            await cleanup

    def make_pad(self):
        pad = object.__new__(Pad)
        pad._armed = False
        pad._drive_owner = None
        pad.hal = SimpleNamespace(robot_init=AsyncMock(return_value={'accepted': True}))
        pad.log_event = Mock()
        return pad

    async def test_pad_init_only_requests_home(self):
        pad = self.make_pad()
        result = await pad.cmd('init', {})
        pad.hal.robot_init.assert_awaited_once_with()
        self.assertTrue(result['init_requested'])
        self.assertFalse(result['drive_enabled'])
        self.assertFalse(pad._armed)
        self.assertIsNone(pad._drive_owner)

    async def test_driver_owner_and_armed_both_block_init(self):
        for armed, owner in [(True, None), (False, 'another-tab')]:
            pad = self.make_pad()
            pad._armed, pad._drive_owner = armed, owner
            with self.assertRaises(Exception):
                await pad.cmd('init', {})
            pad.hal.robot_init.assert_not_awaited()

    async def test_refusal_is_not_reported_as_success(self):
        pad = self.make_pad()
        pad.hal.robot_init.return_value = {'accepted': False, 'reason': 'maintenance active'}
        with self.assertRaisesRegex(Exception, 'maintenance active'):
            await pad.cmd('init', {})
        pad.log_event.assert_not_called()

    async def test_hal_uses_robotd_not_pose_or_uart(self):
        hal = object.__new__(RadxaHal)
        hal._robot_motion = SimpleNamespace(init=AsyncMock(return_value={'accepted': True}))
        self.assertTrue((await hal.robot_init())['accepted'])
        hal._robot_motion.init.assert_awaited_once_with()

    async def test_rpc_never_enables_policy(self):
        motion = RobotdMotion('/unused')
        motion.call = AsyncMock(return_value={'accepted': True})
        self.assertTrue((await motion.init())['accepted'])
        motion.call.assert_awaited_once_with('robot.init')
        self.assertFalse(motion.enabled)

    async def test_rpc_rejects_unacknowledged_or_active_drive(self):
        for response in [{}, {'accepted': False, 'reason': 'busy'}]:
            motion = RobotdMotion('/unused')
            motion.call = AsyncMock(return_value=response)
            with self.assertRaises(RuntimeError):
                await motion.init()
        motion = RobotdMotion('/unused')
        motion.enabled = True
        motion.call = AsyncMock()
        with self.assertRaises(RuntimeError):
            await motion.init()
        motion.call.assert_not_awaited()
