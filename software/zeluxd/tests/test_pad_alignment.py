import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from zeluxd.modules.pad import Module as Pad


class PadAlignmentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.context = SimpleNamespace(
            config=SimpleNamespace(mode='sim', state_dir=Path(self.directory.name)),
            hal=SimpleNamespace(),
        )
        self.pad = Pad(self.context)
        self.pad.log_event = Mock()
        self.pad.emit = Mock()

    async def asyncTearDown(self):
        self.pad._clear_virtual_keys()
        if self.pad._hold_task:
            self.pad._hold_task.cancel()
            await asyncio.gather(self.pad._hold_task, return_exceptions=True)

    async def test_soft_deadzone_and_expo_shaping(self):
        for raw, expected in [(0, 0), (.079, 0), (.08, 0), (-.08, 0),
                              (.5, ((.5 - .08) / .92) ** 1.6),
                              (-.5, -((.5 - .08) / .92) ** 1.6),
                              (1, 1), (-1, -1), (2, 1), (-2, -1),
                              (float('nan'), 0), (float('inf'), 0)]:
            with self.subTest(raw=raw):
                self.assertEqual(Pad._shape(raw), expected)
        self.pad._op_sticks({'seq': 1, 'ly': -.5, 'lx': .5, 'rx': -.5})
        shaped = ((.5 - .08) / .92) ** 1.6
        self.assertEqual(self.pad._target, (.4 * shaped, -.3 * shaped, shaped))
        self.pad._op_sticks({'seq': 2})
        self.assertEqual(self.pad._target, (0, 0, 0))

    async def test_unbound_default_key_survives_reload_and_does_nothing(self):
        self.pad._op_bind({'button': 'a', 'slot': 'none'})
        reloaded = Pad(self.context)
        reloaded._request_slot = AsyncMock()
        await reloaded._press('a')
        reloaded._request_slot.assert_not_awaited()
        self.assertEqual(reloaded._bindings['a'], 'none')

    async def test_virtual_hold_release_and_owner_isolation(self):
        await self.pad._op_key({'key': 'dpad_up', 'down': True, '_client_session': 'one'})
        task = self.pad._hold_task
        self.assertIn('dpad_up', self.pad._pressed)
        with self.assertRaises(Exception):
            await self.pad._op_key({'key': 'dpad_up', 'down': False, '_client_session': 'two'})
        self.assertIn('dpad_up', self.pad._pressed)
        await self.pad._op_key({'key': 'dpad_up', 'down': False, '_client_session': 'one'})
        await asyncio.gather(task, return_exceptions=True)
        self.assertNotIn('dpad_up', self.pad._pressed)
        self.assertIsNone(self.pad._hold)
        self.assertIsNone(self.pad._hold_task)

    async def test_disconnect_without_driving_cancels_held_key(self):
        await self.pad._op_key({'key': 'dpad_up', 'down': True, '_client_session': 'one'})
        task = self.pad._hold_task
        await self.pad.disconnect_session('two')
        self.assertIn('dpad_up', self.pad._pressed)
        await self.pad.disconnect_session('one')
        await asyncio.gather(task, return_exceptions=True)
        self.assertFalse(self.pad._pressed)
        self.assertFalse(self.pad._virtual_keys)
        self.assertIsNone(self.pad._hold)

    async def test_failed_action_never_leaves_key_pressed(self):
        self.pad._request_slot = AsyncMock(side_effect=RuntimeError('slot unavailable'))
        with self.assertRaises(RuntimeError):
            await self.pad._op_key({'key': 'a', 'down': True, '_client_session': 'one'})
        self.assertFalse(self.pad._pressed)
        self.assertFalse(self.pad._virtual_keys)

    async def test_estop_inhibition_clears_held_keys(self):
        await self.pad._op_key({'key': 'dpad_up', 'down': True, '_client_session': 'one'})
        task = self.pad._hold_task
        self.pad.inhibit()
        await asyncio.gather(task, return_exceptions=True)
        self.assertFalse(self.pad._pressed)
        self.assertFalse(self.pad._virtual_keys)

    async def test_radxa_never_reports_a_local_only_gait_switch(self):
        self.pad.config.mode = 'radxa'
        self.pad._pressed.add('dpad_up')
        with patch('zeluxd.modules.pad.asyncio.sleep', new=AsyncMock()):
            await self.pad._hold_gaits('dpad_up')
        self.assertEqual(self.pad._gait, 'walk')
        self.assertIn('未切换', self.pad._note)
        self.pad.emit.assert_not_called()

    async def test_key_edge_requires_a_real_boolean(self):
        with self.assertRaises(Exception):
            await self.pad._op_key({'key': 'a', 'down': 'false'})
        self.assertFalse(self.pad._pressed)
