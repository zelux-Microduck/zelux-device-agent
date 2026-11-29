import importlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from zeluxd.hal.base import JOINT_IDS
from zeluxd.modules.servos import Module, pose_ticks
from zeluxd.servo_mapping import mirror_leg_id


class LegMappingTests(unittest.IsolatedAsyncioTestCase):
    def test_pose_banks_swap_but_physical_directions_and_head_do_not(self):
        directions = {sid: 1 for sid in JOINT_IDS}
        normal = dict(zip(JOINT_IDS, pose_ticks('stand', directions)))
        mirrored = dict(zip(JOINT_IDS, pose_ticks('stand', directions, True)))
        for sid in JOINT_IDS:
            self.assertEqual(mirrored[sid], normal[mirror_leg_id(sid, True)])
            self.assertEqual(mirror_leg_id(mirror_leg_id(sid, True), True), sid)
        directions[12] = -1
        reversed_pose = dict(zip(JOINT_IDS, pose_ticks('stand', directions, True)))
        self.assertEqual(reversed_pose[12], 4096 - mirrored[12])
        self.assertEqual(reversed_pose[22], mirrored[22])

    async def test_mapping_and_restart_confirmations_cross_ipc(self):
        module = object.__new__(Module)
        module.config = SimpleNamespace(robotd_socket='/run/robotd.sock')
        for args in (
            {'action': 'mirror_legs', 'mirrored': True, 'expected_mirrored': False,
             'expected': [1] * 15, 'confirmed': True},
            {'action': 'restart', 'expected_leg_ids_mirrored': True,
             'expected': [1] * 15, 'confirmed': True},
        ):
            reader = SimpleNamespace(readline=AsyncMock(return_value=json.dumps(
                {'id': 1, 'result': {'accepted': True}}).encode()))
            writes = []
            writer = SimpleNamespace(write=writes.append, drain=AsyncMock(), close=lambda: None,
                                     wait_closed=AsyncMock())
            with patch('asyncio.open_unix_connection', new_callable=AsyncMock, create=True,
                       return_value=(reader, writer)):
                await module._direction(args)
            self.assertEqual(json.loads(writes[0])['params'], args)

    async def test_invalid_mirror_cannot_open_socket(self):
        module = object.__new__(Module)
        for args in (
            {'action': 'mirror_legs', 'expected': [1] * 15, 'confirmed': True},
            {'action': 'mirror_legs', 'mirrored': 1, 'expected_mirrored': False,
             'expected': [1] * 15, 'confirmed': True},
        ):
            with patch('asyncio.open_unix_connection', new_callable=AsyncMock, create=True) as connect:
                with self.assertRaises(Exception):
                    await module._direction(args)
                connect.assert_not_called()

    def test_builtin_and_external_snapshot_keep_runtime_mapping(self):
        for module_name in ('zeluxd.hal.radxa_servo', 'zelux_drivers.radxa.servo'):
            driver_type = importlib.import_module(module_name).RadxaServo
            driver = object.__new__(driver_type)
            driver.sim = False
            driver.port = '/dev/ttyS2'
            driver._missing = []
            driver._need_robotd_session = lambda: None
            payload = {'leg_ids_mirrored': True, 'items': [
                {'id': 10, 'raw': [0, 8, 0, 0, 0, 0, 80, 30],
                 'model_direction': -1, 'torque': False}]}
            driver._servo_command_sync = lambda op: {'data': list(json.dumps(payload).encode())}
            snapshot = driver._read_all_sync()
            self.assertTrue(snapshot['leg_ids_mirrored'])
            self.assertEqual(snapshot['items'][0]['id'], 10)
            self.assertEqual(snapshot['items'][0]['model_direction'], -1)
