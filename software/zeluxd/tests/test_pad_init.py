import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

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
        pad._drive_generation = 0
        pad.ctx = SimpleNamespace(hub=SimpleNamespace(estop={"state": "ready"}))
        pad.hal = SimpleNamespace(robot_init=AsyncMock(return_value={'accepted': True}))
        pad.log_event = Mock()
        return pad

    async def test_pad_stand_request_never_acquires_driver(self):
        pad = self.make_pad()
        result = await pad.cmd('init', {'_client_session': 'tab'})
        pad.hal.robot_init.assert_awaited_once_with(ground_recovery=False)
        self.assertTrue(result['init_requested'])
        self.assertFalse(result['drive_enabled'])
        self.assertFalse(pad._armed)
        self.assertIsNone(pad._drive_owner)

    async def test_driver_owner_and_armed_both_block_init(self):
        for armed, owner in [(True, None), (False, 'another-tab')]:
            pad = self.make_pad()
            pad._armed, pad._drive_owner = armed, owner
            with self.assertRaises(Exception):
                await pad.cmd('init', {'_client_session': 'tab'})
            pad.hal.robot_init.assert_not_awaited()

    async def test_refusal_is_not_reported_as_success(self):
        pad = self.make_pad()
        pad.hal.robot_init.return_value = {'accepted': False, 'reason': 'maintenance active'}
        with self.assertRaisesRegex(Exception, 'maintenance active'):
            await pad.cmd('init', {'_client_session': 'tab'})
        pad.log_event.assert_not_called()

    async def test_hal_uses_robotd_not_pose_or_uart(self):
        hal = object.__new__(RadxaHal)
        hal._robot_motion = SimpleNamespace(init=AsyncMock(return_value={'accepted': True}))
        self.assertTrue((await hal.robot_init())['accepted'])
        hal._robot_motion.init.assert_awaited_once_with(ground_recovery=False)

    def stand_wire(self, *responses):
        reader = asyncio.StreamReader()
        for i, payload in enumerate(responses, start=1):
            reader.feed_data(json.dumps({'id': i, **payload}).encode() + b'\n')
        reader.feed_eof()
        writer = SimpleNamespace(write=Mock(), drain=AsyncMock(), close=Mock(), wait_closed=AsyncMock())
        return writer, patch('asyncio.open_unix_connection', create=True, new=AsyncMock(return_value=(reader, writer)))

    async def test_controller_owns_standing_and_unsupported_peer_uses_home_only(self):
        status = {'phase': 'assessing', 'request_id': 4, 'walk_ready': False}
        for replies, methods, expected in [
                ([{'result': status}], ['robot.standUp'], {'accepted': True, 'ground_recovery': status}),
                ([{'error': {'code': -32601}}, {'result': {'accepted': True}}],
                 ['robot.standUp', 'robot.init'], {'accepted': True, 'legacy_home': True})]:
            writer, connection = self.stand_wire(*replies)
            motion = RobotdMotion('/unused')
            with connection as opened:
                self.assertEqual(await motion.init(ground_recovery=True), expected)
            opened.assert_awaited_once()
            self.assertEqual([json.loads(c.args[0])['method'] for c in writer.write.call_args_list], methods)
            self.assertFalse(motion.enabled)
            if 'ground_recovery' in expected:
                writer.close.assert_not_called()
                await motion.cancel_stand()
            writer.close.assert_called_once()

    async def test_refused_interrupted_or_malformed_stand_never_falls_back(self):
        for response in [{'error': {'code': -32001, 'message': 'busy'}},
                         {'result': {'accepted': False, 'reason': 'maintenance active'}},
                         {'result': {}}, {'result': {'request_id': True}}]:
            motion = RobotdMotion('/unused')
            writer, connection = self.stand_wire(response)
            with connection, self.assertRaises(RuntimeError):
                await motion.init(ground_recovery=True)
            self.assertEqual(writer.write.call_count, 1)
        motion = RobotdMotion('/unused')
        motion.enabled = True
        with patch('asyncio.open_unix_connection', create=True, new_callable=AsyncMock) as opened, self.assertRaises(RuntimeError):
            await motion.init(ground_recovery=True)
        opened.assert_not_awaited()

    async def test_stand_binds_only_its_page_and_reuses_the_generation(self):
        pad = self.make_pad()
        pad.hal.robot_init.return_value = {'accepted': True, 'ground_recovery': {'request_id': 6}}
        args = {'_client_session': 'tab', 'ground_recovery': True}
        first = await pad.cmd('init', args)
        again = await pad.cmd('init', args)
        self.assertEqual(first['lease_generation'], again['lease_generation'])
        self.assertFalse(pad._armed)
        with self.assertRaises(Exception):
            await pad.cmd('init', {**args, '_client_session': 'other'})
        self.assertEqual(pad.hal.robot_init.await_count, 2)

    async def test_same_robotd_peer_runs_stand_duplicate_and_explicit_walk(self):
        motion = RobotdMotion('/unused')
        assessing = {'phase': 'assessing', 'request_id': 17, 'walk_ready': False}
        standing = {**assessing, 'phase': 'standing', 'walk_ready': True}
        health = {'healthy': True, 'imu': {'ready': True}, 'control_loop': {'last_tick_age_ms': 8},
                  'execution': {'ground_recovery': standing}}
        driven = {**health, 'execution': {'state': 'policy', 'policy_enabled': True, 'driver': {'armed': True}}}
        ack = {'accepted': True}
        replies = [assessing, assessing, {'active': False}, health, ack, ack, ack, ack, driven]
        writer, connection = self.stand_wire(*({'result': data} for data in replies))
        with connection as opened:
            for _ in range(2):
                self.assertEqual((await motion.init(ground_recovery=True))['ground_recovery'], assessing)
                self.assertFalse(motion.enabled)
            self.assertTrue((await motion.drive(True, stand_request_id=17))['accepted'])
            await motion.cancel_stand()  # A late stand-only release cannot touch the new driving lease.
            writer.close.assert_not_called()
            opened.assert_awaited_once()
            self.assertTrue(motion.enabled)
            calls = [json.loads(call.args[0]) for call in writer.write.call_args_list]
            self.assertEqual([call['method'] for call in calls], ['robot.standUp', 'robot.standUp',
                             'robot.servoSession', 'robot.health', 'robot.driverSession', 'robot.mouth',
                             'robot.stop', 'robot.enable', 'robot.health'])
            self.assertEqual(calls[-2]['params'], {'on': True, 'stand_request_id': 17})
            await motion.close()
