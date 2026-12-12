import asyncio
import json
import unittest
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from zeluxd.robotd_motion import RobotdMotion, RobotdRefused
from zeluxd.hal.radxa import RadxaHal
from zeluxd.modules.pad import Module as Pad
from zeluxd.hub import Hub


class MotionTests(unittest.IsolatedAsyncioTestCase):
    async def test_voice_catalog_uses_loaded_models_and_available_builtins(self):
        motion = RobotdMotion('/unused')
        responses = {'robot.policies': {'enabled': True, 'skills': ['roulade']},
                     'robot.skills': {'skills': [{'name': 'missing'}], 'built_in': ['ground_pick']}}
        motion._call_once = AsyncMock(side_effect=responses.__getitem__)
        self.assertEqual(await motion.loaded_skills(), {'roulade', 'ground_pick'})
        del responses['robot.skills']['built_in']  # robotd omits an empty list
        self.assertEqual(await motion.loaded_skills(), {'roulade'})
        responses['robot.policies']['enabled'] = False
        self.assertFalse(await motion.loaded_skills())

    async def test_manual_takeover_while_waiting_for_socket_drops_voice_skill(self):
        motion = RobotdMotion('/unused')
        motion.enabled = True
        motion._drive_reader, motion._drive_writer = object(), object()
        motion._exchange = AsyncMock()
        guard = Mock()
        async with motion._drive_rpc_lock:
            task = asyncio.create_task(motion.skill('roulade', before_send=guard))
            await asyncio.sleep(0)
            guard.side_effect = RobotdRefused('manual takeover')
        with self.assertRaisesRegex(RobotdRefused, 'takeover'):
            await task
        motion._exchange.assert_not_awaited()
        self.assertTrue(motion.enabled)

    async def test_virtual_triggers_share_one_opening_and_release_independently_of_speed(self):
        pad = self.session_pad()
        pad._drive_owner, pad._armed, pad._axes = 'web', True, {}
        pad._drive_state = 'ready'
        pad.hal = SimpleNamespace(move=AsyncMock(), drive_mouth=AsyncMock())
        owner = {'_client_session': 'web', 'lease_generation': 0}
        pad._send_speed = Pad._send_speed.__get__(pad)
        for i, triggers in enumerate([{'lt': .6, 'rt': 1}, {'lt': .6, 'rt': 1},
                                      {'lt': .6}, {'lt': .6, 'rt': .2}, {}]):
            self.assertTrue((await pad.cmd('sticks', {**owner, 'seq': i, **triggers}))['accepted'])
            await pad._send_speed(0, 0, 0)
            if i == 0:
                await pad.cmd('stop', owner)  # Releasing the velocity stick keeps a held trigger.
        self.assertEqual([c.args[0] for c in pad.hal.drive_mouth.await_args_list], [1, .6, 0])
        self.assertFalse((await pad.cmd('sticks', {**owner, 'seq': 2, 'lt': 1}))['accepted'])
        self.assertFalse((await pad.cmd('sticks', {**owner, 'seq': 5, 'rt': 1,
                                                  '_client_session': 'stale'}))['accepted'])
        for invalid in [None, True, '1', -1, 1.01, float('nan'), float('inf')]:
            with self.assertRaisesRegex(Exception, '扳机'):
                await pad.cmd('sticks', {**owner, 'seq': 5, 'lt': invalid})
        self.assertEqual(pad._mouth_target, 0)
        pad._armed = False
        self.assertFalse((await pad.cmd('sticks', {**owner, 'seq': 5, 'lt': 1}))['accepted'])
        self.assertEqual(pad._mouth_target, 0)

    async def test_undelivered_trigger_is_neutralized_on_next_tick_and_heartbeat_loss(self):
        pad = self.session_pad()
        pad._drive_owner, pad._armed, pad._axes, pad._source = 'web', True, {}, 'virtual'
        pad._last_sticks = time.monotonic()
        pad.hal = SimpleNamespace(move=AsyncMock(), drive_mouth=AsyncMock(
            side_effect=[asyncio.TimeoutError(), None, None, None]))
        pad._mouth_target = 1.0
        await Pad._send_speed(pad, 0, 0, 0)
        self.assertEqual(pad._mouth_target, 0)
        self.assertIsNone(pad._mouth_sent)
        await Pad._send_speed(pad, 0, 0, 0)
        pad._mouth_target = .5
        await Pad._send_speed(pad, 0, 0, 0)
        pad._last_sticks -= 2
        async def send_and_end(*values):
            await Pad._send_speed(pad, *values)
            raise asyncio.CancelledError()
        pad._send_speed = send_and_end
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(pad._speed_loop(), 1)
        self.assertEqual([c.args[0] for c in pad.hal.drive_mouth.await_args_list], [1.0, 0.0, .5, 0.0])
        self.assertTrue(pad._armed)

    async def test_web_control_release_closes_mouth_before_retiring_page_ownership(self):
        pad = self.session_pad()
        pad._drive_owner, pad._armed, pad._source = 'web', True, 'virtual'
        pad._mouth_target = pad._mouth_sent = 1.0
        pad._last_sticks = time.monotonic()
        at_write = []
        async def mouth(opening):
            at_write.append((opening, pad._drive_owner))
        pad.hal = SimpleNamespace(move=AsyncMock(), drive_mouth=mouth, drive=AsyncMock())
        pad._send_speed = Pad._send_speed.__get__(pad)
        await pad.disconnect_session('web')
        self.assertEqual(at_write, [(0.0, 'web')])
        self.assertIsNone(pad._drive_owner)
        pad.hal.drive.assert_not_awaited()

    async def test_mouth_uses_existing_driver_and_never_crosses_a_driver_epoch(self):
        client = RobotdMotion('/test')
        client._exchange = AsyncMock(return_value={'accepted': True})
        with patch('asyncio.open_unix_connection', new_callable=AsyncMock, create=True) as connect:
            with self.assertRaisesRegex(RuntimeError, '开始走'):
                await client.mouth(1)
            await client.mouth(0)
            with self.assertRaisesRegex(RuntimeError, '驾驶连接'):
                await client.call('robot.mouth', {'open': 1})
            connect.assert_not_awaited()
        client.enabled = True
        client._drive_reader, client._drive_writer = object(), object()
        await client.mouth(.7)
        client._exchange.assert_awaited_once_with(client._drive_reader, client._drive_writer,
                                                  'robot.mouth', {'open': .7})
        async with client._drive_rpc_lock:
            pending = asyncio.create_task(client.mouth(.8))
            await asyncio.sleep(0)
            client.inhibit()
        with self.assertRaisesRegex(RuntimeError, '取代'):
            await pending
        self.assertEqual(client._exchange.await_count, 1)

    async def test_unacknowledged_close_retires_its_driver_before_page_exit(self):
        client = RobotdMotion('/test')
        writer = SimpleNamespace(close=Mock(), wait_closed=AsyncMock())
        client.enabled, client._drive_writer = True, writer
        client.call = AsyncMock(side_effect=asyncio.TimeoutError())
        with self.assertRaises(asyncio.TimeoutError):
            await client.mouth(0)
        writer.close.assert_called_once()
        self.assertFalse(client.enabled)
        self.assertIsNone(client._drive_writer)

    async def test_skills_require_live_policy_and_reuse_driver(self):
        client = RobotdMotion('/test')
        client.call = AsyncMock(return_value={'accepted': True})
        with self.assertRaisesRegex(RuntimeError, '开始走'):
            await client.skill('roulade')
        client.call.assert_not_awaited()
        client.enabled = True
        client._drive_writer = object()
        for name in ('roulade', 'sit_toggle', 'ground_pick', 'kick_left'):
            self.assertTrue((await client.skill(name))['accepted'])
            client.call.assert_awaited_with('robot.do', {'skill': name})
        with self.assertRaises(ValueError):
            await client.skill('stand')
        client.call.return_value = {'accepted': False, 'reason': 'not loaded'}
        with self.assertRaisesRegex(RuntimeError, 'not loaded'):
            await client.skill('kick_right')
        self.assertNotIn('robot.init', [call.args[0] for call in client.call.await_args_list])

    async def test_unavailable_skill_keeps_existing_driver_connection(self):
        client = RobotdMotion('/test')
        client.enabled = True
        client._drive_reader = client._drive_writer = object()
        client._exchange = AsyncMock(side_effect=RobotdRefused('no skill configured'))
        client._close_driver_session = AsyncMock()
        with self.assertRaisesRegex(RobotdRefused, 'no skill'):
            await client.skill('kick_right')
        client._close_driver_session.assert_not_awaited()
        self.assertTrue(client.enabled)

    async def test_pad_skills_route_to_robotd_not_training_records_or_servo_pose(self):
        pad = self.session_pad()
        pad._drive_owner, pad._drive_generation = 'web', 7
        pad._armed, pad._drive_state = True, 'ready'
        pad.hal = SimpleNamespace(robot_skill=AsyncMock(return_value={'accepted': True}), pose=AsyncMock())
        pad.emit = lambda *args: None
        args = {'_client_session': 'web', 'lease_generation': 7}
        for name, expected in [('roulade', 'roulade'), ('sitstand', 'sit_toggle'),
                               ('sit_toggle', 'sit_toggle'), ('ground_pick', 'ground_pick')]:
            result = await pad.cmd('skill', {**args, 'name': name})
            self.assertTrue(result['accepted'])
            pad.hal.robot_skill.assert_awaited_with(expected)
        await pad._sit_toggle()
        pad.hal.pose.assert_not_awaited()
        for invalid in ({}, {**args, '_client_session': 'other'}, {**args, 'lease_generation': 6}):
            with self.assertRaisesRegex(Exception, '控制权'):
                await pad.cmd('skill', {**invalid, 'name': 'roulade'})
        pad._armed = False
        with self.assertRaisesRegex(Exception, '开始走'):
            await pad.cmd('skill', {**args, 'name': 'roulade'})

    async def test_pad_never_reports_refused_or_missing_model_as_triggered(self):
        pad = self.session_pad()
        pad._armed, pad._drive_state = True, 'ready'
        pad.emit = Mock()
        pad.hal = SimpleNamespace(robot_skill=AsyncMock(return_value={'accepted': False, 'reason': 'not loaded'}))
        with self.assertRaisesRegex(Exception, 'not loaded'):
            await pad._request_slot('kick_right', 'test')
        pad.emit.assert_not_called()
        for slot in ('stand', 'walk'):
            with self.assertRaisesRegex(Exception, '一次性动作'):
                await pad._request_slot(slot, 'test')

    async def test_held_roll_refresh_stops_on_release_or_missing_page_heartbeat(self):
        pad = self.session_pad()
        pad._armed, pad._drive_state = True, 'ready'
        pad._bindings = {'x': 'roulade'}
        pad._pressed, pad._virtual_keys = {'x'}, {'x': 'web'}
        pad._drive_owner = 'web'
        pad._virtual_at = time.monotonic()
        pad._hold = pad._hold_task = None
        pad._request_slot = AsyncMock(return_value={'accepted': True})
        pad._start_skill_hold('x')
        await asyncio.sleep(.12)
        pad._request_slot.assert_awaited_once()
        await pad._release('x')
        await asyncio.sleep(.12)
        self.assertEqual(pad._request_slot.await_count, 1)
        pad._pressed.add('x')
        pad._virtual_at = time.monotonic() - 1
        pad._start_skill_hold('x')
        await asyncio.sleep(.12)
        self.assertEqual(pad._request_slot.await_count, 1)
        self.assertEqual(pad._skill_holds, {})

    async def test_stop_confirms_disabled_policy_and_preserves_fault_warning(self):
        fault = 'feedback unavailable or IMU not ready'
        execution = {'profile': 'hd1910-walk-v2', 'policy_enabled': False,
                     'state': 'fault', 'fault': fault}
        for connected in (False, True):
            client = RobotdMotion('/test')
            if connected:
                client._drive_writer = object()
                client._close_driver_session = AsyncMock()
            async def rpc(method, params=None):
                return {'execution': execution, 'healthy': False, 'imu': {'ready': False}} if method == 'robot.health' else {'accepted': True}
            client.call = AsyncMock(side_effect=rpc)
            result = await client.drive(False)
            self.assertTrue(result['accepted'])
            self.assertFalse(result['execution']['policy_enabled'])
            self.assertEqual(result['execution']['fault'], fault)
            self.assertIn(fault, result['warning'])
            self.assertFalse(client.enabled)
            methods = [c.args[0] for c in client.call.await_args_list]
            self.assertNotIn('robot.init', methods)
            if connected:
                self.assertIn('robot.park', methods)
                self.assertNotIn('robot.enable', methods)
                client._close_driver_session.assert_awaited_once()
            else:
                self.assertEqual(methods, ['robot.health'])

    async def test_stop_fault_does_not_hide_still_enabled_or_missing_status(self):
        for enabled in (True, None):
            client = RobotdMotion('/test')
            client.call = AsyncMock(return_value={'execution': {
                'policy_enabled': enabled, 'fault': 'feedback unavailable'}})
            with patch('zeluxd.robotd_motion.DRIVE_CONFIRM_TIMEOUT_S', .01):
                with self.assertRaisesRegex(RuntimeError, '超时'):
                    await client._wait_execution(False, client._epoch)
        client.call = AsyncMock(return_value={})
        with self.assertRaisesRegex(RuntimeError, '缺少'):
            await client._wait_execution(False, client._epoch)

    async def test_park_waits_for_robot_feedback_before_releasing_its_socket(self):
        client = RobotdMotion('/test')
        client.call = AsyncMock(side_effect=[
            {'execution': {'policy_enabled': False, 'state': 'parking'}},
            {'execution': {'policy_enabled': False, 'state': 'holding'}},
        ])
        result = await client._wait_execution(False, client._epoch, parking=True)
        self.assertEqual(result['execution']['state'], 'holding')
        self.assertEqual(client.call.await_count, 2)

    async def test_start_still_rejects_execution_fault(self):
        client = RobotdMotion('/test')
        client.call = AsyncMock(return_value={'execution': {
            'policy_enabled': True, 'fault': 'feedback unavailable or IMU not ready'}})
        with self.assertRaisesRegex(RuntimeError, '策略执行故障'):
            await client._wait_execution(True, client._epoch)

    async def test_pad_stop_retains_warning_and_reports_stop_failure_precisely(self):
        pad = self.session_pad()
        pad.hal = SimpleNamespace(drive=AsyncMock(return_value={'accepted': True}))
        lease = await pad.cmd('control', {'on': True, '_client_session': 'web'})
        args = {'on': False, '_client_session': 'web', 'lease_generation': lease['lease_generation']}
        pad.hal.drive.side_effect = RuntimeError('unconfirmed')
        with self.assertRaisesRegex(Exception, '停止策略未确认'):
            await pad.cmd('policy', args)
        pad.hal.drive.side_effect = None
        pad.hal.drive.return_value = {'accepted': True, 'warning': '策略已关闭；仍存在反馈故障'}
        result = await pad.cmd('policy', args)
        self.assertEqual(pad._note, result['warning'])
        self.assertEqual(pad._drive_state, 'owned')
        self.assertFalse(pad._armed)

    async def test_control_parking_and_policy_are_independent(self):
        pad = self.session_pad()
        pad.hal = SimpleNamespace(drive=AsyncMock(return_value={'accepted': True}))
        lease = await pad.cmd('control', {'on': True, '_client_session': 'web'})
        token = lease['lease_generation']
        args = {'_client_session': 'web', 'lease_generation': token}
        self.assertEqual(lease['drive_state'], 'owned')
        self.assertFalse(pad._armed)
        pad.hal.drive.assert_not_awaited()
        self.assertEqual((await pad.cmd('policy', {**args, 'on': True}))['drive_state'], 'ready')
        pad.hal.drive.assert_awaited_once_with(True)
        self.assertEqual(pad._drive_generation, token)
        pad.hal.drive.reset_mock()
        await pad.cmd('stop', args)
        self.assertTrue(pad._armed)
        self.assertEqual(pad._drive_owner, 'web')
        pad.hal.drive.assert_not_awaited()
        stopped = await pad.cmd('policy', {**args, 'on': False})
        pad.hal.drive.assert_awaited_once_with(False)
        self.assertEqual(stopped['drive_state'], 'owned')
        self.assertEqual(pad._drive_owner, 'web')
        self.assertEqual(pad._drive_generation, token)
        self.assertFalse(pad._armed)
        await pad.cmd('policy', {**args, 'on': True})
        pad.hal.drive.reset_mock()
        released = await pad.cmd('control', {**args, 'on': False})
        self.assertFalse(released['policy_changed'])
        self.assertIsNone(pad._drive_owner)
        pad.hal.drive.assert_not_awaited()

    async def test_old_control_release_is_read_only_after_takeover(self):
        pad = self.session_pad()
        pad.hal = SimpleNamespace(drive=AsyncMock(return_value={'accepted': True}))
        old = await pad.cmd('control', {'on': True, '_client_session': 'old'})
        with self.assertRaises(Exception):
            await pad.cmd('control', {'on': True, '_client_session': 'new'})
        await pad.cmd('control', {'on': True, '_client_session': 'new', 'force': True})
        pad._send_speed.reset_mock()
        args = {'on': False, '_client_session': 'old', 'lease_generation': old['lease_generation']}
        result = await pad.cmd('control', args)
        self.assertFalse(result['released'])
        with self.assertRaises(Exception):
            await pad.cmd('policy', args)
        pad._send_speed.assert_not_awaited()
        pad.hal.drive.assert_not_awaited()
        self.assertEqual(pad._drive_owner, 'new')

    async def test_policy_enable_failure_keeps_control_for_retry(self):
        pad = self.session_pad()
        pad.hal = SimpleNamespace(drive=AsyncMock(side_effect=RuntimeError('not homed')))
        lease = await pad.cmd('control', {'on': True, '_client_session': 'web'})
        args = {'on': True, '_client_session': 'web', 'lease_generation': lease['lease_generation']}
        with self.assertRaises(Exception):
            await pad.cmd('policy', args)
        self.assertEqual(pad._drive_owner, 'web')
        self.assertEqual(pad._drive_generation, lease['lease_generation'])
        self.assertFalse(pad._armed)
        pad.hal.drive.side_effect = None
        pad.hal.drive.return_value = {'accepted': True}
        self.assertEqual((await pad.cmd('policy', args))['drive_state'], 'ready')

    async def test_speed_failures_preserve_page_lease_and_allow_exit(self):
        for failure in (asyncio.TimeoutError(), RuntimeError('disconnected')):
            pad = self.session_pad()
            pad.hal = SimpleNamespace(drive=AsyncMock(return_value={'accepted': True}))
            lease = await pad._op_drive({'on': True, '_client_session': 'web'})
            generation = lease['lease_generation']
            pad.hal.move = AsyncMock(side_effect=failure)
            pad._target = (.3, 0., 0.)
            await Pad._send_speed(pad, .3, 0., 0.)
            self.assertEqual(pad._drive_generation, generation)
            self.assertEqual(pad._drive_owner, 'web')
            self.assertTrue(pad._armed)
            self.assertEqual(pad._target, (0., 0., 0.))
            self.assertFalse(pad._dirty)
            args = {'on': False, '_client_session': 'web',
                    'lease_generation': generation}
            self.assertEqual((await pad._op_drive(args))['drive_state'], 'off')

    async def test_timed_out_velocity_keeps_socket_and_skips_late_reply(self):
        client = RobotdMotion('/test')
        reader = asyncio.StreamReader()
        writer = SimpleNamespace(write=lambda data: None, drain=AsyncMock(),
                                 close=lambda: None, wait_closed=AsyncMock())
        client._drive_reader, client._drive_writer = reader, writer
        client.enabled = True
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(client.move(.1, 0, 0), .01)
        self.assertIs(client._drive_writer, writer)
        self.assertTrue(client.enabled)
        reader.feed_data(b'{"id":1,"result":{"accepted":true}}\n')
        reader.feed_data(b'{"id":2,"result":{"accepted":true}}\n')
        await client.move(.2, 0, 0)
        self.assertEqual(client._rpc_id, 2)
        await client._close_driver_session()
        self.assertFalse(client.enabled)

    async def test_driver_eof_disarms_without_reconnecting(self):
        client = RobotdMotion('/test')
        reader = asyncio.StreamReader()
        reader.feed_eof()
        client._drive_reader = reader
        client._drive_writer = SimpleNamespace(write=lambda data: None, drain=AsyncMock(),
                                              close=lambda: None, wait_closed=AsyncMock())
        client.enabled = True
        with patch('asyncio.open_unix_connection', create=True) as connect:
            with self.assertRaisesRegex(RuntimeError, 'disconnected'):
                await client.move(.1, 0, 0)
            self.assertFalse(client.enabled)
            with self.assertRaises(RuntimeError):
                await client.move(.1, 0, 0)
            connect.assert_not_called()

    async def test_revoked_owner_can_confirm_exit_but_cannot_move(self):
        pad = self.session_pad()
        pad.hal = SimpleNamespace(drive=AsyncMock(return_value={'accepted': True}))
        lease = await pad._op_drive({'on': True, '_client_session': 'web'})
        generation = lease['lease_generation']
        pad.inhibit('velocity timeout')
        pad.inhibit('repeated safety notification')
        self.assertFalse(pad._op_sticks({'_client_session': 'web',
            'lease_generation': generation, 'seq': 1, 'ly': -1})['accepted'])
        with self.assertRaises(Exception):
            await pad._op_drive({'on': False, '_client_session': 'other',
                                 'lease_generation': generation})
        result = await pad._op_drive({'on': False, '_client_session': 'web',
                                      'lease_generation': generation})
        self.assertEqual(result['drive_state'], 'off')
        pad.hal.drive.assert_awaited_with(False)

    async def test_retired_exit_cannot_stop_new_driver(self):
        pad = self.session_pad()
        pad.hal = SimpleNamespace(drive=AsyncMock(return_value={'accepted': True}))
        old = await pad._op_drive({'on': True, '_client_session': 'web'})
        pad.inhibit('velocity timeout')
        await pad._op_drive({'on': True, '_client_session': 'web'})
        pad.hal.drive.reset_mock()
        with self.assertRaises(Exception):
            await pad._op_drive({'on': False, '_client_session': 'web',
                                 'lease_generation': old['lease_generation']})
        pad.hal.drive.assert_not_awaited()

    async def test_failed_exit_can_retry_original_token(self):
        pad = self.session_pad()
        pad.hal = SimpleNamespace(drive=AsyncMock(return_value={'accepted': True}))
        lease = await pad._op_drive({'on': True, '_client_session': 'web'})
        args = {'on': False, '_client_session': 'web',
                'lease_generation': lease['lease_generation']}
        pad.hal.drive.side_effect = RuntimeError('confirmation timeout')
        with self.assertRaises(Exception):
            await pad._op_drive(args)
        pad.hal.drive.side_effect = None
        self.assertEqual((await pad._op_drive(args))['drive_state'], 'off')

    async def test_hal_shutdown_closes_driver_without_requesting_motion(self):
        hal = object.__new__(RadxaHal)
        hal._robot_motion = SimpleNamespace(close=AsyncMock())
        hal._tasks = []
        hal._speakers = {}
        hal.servo = hal.imu = hal.tof = hal.fan = hal.camera = None
        await hal.stop()
        hal._robot_motion.close.assert_awaited_once()

    async def test_cancelled_exit_still_has_owner_for_disconnect_cleanup(self):
        pad = self.session_pad()
        pad._drive_owner, pad._drive_generation, pad._armed = 'web', 1, True
        entered = asyncio.Event()
        calls = 0
        async def stop(*args):
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                await asyncio.Future()
        pad._send_speed = stop
        pad.hal = SimpleNamespace(drive=AsyncMock(return_value={'accepted': True}))
        exiting = asyncio.create_task(pad._op_drive({
            'on': False, '_client_session': 'web', 'lease_generation': 1}))
        await asyncio.wait_for(entered.wait(), 1)
        exiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await exiting
        await pad.disconnect_session('web')
        pad.hal.drive.assert_not_awaited()
        self.assertIsNone(pad._drive_owner)

    async def test_repeated_completed_exit_is_read_only(self):
        client = RobotdMotion('/test')
        client.call = AsyncMock(return_value={'execution': {
            'profile': 'hd1910-walk-v2', 'policy_enabled': False, 'fault': None}})
        self.assertTrue((await client.drive(False))['accepted'])
        client.call.assert_awaited_once_with('robot.health')
        pad = self.session_pad()
        pad._drive_generation, pad._drive_state = 9, 'off'
        pad._last_policy_exit_lease = ('old', 8)
        self.assertTrue((await pad._op_drive({'on': False, 'lease_generation': 8,
                                            '_client_session': 'old'}))['already_off'])
        pad._send_speed.assert_not_awaited()
        pad._drive_owner = 'new'
        with self.assertRaises(Exception):
            await pad._op_drive({'on': False, 'lease_generation': 8, '_client_session': 'old'})

    async def test_old_speed_failure_cannot_inhibit_new_owner(self):
        pad = self.session_pad()
        pad._drive_owner = 'old'
        entered, release = asyncio.Event(), asyncio.Event()
        async def move(*args):
            entered.set()
            await release.wait()
            raise RuntimeError('old connection failed')
        pad.hal = SimpleNamespace(move=move)
        pending = asyncio.create_task(Pad._send_speed(pad, .1, 0, 0))
        await asyncio.wait_for(entered.wait(), 1)
        pad._drive_generation += 1
        pad._drive_owner, pad._armed, pad._drive_state = 'new', True, 'ready'
        release.set()
        await pending
        self.assertEqual(pad._drive_owner, 'new')
        self.assertTrue(pad._armed)

    async def test_queued_speed_cannot_cross_control_epoch(self):
        client = RobotdMotion('/test')
        client._drive_writer = object()
        client._exchange = AsyncMock()
        await client._drive_rpc_lock.acquire()
        pending = asyncio.create_task(client.call('robot.move', {'vx': .1}))
        await asyncio.sleep(0)
        client.inhibit()
        client._drive_rpc_lock.release()
        with self.assertRaisesRegex(RuntimeError, '取代'):
            await pending
        client._exchange.assert_not_awaited()

    async def test_queued_superseded_enable_never_acquires_driver_connection(self):
        client = RobotdMotion('/test')
        client._drive = AsyncMock(return_value={'accepted': True})
        await client._control_lock.acquire()
        old = asyncio.create_task(client.drive(True))
        await asyncio.sleep(0)
        current = asyncio.create_task(client.drive(False))
        await asyncio.sleep(0)
        client._control_lock.release()
        with self.assertRaisesRegex(RuntimeError, '取代'):
            await old
        await current
        self.assertEqual(client._drive.await_count, 1)
        self.assertIs(client._drive.await_args.args[0], False)

    async def test_failed_exit_retires_its_driver_socket(self):
        client = RobotdMotion('/test')
        client._drive_writer = object()
        client.call = AsyncMock(side_effect=[
            {'execution': {'profile': 'hd1910-walk-v2'}}, RuntimeError('stop timeout')])
        client._close_driver_session = AsyncMock()
        with self.assertRaisesRegex(RuntimeError, 'stop timeout'):
            await client.drive(False)
        client._close_driver_session.assert_awaited_once()
        self.assertFalse(client.enabled)

    def session_pad(self):
        pad = object.__new__(Pad)
        pad.config = SimpleNamespace(mode='radxa')
        pad._drive_owner, pad._drive_generation = None, 0
        pad._drive_state, pad._armed, pad._mode = 'off', False, 'drive'
        pad._seq, pad._source, pad._note = -1, None, ''
        pad._dropped = 0
        pad._target = pad._applied = (0., 0., 0.)
        pad._mouth_target = pad._mouth_sent = 0.0
        pad._mouth_lock = asyncio.Lock()
        pad._dirty, pad._last_sticks = False, 0
        pad._wake = asyncio.Event()
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._send_speed = AsyncMock()
        pad.ctx = SimpleNamespace(hub=SimpleNamespace(estop={'state': 'pending'}))
        pad.log_event = lambda *a, **k: None
        return pad

    async def test_departing_owner_releases_stand_without_enabling_or_parking(self):
        pad = self.session_pad()
        pad._drive_state, pad._drive_owner, pad._drive_generation = 'stand', 'tab', 7
        pad.hal = SimpleNamespace(cancel_stand=AsyncMock(), drive=AsyncMock())
        with self.assertRaisesRegex(Exception, '另一页面'):
            await pad.cmd('control', {'on': True, '_client_session': 'other', 'force': True})
        await pad.disconnect_session('other')
        pad.hal.cancel_stand.assert_not_awaited()
        await pad.disconnect_session('tab')
        pad.hal.cancel_stand.assert_awaited_once_with()
        pad.hal.drive.assert_not_awaited()
        self.assertIsNone(pad._drive_owner)
        self.assertFalse(pad._armed)

    async def test_late_enable_reply_or_failure_cannot_overwrite_new_owner(self):
        for fail in (False, True):
            pad = self.session_pad()
            entered, release = asyncio.Event(), asyncio.Event()
            count = 0
            async def drive(on):
                nonlocal count
                count += 1
                if count == 1:
                    entered.set()
                    await release.wait()
                    if fail:
                        raise RuntimeError('old failure')
                return {'accepted': True}
            pad.hal = SimpleNamespace(drive=drive)
            old = asyncio.create_task(pad._op_drive({'on': True, '_client_session': 'old'}))
            await entered.wait()
            await pad._op_drive({'on': True, '_client_session': 'new'})
            release.set()
            with self.assertRaisesRegex(Exception, '取代'):
                await old
            self.assertEqual(pad._drive_owner, 'new')
            self.assertTrue(pad._armed)
            self.assertEqual(pad._drive_state, 'ready')

    async def test_enabled_but_stale_or_unarmed_feedback_is_not_ready(self):
        for change in ({'control_loop': {'last_tick_age_ms': 101}}, {'imu': {'ready': False}},
                       {'healthy': False}, {'execution': {'policy_enabled': True, 'state': 'holding'}}):
            client = RobotdMotion('/test')
            health = {'healthy': True, 'imu': {'ready': True},
                      'control_loop': {'last_tick_age_ms': 5},
                      'execution': {'policy_enabled': True, 'state': 'policy', 'driver': {'armed': True}}}
            health.update(change)
            client.call = AsyncMock(return_value=health)
            with self.assertRaisesRegex(RuntimeError, '禁止驾驶'):
                await client._wait_execution(True, client._epoch)
            self.assertFalse(client.enabled)

    async def test_pad_explicit_enable_resets_estop_only_after_acceptance(self):
        pad = object.__new__(Pad)
        pad.config = SimpleNamespace(mode='radxa')
        pad._armed = False
        pad._drive_owner = None
        pad._drive_generation = 0
        pad._drive_state = 'off'
        pad._seq = -1
        pad._target = pad._applied = (0.0, 0.0, 0.0)
        pad._dirty = False
        pad._source = None
        pad._note = ''
        pad._last_sticks = 0.0
        pad._mode = 'drive'
        pad.ctx = SimpleNamespace(hub=SimpleNamespace(estop={'state': 'pending'}))
        pad.hal = SimpleNamespace(drive=AsyncMock(side_effect=RuntimeError('missing policy')))
        pad._send_speed = AsyncMock()
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._wake = asyncio.Event()
        pad.log_event = lambda *a, **k: None
        with self.assertRaises(Exception):
            await pad._op_drive({'on': True, '_client_session': 'tab-a'})
        self.assertFalse(pad._armed)
        self.assertEqual(pad.ctx.hub.estop['state'], 'pending')
        pad.hal.drive = AsyncMock(return_value={'accepted': True})
        result = await pad._op_drive({'on': True, '_client_session': 'tab-a'})
        self.assertTrue(pad._armed)
        self.assertIsInstance(result['lease_generation'], int)
        self.assertEqual(pad.ctx.hub.estop['state'], 'ready')

    async def test_web_control_generation_blocks_old_tab_and_late_release(self):
        pad = object.__new__(Pad)
        pad.config = SimpleNamespace(mode='radxa')
        pad._drive_owner = None
        pad._drive_generation = 0
        pad._drive_state = 'off'
        pad._armed = False
        pad._mode = 'drive'
        pad._seq = -1
        pad._target = (0, 0, 0)
        pad._applied = (0, 0, 0)
        pad._dirty = False
        pad._wake = asyncio.Event()
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._source = None
        pad._note = ''
        pad._last_sticks = 0
        pad.ctx = SimpleNamespace(hub=SimpleNamespace(estop={'state': 'ready'}))
        pad.hal = SimpleNamespace(drive=AsyncMock(return_value={'accepted': True}))
        pad._send_speed = AsyncMock()
        pad._save = lambda: None
        pad.log_event = lambda *a, **k: None

        first = await pad._op_drive({'on': True, '_client_session': 'tab-a'})
        first_generation = first['lease_generation']
        second = await pad._op_drive({'on': True, '_client_session': 'tab-b'})
        self.assertGreater(second['lease_generation'], first_generation)
        with self.assertRaisesRegex(Exception, '不持有驾驶控制权'):
            await pad._op_drive({'on': False, '_client_session': 'tab-a',
                                 'lease_generation': first_generation})
        stale = pad._op_sticks({'_client_session': 'tab-a', 'lease_generation': first_generation,
                                'seq': 999, 'ly': -1})
        self.assertFalse(stale['accepted'])
        self.assertEqual(pad._drive_owner, 'tab-b')
        self.assertTrue(pad._armed)

    async def test_disconnect_revokes_only_the_owning_web_session(self):
        pad = object.__new__(Pad)
        pad.config = SimpleNamespace(mode='radxa')
        pad._drive_owner = 'tab-b'
        pad._drive_generation = 9
        pad._drive_state = 'ready'
        pad._armed = True
        pad._set_target = lambda *v: None
        pad._send_speed = AsyncMock()
        pad.hal = SimpleNamespace(drive=AsyncMock(return_value={'accepted': True}))
        pad._applied = (0, 0, 0)
        pad.log_event = lambda *a, **k: None
        await pad.disconnect_session('tab-a')
        pad.hal.drive.assert_not_awaited()
        self.assertEqual(pad._drive_owner, 'tab-b')

    async def test_disconnect_of_owner_stops_and_closes_drive(self):
        pad = object.__new__(Pad)
        pad.config = SimpleNamespace(mode='radxa')
        pad._drive_owner = 'tab-a'
        pad._drive_generation = 4
        pad._drive_state = 'ready'
        pad._armed = True
        pad._target = pad._applied = (.2, 0, 0)
        pad._dirty = False
        pad._wake = asyncio.Event()
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._send_speed = AsyncMock()
        pad.hal = SimpleNamespace(drive=AsyncMock(return_value={'accepted': True}))
        pad._set_target = lambda *values: setattr(pad, '_target', values)
        pad.log_event = lambda *a, **k: None
        pad._note = ''

        await pad.disconnect_session('tab-a')

        pad._send_speed.assert_awaited_once_with(0.0, 0.0, 0.0)
        pad.hal.drive.assert_not_awaited()
        self.assertIsNone(pad._drive_owner)
        self.assertFalse(pad._armed)

    async def test_pending_estop_is_not_reported_as_confirmed(self):
        hub = object.__new__(Hub)
        pad = SimpleNamespace(inhibit=lambda reason: reasons.append(reason))
        reasons = []
        hub.modules = {'pad': pad}
        hub.hal = SimpleNamespace(relax=AsyncMock(return_value={'pending': True}))
        result = await hub.relax()
        self.assertEqual(result['state'], 'pending')
        self.assertEqual(hub.estop['state'], 'pending')
        self.assertTrue(reasons)

    async def test_hub_relax_retires_driver_before_hal_sends_safety_override(self):
        events = []
        hub = object.__new__(Hub)
        pad = SimpleNamespace(inhibit=lambda reason: events.append('inhibit'))
        motion = SimpleNamespace(
            relax_barrier=AsyncMock(side_effect=lambda: events.append('driver-barrier'))
        )

        async def relax():
            events.append('robot-relax')
            return {'pending': True}

        hub.modules = {'pad': pad}
        hub.hal = SimpleNamespace(
            _robot_motion=motion,
            relax=AsyncMock(side_effect=relax),
        )
        result = await hub.relax()
        self.assertEqual(events, ['inhibit', 'driver-barrier', 'robot-relax'])
        self.assertEqual(result['state'], 'pending')
        hub.hal.relax.assert_awaited_once()

    async def test_constant_velocity_refreshes_without_new_events(self):
        pad = object.__new__(Pad)
        pad._wake = asyncio.Event()
        pad._armed = pad._moving = True
        pad._last_sticks = time.monotonic()
        pad._dirty = False
        pad._target = pad._applied = (.1, 0, 0)
        calls = []
        async def send(*values):
            calls.append(values)
            if len(calls) == 3:
                raise asyncio.CancelledError()
        pad._send_speed = send
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(pad._speed_loop(), 1)
        self.assertEqual(calls, [(.1, 0, 0)] * 3)

    async def test_stale_input_parks_without_revoking_policy_or_ownership(self):
        pad = object.__new__(Pad)
        pad._drive_generation = 0
        pad._wake = asyncio.Event()
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._armed = pad._moving = True
        pad._last_sticks = time.monotonic() - 2
        pad._dirty = False
        pad._target = pad._applied = (.1, 0, 0)
        calls = []
        async def send(*values):
            calls.append(values)
            raise asyncio.CancelledError()
        pad._send_speed = send
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(pad._speed_loop(), 1)
        self.assertEqual(calls, [(0, 0, 0)])
        self.assertTrue(pad._armed)
        self.assertEqual(pad._last_sticks, 0.0)
        self.assertEqual(pad._target, (0, 0, 0))

    async def test_emergency_cancels_inflight_preflight(self):
        client = RobotdMotion('/test')
        client._begin_driver_session = AsyncMock()
        client._close_driver_session = AsyncMock()
        entered = asyncio.Event()
        resume = asyncio.Event()
        methods = []
        async def rpc(method, params=None):
            methods.append(method)
            if method == 'robot.servoSession':
                return {'active': False}
            if method == 'robot.health':
                entered.set()
                await resume.wait()
                return {'healthy': True, 'imu': {'ready': True}}
            return {'accepted': True}
        client.call = rpc
        driving = asyncio.create_task(client.drive(True))
        await entered.wait()
        stopping = asyncio.create_task(client.relax())
        await asyncio.sleep(0)
        resume.set()
        with self.assertRaises(RuntimeError):
            await driving
        await stopping
        self.assertNotIn('robot.enable', methods)
        self.assertEqual(methods[-1], 'robot.relax')
        self.assertFalse(client.enabled)

    async def test_driver_preflight_failure_releases_socket_lease(self):
        client = RobotdMotion('/test')
        client._begin_driver_session = AsyncMock()
        client._close_driver_session = AsyncMock()

        async def rpc(method, params=None):
            if method == 'robot.servoSession':
                return {'active': False}
            if method == 'robot.health':
                return {'healthy': True, 'imu': {'ready': True}}
            if method == 'robot.stop':
                raise RuntimeError('stop rejected')
            return {'accepted': True}

        client.call = rpc
        with self.assertRaisesRegex(RuntimeError, 'stop rejected'):
            await client.drive(True)
        client._begin_driver_session.assert_awaited_once()
        client._close_driver_session.assert_awaited_once()
        self.assertFalse(client.enabled)

    async def test_sticks_cannot_arm_real_robot(self):
        pad = object.__new__(Pad)
        pad.config = SimpleNamespace(mode='radxa')
        pad._drive_owner = None
        pad._drive_generation = 0
        pad._seq = -1
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._axes = dict(lx=0, ly=0, rx=0, ry=0)
        pad._armed = False
        pad._target = (0, 0, 0)
        pad._note = ''
        pad._wake = asyncio.Event()
        result = pad._op_sticks({'seq': 1, 'ly': -1})
        self.assertFalse(result['accepted'])
        self.assertFalse(pad._armed)
        self.assertEqual(pad._target, (0, 0, 0))
        pad._drive_owner = 'stand-page'
        frame = {'_client_session': 'stand-page', 'lease_generation': 0,
                 'seq': 2, 'ly': -1, 'lt': 1}
        self.assertFalse(pad._op_sticks(frame)['accepted'])
        self.assertEqual(pad._seq, 2)
        self.assertEqual(pad._axes, dict(lx=0, ly=0, rx=0, ry=0))
        self.assertEqual(pad._target, (0, 0, 0))
        pad._armed, pad._source, pad._dropped = True, 'virtual', 0
        self.assertTrue(pad._op_sticks(frame)['dropped'])

    async def test_legacy_start_preserves_control_session(self):
        pad = object.__new__(Pad)
        pad._op_drive = AsyncMock(return_value={'accepted': True})
        await pad.cmd('start', {'_client_session': 'tab-a', 'lease_generation': 7, 'on': False})
        pad._op_drive.assert_awaited_once_with(
            {'_client_session': 'tab-a', 'lease_generation': 7, 'on': True})

    async def test_stick_frames_clear_missing_axes_and_bound_all_motion(self):
        pad = object.__new__(Pad)
        pad.config = SimpleNamespace(mode='sim')
        # Exercise legacy cached limits as well as current defaults.
        pad._limits = {'vx': .6, 'wz': 1.5}
        pad._axes = dict(lx=1, ly=-1, rx=1, ry=1)
        pad._seq = -1
        pad._armed = True
        pad._wake = asyncio.Event()
        pad._mode = 'drive'
        result = pad._op_sticks({'seq': 1, 'lx': -1, 'ly': -1, 'rx': -1})
        self.assertTrue(result['accepted'])
        self.assertEqual(pad._target, (.4, .3, 1.0))
        self.assertEqual(result['speed'], {'vx': .4, 'vy': .3, 'wz': 1.0})
        pad._op_sticks({'seq': 2, 'ly': -.5})
        self.assertGreater(pad._target[0], 0)
        self.assertEqual(pad._target[1:], (0, 0))
        self.assertEqual(pad._axes['lx'], 0)
        pad._op_sticks({'seq': 3})
        self.assertEqual(pad._target, (0, 0, 0))
        pad._op_sticks({'seq': 4, 'ly': float('nan'), 'rx': float('inf')})
        self.assertEqual(pad._target, (0, 0, 0))

    async def test_saved_limits_are_clamped_and_nonfinite_limits_rejected(self):
        from zeluxd.modules.pad import HARD_VX, HARD_WZ, LIMIT_VX, LIMIT_WZ
        self.assertEqual(Pad._lim(.6, LIMIT_VX, HARD_VX), .4)
        self.assertEqual(Pad._lim(1.5, LIMIT_WZ, HARD_WZ), 1.0)
        self.assertEqual(Pad._lim(.2, LIMIT_VX, HARD_VX), .2)
        self.assertEqual(Pad._lim(float('nan'), LIMIT_VX, HARD_VX), LIMIT_VX)

    async def test_releasing_stick_stops_without_revoking_drive(self):
        pad = object.__new__(Pad)
        pad.config = SimpleNamespace(mode='sim')
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._wake = asyncio.Event()
        pad._armed = True
        pad._target = (.2, 0, 0)
        pad._send_speed = AsyncMock()
        await pad._op_stop({})
        self.assertTrue(pad._armed)
        self.assertEqual(pad._target, (0, 0, 0))
        pad._send_speed.assert_awaited_once_with(0, 0, 0)

    async def test_pad_failure_clears_queued_motion(self):
        pad = object.__new__(Pad)
        pad.config = SimpleNamespace(mode='sim')
        pad.hal = SimpleNamespace(move=AsyncMock(side_effect=RuntimeError('missing policy')))
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._wake = asyncio.Event()
        pad._armed = True
        pad._drive_owner = None
        pad._drive_generation = 0
        pad._target = pad._applied = (.3, 0, 0)
        pad._mouth_target = pad._mouth_sent = 0.0
        pad.log_event = lambda *a, **k: None
        await pad._send_speed(.3, 0, 0)
        self.assertTrue(pad._armed)
        self.assertEqual(pad._target, (0, 0, 0))
        self.assertIn('missing policy', pad._note)

    async def test_rpc_framing_and_close(self):
        reader = SimpleNamespace(readline=AsyncMock(return_value=b'{"id":1,"result":{"accepted":true}}\n'))
        writer = SimpleNamespace(write=lambda b: sent.append(b), drain=AsyncMock(),
                                 close=lambda: sent.append(b'closed'), wait_closed=AsyncMock())
        sent = []
        with patch('asyncio.open_unix_connection', new=AsyncMock(return_value=(reader, writer)), create=True):
            await RobotdMotion('/test').call('robot.relax')
        self.assertTrue(sent[0].endswith(b'\n'))
        self.assertEqual(json.loads(sent[0])['method'], 'robot.relax')
        self.assertEqual(sent[-1], b'closed')

    async def test_no_motion_before_explicit_enable(self):
        client = RobotdMotion('/test')
        client.call = AsyncMock()
        with self.assertRaises(RuntimeError):
            await client.move(.1, 0, 0)
        client.call.assert_not_awaited()

    async def test_parking_protocol_is_negotiated_on_the_socket_before_claiming_driver(self):
        for version in (47, None, 48):
            with self.subTest(version=version):
                client = RobotdMotion('/test')
                reader = object()
                writer = SimpleNamespace(close=lambda: None, wait_closed=AsyncMock())
                client._exchange = AsyncMock(side_effect=[{'api_version': version}, {'accepted': True}])
                with patch('asyncio.open_unix_connection', new=AsyncMock(return_value=(reader, writer)), create=True):
                    if version == 48:
                        await client._begin_driver_session()
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'robotd API 48'):
                            await client._begin_driver_session()
                        self.assertIsNone(client._drive_writer)
                calls = client._exchange.await_args_list
                self.assertEqual([c.args[2] for c in calls],
                                 ['hello', 'robot.driverSession'] if version == 48 else ['hello'])
                self.assertTrue(all(c.args[:2] == (reader, writer) for c in calls))

    async def test_unhealthy_or_unknown_imu_never_enables(self):
        for health in ({'healthy': False, 'reason': 'missing policy'}, {'healthy': True}):
            client = RobotdMotion('/test')
            client.call = AsyncMock(side_effect=[{'active': False}, health])
            with self.assertRaises(RuntimeError):
                await client.drive(True)
            self.assertFalse(client.enabled)
            self.assertEqual(client.call.await_count, 2)

    async def test_maintenance_never_enables(self):
        client = RobotdMotion('/test')
        client.call = AsyncMock(return_value={'active': True})
        with self.assertRaises(RuntimeError):
            await client.drive(True)
        self.assertEqual(client.call.await_count, 1)

    async def test_stand_handoff_matches_live_request_before_driver_acquisition(self):
        recovery = {'phase': 'standing', 'walk_ready': True, 'request_id': 7}
        for current, age, requested in [(None, 10, 7), (recovery, 101, 7), (recovery, 10, 6), (recovery, 10, None),
                                         ({**recovery, 'phase': 'recovering'}, 10, 7),
                                         ({**recovery, 'walk_ready': False}, 10, 7)]:
            with self.subTest(status=current, age=age, requested=requested):
                client = RobotdMotion('/test')
                client._stand_id = 7
                client._drive_writer = object()
                health = {'healthy': True, 'imu': {'ready': True}, 'control_loop': {'last_tick_age_ms': age},
                          'execution': {'ground_recovery': current}}
                client.call = AsyncMock(side_effect=[{'active': False}, health])
                client._begin_driver_session = AsyncMock()
                with self.assertRaises(RuntimeError):
                    await client.drive(True, stand_request_id=requested)
                client._begin_driver_session.assert_not_awaited()
                self.assertFalse(client.enabled)

        client = RobotdMotion('/test')
        health = {'healthy': True, 'imu': {'ready': True}, 'control_loop': {'last_tick_age_ms': 10},
                  'execution': {'ground_recovery': recovery}}
        client.call = AsyncMock(side_effect=[{'active': False}, health, {'accepted': True},
                                             {'accepted': True}, {'accepted': True}])
        client._begin_driver_session = AsyncMock()
        client._wait_execution = AsyncMock(return_value={'execution': {'state': 'policy'}})
        client._stand_id = 7
        client._drive_writer = object()
        await client.drive(True, stand_request_id=7)
        client.call.assert_awaited_with('robot.enable', {'on': True, 'stand_request_id': 7})

    async def test_enable_clears_old_mouth_and_twist_and_maps_velocity(self):
        client = RobotdMotion('/test')
        async def begin_session():
            return await client.call('robot.driverSession', {'on': True})
        client._begin_driver_session = AsyncMock(side_effect=begin_session)
        client._close_driver_session = AsyncMock()
        client.call = AsyncMock(side_effect=[{'active': False}, {'healthy': True, 'imu': {'ready': True}},
                                            {'accepted': True}, {'accepted': True}, {'accepted': True}, {'accepted': True},
                                            {'healthy': True, 'imu': {'ready': True},
                                             'control_loop': {'last_tick_age_ms': 10},
                                             'execution': {'policy_enabled': True, 'state': 'policy',
                                                           'driver': {'armed': True}, 'fault': None}},
                                            {'accepted': True}])
        await client.drive(True)
        await client.move(.1, -.2, .3)
        self.assertEqual([c.args[0] for c in client.call.await_args_list],
                         ['robot.servoSession', 'robot.health', 'robot.driverSession', 'robot.mouth', 'robot.stop', 'robot.enable',
                          'robot.health', 'robot.move'])
        self.assertEqual(client.call.await_args_list[3].args[1], {'open': 0.0})
        self.assertEqual(client.call.await_args.args[1], {'vx': .1, 'vy': -.2, 'vyaw': .3})

    async def test_drive_exit_stops_then_disables_and_confirms_policy_off(self):
        client = RobotdMotion('/test')
        client.enabled = True
        client._drive_reader = object()
        client._drive_writer = object()
        client._close_driver_session = AsyncMock()
        client.call = AsyncMock(side_effect=[{'execution': {'profile': 'hd1910-walk-v2'}},
                                            {'accepted': True}, {'accepted': True},
                                            {'execution': {'policy_enabled': False,
                                                           'state': 'limp', 'fault': None}},
                                            {'accepted': True}])
        result = await client.drive(False)
        self.assertEqual([c.args[0] for c in client.call.await_args_list],
                         ['robot.health', 'robot.stop', 'robot.park', 'robot.health',
                          'robot.driverSession'])
        self.assertFalse(client.enabled)
        self.assertFalse(result['execution']['policy_enabled'])

    async def test_exit_does_not_disable_unknown_profile_that_may_return_home(self):
        client = RobotdMotion('/test')
        client.enabled = True
        client.call = AsyncMock(return_value={'execution': {'profile': 'native'}})
        with self.assertRaisesRegex(RuntimeError, 'walk-v2'):
            await client.drive(False)
        self.assertEqual([call.args[0] for call in client.call.await_args_list], ['robot.health'])
        self.assertFalse(client.enabled)

    async def test_exit_refuses_when_the_robotd_driver_socket_was_lost(self):
        client = RobotdMotion('/test')
        client.enabled = True
        client.call = AsyncMock(return_value={'execution': {'profile': 'hd1910-walk-v2'}})
        with self.assertRaisesRegex(RuntimeError, '连接已断开'):
            await client.drive(False)
        client.call.assert_awaited_once_with('robot.health')

    async def test_enable_is_not_reported_success_when_robotd_never_confirms(self):
        client = RobotdMotion('/test')
        async def rpc(method, params=None):
            if method == 'robot.servoSession': return {'active': False}
            if method == 'robot.health':
                if not hasattr(rpc, 'preflight_done'):
                    rpc.preflight_done = True
                    return {'healthy': True, 'imu': {'ready': True}}
                return {'execution': {'policy_enabled': False, 'state': 'limp', 'fault': None}}
            return {'accepted': True}
        client.call = rpc
        async def begin_session():
            return await client.call('robot.driverSession', {'on': True})
        client._begin_driver_session = AsyncMock(side_effect=begin_session)
        client._close_driver_session = AsyncMock()
        with self.assertRaisesRegex(RuntimeError, '确认策略启用超时'):
            await client.drive(True)
        self.assertFalse(client.enabled)

    async def test_drive_exit_epoch_blocks_inflight_enable(self):
        client = RobotdMotion('/test')
        client._drive_reader = object()
        client._drive_writer = object()
        client._close_driver_session = AsyncMock()
        entered = asyncio.Event()
        release = asyncio.Event()
        methods = []
        async def rpc(method, params=None):
            methods.append(method)
            if method == 'robot.servoSession':
                return {'active': False}
            if method == 'robot.health' and len(methods) == 2:
                return {'healthy': True, 'imu': {'ready': True}}
            if method == 'robot.health':
                return {'execution': {'profile': 'hd1910-walk-v2', 'policy_enabled': False,
                                      'state': 'limp', 'fault': None}}
            if method == 'robot.stop' and not entered.is_set():
                entered.set()
                await release.wait()
                return {'accepted': True}
            return {'accepted': True}
        client.call = rpc
        async def begin_session():
            return await client.call('robot.driverSession', {'on': True})
        client._begin_driver_session = AsyncMock(side_effect=begin_session)
        client._close_driver_session = AsyncMock()
        enable = asyncio.create_task(client.drive(True))
        await entered.wait()
        exit_task = asyncio.create_task(client.drive(False))
        await asyncio.sleep(0)
        release.set()
        with self.assertRaises(RuntimeError):
            await enable
        await exit_task
        self.assertIn('robot.park', methods)
        self.assertEqual(methods[-2:], ['robot.health', 'robot.driverSession'])
        self.assertFalse(client.enabled)

    async def test_velocity_timeout_preserves_driver_but_emergency_disarms(self):
        client = RobotdMotion('/test')
        client.enabled = True
        client.call = AsyncMock(side_effect=asyncio.TimeoutError())
        with self.assertRaises(asyncio.TimeoutError):
            await client.move(.1, 0, 0)
        self.assertTrue(client.enabled)
        client.enabled = True
        with self.assertRaises(asyncio.TimeoutError):
            await client.relax()
        self.assertFalse(client.enabled)

    async def test_relax_without_maintenance_never_calls_servo(self):
        hal = object.__new__(RadxaHal)
        hal.servo = SimpleNamespace(snapshot_servos=lambda: {'bus': 'shared'}, servo_torque=AsyncMock())
        hal._robot_motion = SimpleNamespace(inhibit=lambda: None, relax=AsyncMock())
        result = await hal.relax()
        hal._robot_motion.relax.assert_awaited_once()
        hal.servo.servo_torque.assert_not_awaited()
        self.assertTrue(result['pending'])

    async def test_relax_uses_existing_maintenance_lease(self):
        hal = object.__new__(RadxaHal)
        hal.servo = SimpleNamespace(snapshot_servos=lambda: {'bus': 'taken'}, servo_torque=AsyncMock())
        hal._robot_motion = SimpleNamespace(inhibit=lambda: None, relax=AsyncMock())
        await hal.relax()
        hal.servo.servo_torque.assert_awaited_once_with(False)
        hal._robot_motion.relax.assert_not_awaited()
