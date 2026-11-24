import asyncio
import json
import unittest
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from zeluxd.robotd_motion import RobotdMotion
from zeluxd.hal.radxa import RadxaHal
from zeluxd.modules.pad import Module as Pad
from zeluxd.hub import Hub


class MotionTests(unittest.IsolatedAsyncioTestCase):
    async def test_pad_explicit_enable_resets_estop_only_after_acceptance(self):
        pad = object.__new__(Pad)
        pad.config = SimpleNamespace(mode='radxa')
        pad._mode = 'drive'
        pad.ctx = SimpleNamespace(hub=SimpleNamespace(estop={'state': 'pending'}))
        pad.hal = SimpleNamespace(drive=AsyncMock(side_effect=RuntimeError('missing policy')))
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._wake = asyncio.Event()
        pad.log_event = lambda *a, **k: None
        with self.assertRaises(Exception):
            await pad._op_drive({'on': True})
        self.assertFalse(pad._armed)
        self.assertEqual(pad.ctx.hub.estop['state'], 'pending')
        pad.hal.drive = AsyncMock(return_value={'accepted': True})
        await pad._op_drive({'on': True})
        self.assertTrue(pad._armed)
        self.assertEqual(pad.ctx.hub.estop['state'], 'ready')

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

    async def test_stale_input_sends_zero_and_disarms(self):
        pad = object.__new__(Pad)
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
        self.assertFalse(pad._armed)
        self.assertEqual(pad._target, (0, 0, 0))

    async def test_emergency_cancels_inflight_preflight(self):
        client = RobotdMotion('/test')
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

    async def test_sticks_cannot_arm_real_robot(self):
        pad = object.__new__(Pad)
        pad.config = SimpleNamespace(mode='radxa')
        pad._seq = -1
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._axes = dict(lx=0, ly=0, rx=0, ry=0)
        pad._armed = False
        pad._note = ''
        pad._wake = asyncio.Event()
        result = pad._op_sticks({'seq': 1, 'ly': -1})
        self.assertFalse(result['accepted'])
        self.assertFalse(pad._armed)
        self.assertEqual(pad._target, (0, 0, 0))

    async def test_releasing_stick_stops_without_revoking_drive(self):
        pad = object.__new__(Pad)
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._wake = asyncio.Event()
        pad._armed = True
        pad._target = (.2, 0, 0)
        pad._send_speed = AsyncMock()
        await pad._op_stop()
        self.assertTrue(pad._armed)
        self.assertEqual(pad._target, (0, 0, 0))
        pad._send_speed.assert_awaited_once_with(0, 0, 0)

    async def test_pad_failure_clears_queued_motion(self):
        pad = object.__new__(Pad)
        pad.hal = SimpleNamespace(move=AsyncMock(side_effect=RuntimeError('missing policy')))
        pad._limits = {'vx': .45, 'wz': 1.2}
        pad._wake = asyncio.Event()
        pad._armed = True
        pad._target = pad._applied = (.3, 0, 0)
        pad.log_event = lambda *a, **k: None
        await pad._send_speed(.3, 0, 0)
        self.assertFalse(pad._armed)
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

    async def test_enable_clears_old_twist_and_maps_velocity(self):
        client = RobotdMotion('/test')
        client.call = AsyncMock(side_effect=[{'active': False}, {'healthy': True, 'imu': {'ready': True}},
                                            {'accepted': True}, {'accepted': True}, {'accepted': True}])
        await client.drive(True)
        await client.move(.1, -.2, .3)
        self.assertEqual([c.args[0] for c in client.call.await_args_list],
                         ['robot.servoSession', 'robot.health', 'robot.stop', 'robot.enable', 'robot.move'])
        self.assertEqual(client.call.await_args.args[1], {'vx': .1, 'vy': -.2, 'vyaw': .3})

    async def test_failure_and_emergency_disarm(self):
        client = RobotdMotion('/test')
        client.enabled = True
        client.call = AsyncMock(side_effect=asyncio.TimeoutError())
        with self.assertRaises(asyncio.TimeoutError):
            await client.move(.1, 0, 0)
        self.assertFalse(client.enabled)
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
