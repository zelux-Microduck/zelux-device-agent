"""Bounded local robotd RPC. No serial access and no motiond fallback."""
import asyncio
import json
import math


class RobotdMotion:
    def __init__(self, path):
        self.path = str(path)
        self.enabled = False
        self._epoch = 0
        self._control_lock = asyncio.Lock()

    async def call(self, method, params=None):
        async def exchange():
            reader, writer = await asyncio.open_unix_connection(self.path, limit=65536)
            try:
                writer.write((json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': method,
                                          'params': params or {}}, allow_nan=False) + '\n').encode())
                await writer.drain()
                while True:
                    line = await reader.readline()
                    if not line:
                        raise RuntimeError('robotd disconnected')
                    message = json.loads(line)
                    if not isinstance(message, dict):
                        raise RuntimeError('invalid robotd response')
                    if message.get('id') != 1:
                        continue
                    if message.get('error'):
                        raise RuntimeError(str(message['error']))
                    result = message.get('result')
                    if not isinstance(result, dict):
                        raise RuntimeError('missing robotd result')
                    if result.get('accepted') is False:
                        raise RuntimeError(result.get('reason') or 'robotd refused request')
                    if method in ('robot.stop', 'robot.enable', 'robot.move', 'robot.relax') and result.get('accepted') is not True:
                        raise RuntimeError('robotd did not acknowledge control request')
                    return result
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass
        return await asyncio.wait_for(exchange(), 1.0)

    async def drive(self, on):
        epoch = self._epoch
        async with self._control_lock:
            return await self._drive(on, epoch)

    async def _drive(self, on, epoch):
        self.enabled = False
        if on:
            session = await self.call('robot.servoSession', {'action': 'status'})
            if session.get('active') is not False:
                raise RuntimeError('请先退出舵机调试，不能在维护会话中驾驶')
            health = await self.call('robot.health')
            if health.get('healthy') is not True or (health.get('imu') or {}).get('ready') is not True:
                raise RuntimeError('暂不能驾驶：' + (health.get('reason') or 'IMU 或控制系统未就绪'))
            # Clear any previous driver's twist before enabling the policy.
            await self.call('robot.stop')
        else:
            return await self.call('robot.stop')
        if epoch != self._epoch:
            raise RuntimeError('驾驶请求已被急停取消，请重新确认')
        result = await self.call('robot.enable', {'on': bool(on)})
        if result.get('accepted') is not True:
            raise RuntimeError('robotd did not confirm enable request')
        self.enabled = bool(on) and epoch == self._epoch
        if not self.enabled:
            raise RuntimeError('驾驶请求已被急停取消')
        return result

    async def move(self, vx, vy, wz):
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (vx, vy, wz)):
            raise ValueError('invalid velocity')
        if not any((vx, vy, wz)):
            await self.call('robot.stop')
            return
        if not self.enabled:
            raise RuntimeError('请先点击“启用驾驶”；摇杆不会自动启动机器人')
        try:
            await self.call('robot.move', {'vx': vx, 'vy': vy, 'vyaw': wz})
        except BaseException:
            self.enabled = False
            raise

    async def relax(self):
        self.inhibit()
        async with self._control_lock:
            result = await self.call('robot.relax')
        if result.get('accepted') is not True:
            raise RuntimeError('robotd did not confirm relax request')
        return result

    def inhibit(self):
        self._epoch += 1
        self.enabled = False
