"""Bounded local robotd RPC. No serial access and no motiond fallback."""
import asyncio
import json
import math


MIN_DRIVE_API = 48
DRIVE_CONFIRM_TIMEOUT_S = 1.5
PARK_CONFIRM_TIMEOUT_S = 5.0
DRIVE_POLL_INTERVAL_S = 0.05
REST_POLICIES = frozenset({"walk", "stand", "sit"})


class RobotdRefused(RuntimeError):
    """A valid negative reply is not a broken driver socket."""


class RobotdMethodNotFound(RuntimeError):
    """The connected robotd does not implement this method for this configuration."""


class RobotdMotion:
    def __init__(self, path):
        self.path = str(path)
        self.enabled = False
        self._epoch = 0
        self._control_lock = asyncio.Lock()
        self._drive_reader = None
        self._drive_writer = None
        self._stand_id = None
        self._drive_rpc_lock = asyncio.Lock()
        self._rpc_id = 0

    async def _exchange(self, reader, writer, method, params=None):
        self._rpc_id += 1
        request_id = self._rpc_id
        writer.write((json.dumps({'jsonrpc': '2.0', 'id': request_id, 'method': method,
                                  'params': params or {}}, allow_nan=False) + '\n').encode())
        await writer.drain()
        while True:
            line = await reader.readline()
            if not line:
                raise RuntimeError('robotd disconnected')
            message = json.loads(line)
            if not isinstance(message, dict):
                raise RuntimeError('invalid robotd response')
            if message.get('id') != request_id:
                continue
            if message.get('error'):
                error = message['error']
                if isinstance(error, dict) and error.get('code') == -32601:
                    raise RobotdMethodNotFound(str(error.get('message') or method))
                raise RuntimeError(str(error))
            result = message.get('result')
            if not isinstance(result, dict):
                raise RuntimeError('missing robotd result')
            if result.get('accepted') is False:
                raise RobotdRefused(result.get('reason') or 'robotd refused request')
            if method in ('robot.stop', 'robot.park', 'robot.enable', 'robot.move', 'robot.mouth', 'robot.relax',
                          'robot.driverSession', 'robot.do') and result.get('accepted') is not True:
                raise RuntimeError('robotd did not acknowledge control request')
            return result

    async def _call_once(self, method, params=None):
        async with asyncio.timeout(1.0):
            reader, writer = await asyncio.open_unix_connection(self.path, limit=65536)
            try:
                return await self._exchange(reader, writer, method, params)
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass

    async def read_health(self):
        """Poll telemetry on its own socket even while the driving lease is active."""
        return await self._call_once('robot.health')

    async def loaded_skills(self):
        policies, catalog = await asyncio.gather(
            self._call_once('robot.policies'), self._call_once('robot.skills'))
        if policies.get('enabled') is not True:
            return set()
        # catalog.skills is editable configuration, and may include missing files.
        skills, built_in = policies.get('skills', []), catalog.get('built_in', [])
        if not isinstance(skills, list) or not isinstance(built_in, list):
            raise ValueError('主控动作清单格式无效')
        return set(skills) | set(built_in)

    async def call(self, method, params=None, *, before_send=None):
        epoch = self._epoch
        writer = self._drive_writer
        async def exchange_session():
            async with self._drive_rpc_lock:
                if method in ('robot.move', 'robot.stop', 'robot.mouth') and epoch != self._epoch:
                    raise RuntimeError('运动请求已被新的控制操作取代')
                if method == 'robot.mouth' and self._drive_writer is not writer:
                    raise RuntimeError('嘴部请求的驾驶连接已被替换')
                if self._drive_reader is None or self._drive_writer is None:
                    raise RuntimeError('robotd driver session disconnected')
                if before_send:
                    if epoch != self._epoch or writer is not self._drive_writer or not self.enabled:
                        raise RobotdRefused('驾驶会话已变化，本次动作已取消')
                    before_send()
                try:
                    return await self._exchange(self._drive_reader, self._drive_writer, method, params)
                except RobotdRefused:
                    # An unavailable action must not release the live walking driver.
                    if method != 'robot.do':
                        await self._close_driver_session()
                    raise
                except asyncio.CancelledError:
                    # A missed velocity acknowledgement is not a disconnected socket.
                    # The next serialized RPC skips late responses using request IDs.
                    # Never replay a stale velocity or reacquire a driver lease here.
                    if method not in ('robot.move', 'robot.stop', 'robot.mouth', 'robot.do'):
                        await self._close_driver_session()
                    raise
                except BaseException:
                    await self._close_driver_session()
                    raise
        if writer is not None:
            return await asyncio.wait_for(exchange_session(), 1.0)
        if method == 'robot.mouth':
            raise RuntimeError('嘴部控制需要现有的驾驶连接')
        if before_send:
            raise RobotdRefused('驾驶连接已失效')
        return await self._call_once(method, params)

    async def _begin_driver_session(self):
        if self._drive_writer is not None:
            await self.call('robot.driverSession', {'on': True})
            return
        reader, writer = await asyncio.wait_for(
            asyncio.open_unix_connection(self.path, limit=65536), 1.0)
        self._drive_reader, self._drive_writer = reader, writer
        try:
            async with self._drive_rpc_lock:
                hello = await asyncio.wait_for(
                    self._exchange(reader, writer, 'hello', {'api_version': MIN_DRIVE_API}), 1.0)
                api = hello.get('api_version')
                if type(api) is not int or api < MIN_DRIVE_API:
                    raise RuntimeError(f'驾驶和停车需要 robotd API {MIN_DRIVE_API} 或更高版本'
                                       f'（当前 {api}），请升级主控运行包')
                result = await asyncio.wait_for(
                    self._exchange(reader, writer, 'robot.driverSession', {'on': True}), 1.0)
            if result.get('accepted') is not True:
                raise RuntimeError('robotd refused driver session')
        except BaseException:
            await self._close_driver_session()
            raise

    async def _close_driver_session(self):
        reader, writer = self._drive_reader, self._drive_writer
        self._drive_reader = self._drive_writer = None
        self._stand_id = None
        self.enabled = False
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except (OSError, AttributeError):
                pass

    async def drive(self, on, *, stand_request_id=None):
        # Invalidate an in-flight enable before waiting for the serialized RPC path.  This
        # makes an exit/relax request a barrier: an older enable cannot re-arm after it.
        self.inhibit()
        epoch = self._epoch
        async with self._control_lock:
            if epoch != self._epoch:
                raise RuntimeError('驾驶请求已被更新的控制操作取代')
            return await self._drive(on, epoch, stand_request_id)

    async def init(self, *, ground_recovery=False):
        """Request a stand on this robotd. Older peers only offer the HOME command."""
        epoch = self._epoch
        async with self._control_lock:
            if self.enabled or epoch != self._epoch:
                raise RuntimeError('Exit driving before robot.init')
            if not ground_recovery:
                if self._stand_id is not None:
                    raise RuntimeError('请先结束当前起身会话')
                result = await self.call('robot.init')
                if result.get('accepted') is not True:
                    raise RuntimeError(result.get('reason') or 'robotd did not accept init request')
                return {**result, 'legacy_home': True}
            if self._drive_writer is None:
                self._drive_reader, self._drive_writer = await asyncio.wait_for(
                    asyncio.open_unix_connection(self.path, limit=65536), 1.0)
            keep = False
            try:
                async with asyncio.timeout(1.0), self._drive_rpc_lock:
                    if epoch != self._epoch:
                        raise RuntimeError('起身请求已取消')
                    try:
                        recovery = await self._exchange(self._drive_reader, self._drive_writer, 'robot.standUp')
                    except RobotdMethodNotFound:
                        # Only a peer that explicitly lacks recovery can receive the legacy command.
                        if epoch != self._epoch:
                            raise RuntimeError('起身请求已取消')
                        result = await self._exchange(self._drive_reader, self._drive_writer, 'robot.init')
                        if result.get('accepted') is not True:
                            raise RuntimeError(result.get('reason') or 'robotd did not accept init request')
                        return {**result, 'legacy_home': True}
                if epoch != self._epoch:
                    raise RuntimeError('起身请求已取消')
                if type(recovery.get('request_id')) is not int or recovery['request_id'] <= 0:
                    raise RuntimeError('主控未返回有效的起身请求编号')
                # Robotd grants the stand to this peer. EOF cancels it, including in standby.
                self._stand_id = recovery['request_id']
                keep = True
                return {'accepted': True, 'ground_recovery': recovery}
            finally:
                if not keep:
                    await self._close_driver_session()

    async def cancel_stand(self):
        async with self._control_lock:
            if self._stand_id is not None:
                await self._close_driver_session()

    async def skill(self, name, *, before_send=None):
        """Trigger a loaded network on the existing driver, without implicit enable."""
        if name not in ('sit_toggle', 'ground_pick', 'roulade', 'kick_left', 'kick_right'):
            raise ValueError('unsupported robot skill')
        epoch = self._epoch
        async with self._control_lock:
            if epoch != self._epoch or not self.enabled or self._drive_writer is None:
                raise RuntimeError('请先初始化并点击开始走；动作不会自动启用策略')
            kwargs = {'before_send': before_send} if before_send else {}
            result = await self.call('robot.do', {'skill': name}, **kwargs)
            if result.get('accepted') is not True:
                raise RuntimeError(result.get('reason') or 'robotd 未确认动作请求')
            return result

    async def _drive(self, on, epoch, stand_request_id=None):
        self.enabled = False
        if on:
            try:
                session = await self.call('robot.servoSession', {'action': 'status'})
                if session.get('active') is not False:
                    raise RuntimeError('请先退出舵机调试，不能在维护会话中驾驶')
                health = await self.call('robot.health')
                if health.get('healthy') is not True or (health.get('imu') or {}).get('ready') is not True:
                    raise RuntimeError('暂不能驾驶：' + (health.get('reason') or 'IMU 或控制系统未就绪'))
                recovery = (health.get('execution') or {}).get('ground_recovery')
                if (stand_request_id is not None or self._stand_id is not None
                        or (isinstance(recovery, dict) and recovery.get('phase') != 'idle')):
                    age = (health.get('control_loop') or {}).get('last_tick_age_ms')
                    if (not isinstance(recovery, dict) or recovery.get('phase') != 'standing'
                            or recovery.get('walk_ready') is not True or type(age) not in (int, float)
                            or not 0 <= age <= 100 or type(recovery.get('request_id')) is not int
                            or recovery['request_id'] <= 0):
                        raise RuntimeError('请等待主控确认本次起身已站稳，再点开始走')
                    if (type(stand_request_id) is not int or stand_request_id != self._stand_id
                            or stand_request_id != recovery['request_id'] or self._drive_writer is None):
                        raise RuntimeError('起身请求已更新，请重新确认站姿')
                # Robotd binds this lease to this socket peer; retain one connection through
                # control, including failures after the lease is granted.
                await self._begin_driver_session()
                if epoch != self._epoch:
                    raise RuntimeError('驾驶请求已被新的控制操作取代')
                await self.call('robot.mouth', {'open': 0.0})
                await self.call('robot.stop')
                if epoch != self._epoch:
                    raise RuntimeError('驾驶请求已被急停取消，请重新确认')
            except BaseException:
                if self._stand_id is None:
                    await self._close_driver_session()
                raise
        else:
            try:
                current = await self.call('robot.health')
                execution = current.get('execution')
                if not isinstance(execution, dict) or execution.get('profile') not in ('hd1910-walk-v2', 'hd1910-skills-v1'):
                    raise RuntimeError('当前 robotd 没有提供 HD1910 walk-v2 停车能力，请检查运行配置')
                if self._drive_writer is None:
                    if execution.get('policy_enabled') is False and execution.get('state') != 'parking':
                        return self._policy_stopped_result(execution)
                    raise RuntimeError('网页驾驶控制连接已断开，不能安全执行退出；请重新连接后使用卸力')
                await self.call('robot.stop')
                if epoch != self._epoch:
                    raise RuntimeError('退出驾驶请求已被更新的安全操作取代')
                await self.call('robot.park')
                health = await self._wait_execution(False, epoch, parking=True)
                self.enabled = False
                await self.call('robot.driverSession', {'on': False})
            finally:
                # Failure/timeout must also retire ownership; Robotd's EOF barrier disables
                # trial policy, without relying on another successful request on this socket.
                await self._close_driver_session()
            return self._policy_stopped_result(health['execution'])
        if epoch != self._epoch:
            raise RuntimeError('驾驶请求已被急停取消，请重新确认')
        try:
            enable = {'on': bool(on)}
            if stand_request_id is not None:
                enable['stand_request_id'] = stand_request_id
            result = await self.call('robot.enable', enable)
            if result.get('accepted') is not True:
                raise RuntimeError('robotd did not confirm enable request')
            if epoch != self._epoch:
                raise RuntimeError('驾驶请求已被急停取消')
            health = await self._wait_execution(True, epoch)
            if epoch != self._epoch:
                raise RuntimeError('驾驶请求已被急停取消')
        except BaseException:
            if on:
                # An accepted enable followed by a failed confirmation must not leave an
                # unobserved policy running. The control lock prevents a newer enable racing
                # this cleanup; Robotd also disables trial policy on owner EOF.
                if self._drive_writer is not None:
                    try:
                        await self.call('robot.stop')
                        await self.call('robot.enable', {'on': False})
                    except (Exception, asyncio.CancelledError):
                        pass
                await self._close_driver_session()
            raise
        self.enabled = True
        self._stand_id = None
        return {**result, 'execution': health['execution'],
                'note': 'robotd 已确认策略启用'}

    @staticmethod
    def _policy_stopped_result(execution):
        warning = ('策略已关闭；仍存在执行故障：' + str(execution['fault'])
                   if execution.get('fault') else None)
        note = {'holding': '行走策略已关闭，关节处于保持状态',
                'limp': '行走策略已关闭，主控报告已卸力'}.get(execution.get('state'), '行走策略已关闭')
        return {'accepted': True, 'execution': execution, 'warning': warning, 'note': warning or note}

    async def _wait_execution(self, expected, epoch, *, parking=False):
        last = None
        async def poll():
            nonlocal last
            while True:
                if epoch != self._epoch:
                    raise RuntimeError('驾驶请求已被急停取消')
                last = await self.call('robot.health')
                execution = last.get('execution')
                if not isinstance(execution, dict):
                    raise RuntimeError('robotd 健康响应缺少策略执行状态，不能确认驾驶状态')
                # Shutdown confirmation is distinct from readiness to start again.
                # Retain the fault in the response; never erase it to claim healthy.
                if expected and execution.get('fault'):
                    raise RuntimeError('robotd 策略执行故障：' + str(execution['fault']))
                if execution.get('policy_enabled') is expected and not (
                    parking and execution.get('state') == 'parking'
                ):
                    if expected:
                        loop = last.get('control_loop') or {}
                        age = loop.get('last_tick_age_ms')
                        if (last.get('healthy') is not True
                                or (last.get('imu') or {}).get('ready') is not True
                                or type(age) not in (int, float)
                                or not math.isfinite(age) or not 0 <= age <= 100
                                or execution.get('state') != 'policy'
                                or (execution.get('driver') or {}).get('armed') is not True):
                            raise RuntimeError('策略已启用但新鲜执行反馈未确认就绪，禁止驾驶')
                    return last
                await asyncio.sleep(DRIVE_POLL_INTERVAL_S)

        try:
            return await asyncio.wait_for(poll(), PARK_CONFIRM_TIMEOUT_S if parking else DRIVE_CONFIRM_TIMEOUT_S)
        except asyncio.TimeoutError as exc:
            state = (last or {}).get('execution')
            actual = state.get('policy_enabled') if isinstance(state, dict) else 'unknown'
            raise RuntimeError(
                f'等待 robotd 确认策略{"启用" if expected else "关闭"}超时（当前={actual}）'
            ) from exc

    async def held_mouth(self, opening, stand_id):
        """Never claim a driver, issue a stop or tear down a stand for speech."""
        if type(opening) not in (int, float) or not 0 <= opening <= 0.60:
            raise ValueError('invalid held mouth opening')
        if self._control_lock.locked() or self.enabled or self._stand_id != stand_id:
            raise RobotdRefused('保持姿态已变更')
        epoch = self._epoch
        async with self._control_lock:
            writer = self._drive_writer
            if epoch != self._epoch or self.enabled or self._stand_id != stand_id:
                raise RobotdRefused('保持姿态已变更')
            if stand_id is None and writer is None:
                # A normal parked HOME has no owner. robotd still enforces
                # the driver/maintenance gates and expires this one-shot.
                await self._call_once('robot.mouth', {'open': opening})
                return
            if type(stand_id) is not int or stand_id <= 0 or writer is None:
                raise RobotdRefused('起身连接已变更')
            async with self._drive_rpc_lock:
                if epoch != self._epoch or writer is not self._drive_writer or self.enabled:
                    raise RobotdRefused('起身连接已变更')
                await self._exchange(self._drive_reader, writer, 'robot.mouth', {'open': opening})

    async def mouth(self, opening):
        if type(opening) not in (int, float) or not math.isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError('invalid mouth opening')
        if not self.enabled or self._drive_writer is None:
            if opening == 0:
                return  # An inactive socket cannot own an opening; next enable resets it.
            raise RuntimeError('请先点击开始走，才能用扳机张嘴')
        writer, epoch = self._drive_writer, self._epoch
        try:
            await self.call('robot.mouth', {'open': opening})
        except (asyncio.TimeoutError, asyncio.CancelledError):
            # A close can be the last frame before the web owner leaves. Do not
            # leave an unconfirmed open intent driving on an orphaned socket.
            if opening == 0 and writer is self._drive_writer and epoch == self._epoch:
                await self._close_driver_session()
            raise

    async def move(self, vx, vy, wz):
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (vx, vy, wz)):
            raise ValueError('invalid velocity')
        if not any((vx, vy, wz)):
            await self.call('robot.stop')
            return
        if not self.enabled:
            raise RuntimeError('请先点击“启用驾驶”；摇杆不会自动启动机器人')
        epoch = self._epoch
        try:
            await self.call('robot.move', {'vx': vx, 'vy': vy, 'vyaw': wz})
        except (asyncio.TimeoutError, asyncio.CancelledError):
            # Keep this driver's identity on a single missed acknowledgement.
            # Fresh input may retry on the same connection; EOF still disarms below.
            raise
        except BaseException:
            if epoch == self._epoch:
                self.enabled = False
            raise

    async def relax(self):
        self.inhibit()
        async with self._control_lock:
            try:
                result = await self.call('robot.relax')
            finally:
                await self._close_driver_session()
        if result.get('accepted') is not True:
            raise RuntimeError('robotd did not confirm relax request')
        return result

    async def relax_barrier(self):
        """Retire the driver's socket first; Robotd applies its OFF as a safety override."""
        await self.close()

    async def close(self):
        """Retire driving on shutdown without issuing an unsolicited torque transition."""
        self.inhibit()
        async with self._control_lock:
            await self._close_driver_session()

    def inhibit(self):
        self._epoch += 1
        self.enabled = False
