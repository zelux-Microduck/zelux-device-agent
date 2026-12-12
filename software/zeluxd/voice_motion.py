"""Confirmed voice commands share the active driver and the existing robot.state stream."""
import asyncio
import time

from .errors import ZeluxError, denied
from .robotd_motion import RobotdRefused


LABELS = {"forward": "前进", "ground_pick": "拾取", "roulade": "翻滚"}
REST_POLICIES = {"walk", "stand", "sit"}


class VoiceMotion:
    def __init__(self, module):
        self.module = module
        self.status = None

    @property
    def pad(self):
        return self.module.ctx.hub.modules["pad"]

    def sample(self):
        robot = self.module.ctx.hub.modules["robot"].state()["robot"]
        frame = robot["state"] or {}
        execution = frame.get("execution") or {}
        if (robot["telemetry"]["fresh"] is not True or type(frame.get("t_ns")) is not int
                or not isinstance(frame.get("policy"), str) or not frame["policy"]
                or execution.get("fault") or execution.get("state") == "fault"):
            raise denied("缺少正常的实时动作反馈")
        return frame["t_ns"], frame["policy"]

    async def prepare(self, action, stamp):
        if action != "forward":
            try:
                loaded = await self.module.hal.loaded_robot_skills()
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                raise denied("无法读取主控当前加载的动作") from exc
            if action not in loaded:
                raise denied(f"当前主控没有加载{LABELS[action]}动作")
        self.idle_sample(action)
        self.check_control(stamp)

    def idle_sample(self, action):
        if action == "forward" and self.module.config.mode == "sim":
            return 0
        stamp, policy = self.sample()
        if policy not in REST_POLICIES:
            raise denied("当前动作尚未结束")
        return stamp

    def check_control(self, stamp):
        if self.module._estop_tripped() or self.pad.voice_control_stamp() != stamp:
            raise denied("驾驶控制已变化，请重新发起动作")

    async def execute(self, action, stamp):
        label = LABELS[action]
        self.check_control(stamp)
        baseline = self.idle_sample(action)
        self.status = {"action": action, "label": label, "phase": "sending"}
        try:
            result = await self._submit(action, stamp, baseline)
        except RobotdRefused as exc:
            result = {"speech": f"主控未接受{label}：{exc}", "data": {"action": action, "status": "denied"}}
        except ZeluxError as exc:
            result = {"speech": exc.message, "data": {"action": action, "status": exc.code}}
        except (TimeoutError, ValueError, RuntimeError, OSError):
            result = {"speech": f"未能确认{label}的执行结果。",
                      "data": {"action": action, "status": "unknown"}}
        finally:
            superseded = self.status.get("stop_requested", False)
            self.status = None
        if superseded:
            result["silent"] = True  # The new stop turn owns the spoken reply.
        return result

    async def _submit(self, action, stamp, baseline):
        if action == "forward":
            self.status["phase"] = "forward"
            await self.pad.voice_forward(.15, .95)
            return {"speech": "前进指令已结束，速度已归零。",
                    "data": {"action": action, "status": "stop_acknowledged"}}

        def before_send():
            nonlocal baseline
            self.check_control(stamp)
            baseline = self.idle_sample(action)

        # One robot.do only. An interrupted reply cannot prove non-delivery.
        receipt = await self.module.hal.robot_skill(action, before_send=before_send)
        if receipt.get("accepted") is False:
            raise denied(receipt.get("reason") or "主控拒绝了动作")
        if receipt.get("accepted") is not True:
            raise RuntimeError("动作接收回执无效")
        self.status["phase"] = "accepted"
        return await self._observe(action, stamp, baseline)

    async def _observe(self, action, stamp, baseline):
        started = False
        begin = time.monotonic()
        last = baseline
        reason = "未观察到动作启动"
        while time.monotonic() - begin < (18 if started else 2):
            try:
                self.check_control(stamp)
                current, policy = self.sample()
            except ZeluxError as exc:
                reason = exc.message
                break
            if current < last:
                reason = "主控反馈时钟已重置"
                break
            if current > last:
                last = current
                if policy == action or policy.startswith(action + ":"):
                    self.status["phase"] = "running"
                    started = True
                    reason = "等待动作结束超时"
                elif started and policy in REST_POLICIES:
                    return {"speech": f"{LABELS[action]}动作已结束。",
                            "data": {"action": action, "status": "completed"}}
                elif policy not in REST_POLICIES:
                    reason = "主控已切换到其他动作"
                    break
            await asyncio.sleep(.025)
        return {"speech": f"{LABELS[action]}请求已接受，{reason}，未确认完成。",
                "data": {"action": action, "status": "unknown"}}
