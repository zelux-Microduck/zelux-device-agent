"""手柄模块（页面"手柄"）：实体手柄 + 网页虚拟手柄，谁在动听谁的。

为什么这么写：

* **不让摇杆直接 await 硬件**。sticks 是 20–30 Hz 的流式命令，如果每条都去等 `hal.move()`，
  页面一抖就堆积、hub 的模块锁还会互相顶成 busy。所以 sticks 只更新"目标速度 + 时间戳"，
  由 50 Hz 的 `_speed_loop` 统一出口。顺带把"心跳失联停车"做进同一条环路，只有一个刹车点。
* **无 evdev 依赖**。直接 `os.open` + `struct` 解析 `js_event` / `input_event`，
  镜像里少一个 pip 包，也少一类"库版本不对"的故障。
* **断连 1.5 s 才置 connected:false**。因为无线手柄会瞬断再重连，
  立刻翻成断开会让页面反复闪；这 1.5 s 是"允许它自己回来"的窗口，期间速度已经归零。
* **急停只有一条路**。Start 键不自己卸力，走 `hub.relax()`，与顶栏按钮、空格键同源。
"""
from __future__ import annotations

import asyncio
import math
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path

from ..errors import ZeluxError, denied, hardware
from ..robotd_motion import REST_POLICIES
from .base import BaseModule

# ---------- 手感参数（前端要一模一样地画，所以是常量） ----------
DEADZONE = 0.08
EXPO = 1.6
DISCONNECT_S = 1.5     # 掉线多久算真断
HEARTBEAT_S = 0.45     # 多久没收到 sticks 就自动停车
SPEED_HZ = 50.0
SPEECH_MOUTH_PERIOD_S = 0.040


def _speech_target(level, previous):
    # Below ~15% the calibrated jaw is still near the closed position.
    # Keep pauses silent, but make quiet syllables visible too.
    if not 0.015 <= level <= 1:
        return 0.0
    target = round((0.20 + 1.6 * level) * 20) / 20
    return min(0.60, previous + 0.25, target)

# ---------- 速度上限：默认值与硬上限（args.limit 只能在中间调，不能突破硬上限） ----------
# Match robotd's hd1910-walk-v2 command contract, including saved legacy limits.
LIMIT_VX = HARD_VX = 0.4
LIMIT_WZ = HARD_WZ = 1.0
HARD_VY = 0.3

# ---------- 动作槽位（与 train 模块一致） ----------
SLOTS = ("walk", "sitstand", "ground_pick", "kick_left", "kick_right", "roulade", "stand")
# 非槽位的"系统动作"，也允许绑键
SYSTEM_ACTIONS = ("sit_toggle", "estop", "servo_restart", "gait_toggle", "none")

DEFAULT_BINDINGS = {
    "a": "ground_pick",
    "x": "roulade",
    "lb": "kick_left",
    "rb": "kick_right",
    "dpad_down": "sit_toggle",
    "dpad_up": "gait_toggle",
    "dpad_right": "servo_restart",
    "start": "estop",
}

# Linux joydev 的按键编号（xpad / ds4 / switch pro 都是这套 HID 顺序）
JS_BUTTONS = {
    0: "a", 1: "b", 2: "x", 3: "y", 4: "lb", 5: "rb",
    6: "select", 7: "start", 8: "guide", 9: "l3", 10: "r3",
    11: "dpad_up", 12: "dpad_down", 13: "dpad_left", 14: "dpad_right",
}
JS_AXES = {0: "lx", 1: "ly", 2: "rx", 3: "ry"}
JS_HAT = {6: "x", 7: "y"}

# evdev 编码
EV_KEY, EV_ABS = 0x01, 0x03
BTN_MAP = {
    0x130: "a", 0x131: "b", 0x133: "y", 0x134: "x",
    0x136: "lb", 0x137: "rb", 0x13A: "select", 0x13B: "start",
    0x13C: "guide", 0x13D: "l3", 0x13E: "r3",
    0x220: "dpad_up", 0x221: "dpad_down", 0x222: "dpad_left", 0x223: "dpad_right",
}
ABS_MAP = {0x00: "lx", 0x01: "ly", 0x03: "rx", 0x04: "ry", 0x10: "hat_x", 0x11: "hat_y"}

# 内核 struct js_event 是 8 字节：time(u32) / value(s16) / type(u8) / number(u8)。
# 头文件里那个额外的 __s32 value 是 union，和 s16 的 value 共用同一块内存，
# 所以"时间/值/类型/编号"四个字段到 value(i32) 的写法是 12 字节——按 12 解析会整体错位。
JS_EVENT = struct.Struct("<IhBB")
TAP_HOLD_S = 3.0                            # 十字上长按 3 s 切走路/轮滑


@dataclass
class VoiceForward:
    speed: float
    until: float
    finished: asyncio.Future
    sent: bool = False
    writing: asyncio.Task | None = None


class Module(BaseModule):
    name = "pad"
    _manual_revision = 0
    _voice_forward: VoiceForward | None = None
    _speech_since: float | None = None
    _speech_next = 0.0

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        st = self.load_store()
        self._bindings: dict[str, str] = {**DEFAULT_BINDINGS,
                                          **(st.get("bindings") or {})}
        lim = st.get("limits") or {}
        self._limits = {"vx": self._lim(lim.get("vx"), LIMIT_VX, HARD_VX),
                        "wz": self._lim(lim.get("wz"), LIMIT_WZ, HARD_WZ)}
        self._mode = st.get("mode") or "drive"        # drive / walk / action
        self._gait = st.get("gait") or "walk"          # walk / wheel
        self._preferred: str | None = st.get("device")

        # 设备与读取
        self._device: dict | None = None               # {path, name, kind}
        self._reader: asyncio.Task | None = None
        self._candidates: list[dict] = []
        self._lost_at = 0.0
        self._connected = False
        self._source: str | None = None                # device / virtual
        self._virtual_at = 0.0                         # 虚拟手柄最后一次输入（它不该冒充"实体已连接"）

        # 输入状态（state() 只读这几个字段，不做 I/O）
        self._axes = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}
        self._mouth_target = self._mouth_sent = 0.0
        self._mouth_lock = asyncio.Lock()
        self._held_epoch = None
        self._held_since = 0.0
        self._held_open = 0.0
        self._last_speech_log = None
        self._stand_reset = None
        self._hat = {"x": 0, "y": 0}
        self._pressed: set[str] = set()
        self._virtual_keys: dict[str, str | None] = {}
        self._seq = -1
        self._dropped = 0
        self._watch = True

        # 速度意图
        self._target = (0.0, 0.0, 0.0)
        self._applied = (0.0, 0.0, 0.0)
        self._dirty = False
        self._moving = False
        self._last_sticks = 0.0
        self._armed = False
        self._drive_state = "off"
        self._drive_owner: str | None = None
        self._drive_generation = 0
        self._retired_drive_lease = None
        self._last_policy_exit_lease = None
        self._wake = asyncio.Event()

        # 长按计时
        self._hold: dict | None = None
        self._hold_task: asyncio.Task | None = None
        self._last_estop = 0.0
        self._note = ""

    # ------------------------------------------------------------------ 生命周期
    async def start(self) -> None:
        self.spawn(self._monitor_loop())
        self.spawn(self._speed_loop())
        if self.config.mode in ("linux", "radxa"):
            self.spawn(self._held_speech_loop())
        self.log.info("手柄模块就绪（绑定 %d 键，虚拟手柄随时可用）", len(self._bindings))

    async def stop(self) -> None:
        self.cancel_voice_input("手柄服务已停止")
        self._cancel_skill_holds()
        if self._hold_task:
            self._hold_task.cancel()
            self._hold_task = None
        await super().stop()
        await self._close_device()
        self._armed = False
        self._mouth_target = 0.0
        await self._send_speed(0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ 状态
    def state(self) -> dict:
        hold = None
        if self._hold:
            hold = {"key": self._hold["key"],
                    "elapsed_s": round(time.monotonic() - self._hold["since"], 2),
                    "need_s": TAP_HOLD_S}
        age = (time.monotonic() - self._last_sticks) if self._last_sticks else None
        virtual = (time.monotonic() - self._virtual_at) < 5.0 if self._virtual_at else False
        return {"pad": {
            "connected": self._connected,
            "name": (self._device or {}).get("name"),
            "battery": None,          # joydev/evdev 都没有电量，别编
            "source": self._source,
            "virtual": virtual,
            "mode": self._mode,
            "gait": self._gait,
            "armed": self._armed,
            "drive_state": self._drive_state,
            "control_state": "owned" if self._drive_owner else "unowned",
            "input_enabled": self._armed,
            "drive_owner": "web" if self._drive_owner else ("device" if self._source == "device" else None),
            "drive_generation": self._drive_generation if self._drive_owner else None,
            "bindings": dict(self._bindings),
            "axes": {k: round(v, 3) for k, v in self._axes.items()},
            "hat": dict(self._hat),
            "buttons": sorted(self._pressed),
            "hold": hold,
            "seq": self._seq,
            "dropped": self._dropped,
            "sticks_age_ms": round(age * 1000) if age is not None else None,
            "heartbeat_ms": int(HEARTBEAT_S * 1000),
            "limits": {"vx": self._limits["vx"], "wz": self._limits["wz"]},
            "speed": {"vx": round(self._applied[0], 3), "vy": round(self._applied[1], 3),
                      "wz": round(self._applied[2], 3)},
            "deadzone": DEADZONE,
            "expo": EXPO,
            "candidates": self._candidates,
            "path": (self._device or {}).get("path"),
            "hint": self._hint(virtual),
            "note": self._note,
        }}

    def _hint(self, virtual: bool) -> str:
        if not self._connected and not virtual:
            return "插上 USB 手柄，或直接打开网页虚拟手柄拖摇杆"
        if not self._armed:
            return self._note or "网页 Start / 站起来初始化，确认站稳后点开始走；急停请点顶栏卸力"
        if not self._moving:
            return "摇杆回中了，鸭子站着不动；0.45 秒没指令会自动停车"
        return "推摇杆走，松手即停；急停请点顶栏卸力"

    # ------------------------------------------------------------------ 命令
    async def cmd(self, op: str, args: dict) -> dict:
        if op == "sticks":
            return self._op_sticks(args)          # 纯内存操作，绝不 await
        if op == "key":
            return await self._op_key(args)
        if op == "init":
            return await self._op_init(args)
        if op == "watch":
            self._watch = bool(args.get("on", True))
            return {"watching": self._watch}
        if op == "scan":
            return await self._op_scan(args)
        if op == "pair":
            return await self._op_pair(args)
        if op == "forget":
            return await self._op_forget()
        if op == "bind":
            return self._op_bind(args)
        if op == "drive":
            return await self._op_drive(args)
        if op == "control":
            return await self._op_drive(args, ownership_only=True)
        if op == "policy":
            return await self._op_drive(args, policy_only=True)
        if op == "stop":
            return await self._op_stop(args)
        if op == "mode":
            return self._op_mode(args)
        if op == "start":
            return await self._op_drive({**args, "on": True})
        if op == "skill":
            return await self._op_skill(args)
        raise denied(f"手柄页没有 {op} 这个操作")

    # ---------------- 摇杆 ----------------
    def _op_sticks(self, args: dict) -> dict:
        if self.config.mode in ("radxa", "linux") and (
                type(args.get("lease_generation")) is not int
                or not self._drive_owner
                or args.get("_client_session") != self._drive_owner
                or args.get("lease_generation") != self._drive_generation):
            return {"accepted": False, "reason": "虚拟手柄控制权已失效，请重新点开始走"}
        if self.config.mode in ("radxa", "linux") and self._armed and self._source == "device":
            return {"accepted": False, "reason": "实体手柄正在驾驶，请显式启用网页驾驶后接管"}
        seq = args.get("seq")
        if isinstance(seq, float) and seq.is_integer():    # JS 偶尔会把 3 传成 3.0，别为这个拒了
            seq = int(seq)
        if not isinstance(seq, int) or isinstance(seq, bool):
            raise denied("摇杆指令必须带 seq（递增序号），否则丢包时会把旧位置当新位置")
        if seq <= self._seq:
            # 乱序/重放的包：直接丢，别让鸭子的脚来回抽
            self._dropped += 1
            return {"accepted": False, "dropped": True, "seq": self._seq}

        triggers = (args.get("lt", 0.0), args.get("rt", 0.0))
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in triggers):
            raise denied("扳机 lt、rt 必须是 0 到 1 的数值")
        self._seq = seq
        if self.config.mode in ("radxa", "linux") and not self._armed:
            # Consume its sequence so an early frame cannot be replayed after handoff.
            return {"accepted": False, "reason": self._note or "请先启动策略", "seq": seq}
        self._source = "virtual"
        self._virtual_at = time.monotonic()
        self._lost_at = 0.0
        if "mode" in args:
            self._mode = str(args["mode"]) if str(args["mode"]) in ("drive", "walk", "action") else self._mode

        # 页面可以按当天场地收紧限速；但只能往小调，硬上限不给破
        lim = args.get("limit")
        if isinstance(lim, dict):
            self._limits["vx"] = self._lim(lim.get("vx"), self._limits["vx"], HARD_VX)
            self._limits["wz"] = self._lim(lim.get("wz"), self._limits["wz"], HARD_WZ)
            self._save()

        # Each packet is a complete input frame, never a patch to old movement.
        lx, ly = self._clamp1(args.get("lx", 0)), self._clamp1(args.get("ly", 0))
        rx, ry = self._clamp1(args.get("rx", 0)), self._clamp1(args.get("ry", 0))
        self._axes.update({"lx": lx, "ly": ly, "rx": rx, "ry": ry})
        now = time.monotonic()
        if self._speech_since is None or not self._last_sticks or now - self._last_sticks > HEARTBEAT_S:
            self._speech_since = now
        self._last_sticks = now
        self._armed = True
        self._mouth_target = max(triggers)
        if self._mouth_target:
            self.cancel_voice_input("手柄扳机已接管")

        # Linux 摇杆往上推是负值，映射成"往前开是正 vx"
        vx = -self._shape(ly) * self._limits["vx"]
        vy = -self._shape(lx) * min(self._limits["vx"], HARD_VY)
        wz = -self._shape(rx) * self._limits["wz"]
        self._set_target(vx, vy, wz)
        vx, vy, wz = self._target
        return {"accepted": True, "seq": seq,
                "speed": {"vx": round(vx, 3), "vy": round(vy, 3), "wz": round(wz, 3)}}

    def _set_target(self, vx: float, vy: float, wz: float) -> None:
        self._target = (self._cap(vx, self._limits["vx"], HARD_VX),
                        self._cap(vy, self._limits["vx"], HARD_VY),
                        self._cap(wz, self._limits["wz"], HARD_WZ))
        if any(self._target):
            self.cancel_voice_input("手柄已接管")
        self._dirty = True
        self._wake.set()

    def voice_control_stamp(self):
        if not self._armed or self._drive_state != "ready":
            raise denied("请先站稳并启用驾驶")
        if any(self._target) or self._pressed or self._mouth_target:
            raise denied("手柄正在操控，请先松开摇杆、扳机和按键")
        return self._drive_generation, self._manual_revision

    def cancel_voice_input(self, reason, *, status="denied"):
        self._manual_revision += 1
        window = self._voice_forward
        if window:
            self._voice_forward = None
            if window.writing and window.writing is not asyncio.current_task():
                window.writing.cancel()
            if not window.finished.done():
                window.finished.set_result(ZeluxError(reason, status))
            self._wake.set()

    async def voice_forward(self, speed, seconds):
        self.voice_control_stamp()
        if self._voice_forward:
            raise denied("已有语音前进正在执行")
        window = VoiceForward(min(speed, self._limits["vx"]), time.monotonic() + seconds,
                              asyncio.get_running_loop().create_future())
        self._voice_forward = window
        self._wake.set()
        try:
            error = await asyncio.wait_for(window.finished, seconds + 1)
            if error:
                raise error
        finally:
            if self._voice_forward is window:
                self.cancel_voice_input("语音前进已取消")

    async def _op_drive(self, args: dict, *, ownership_only=False, policy_only=False) -> dict:
        on = args.get("on", True)
        if type(on) is not bool:
            raise denied("驾驶开关必须是 true 或 false")
        owner = args.get("_client_session")
        generation = args.get("lease_generation")
        standing = self._drive_state == "stand"
        if standing and on and not policy_only:
            if self._drive_owner != owner:
                raise denied("另一页面持有起身请求")
            if ownership_only:
                return {"armed": False, "drive_state": "owned", "lease_generation": self._drive_generation}
            policy_only, generation = True, self._drive_generation
        if ownership_only and on:
            if not isinstance(owner, str) or not owner:
                raise denied("遥控必须来自有效的网页会话")
            if self._drive_owner and self._drive_owner != owner and args.get("force") is not True:
                raise denied("另一个页面正在遥控；请显式确认接管")
        if policy_only and (
                type(generation) is not int or not self._drive_owner
                or owner != self._drive_owner or generation != self._drive_generation):
            raise denied("当前页面没有策略控制权，请先接管遥控")
        if not on:
            retired_exit = (type(generation) is int and bool(owner)
                            and (self._drive_owner is None or (
                                self._drive_owner == owner and self._drive_state in ("fault", "exiting")))
                            and getattr(self, "_retired_drive_lease", None) == (owner, generation))
            if (self.config.mode in ("radxa", "linux") and self._drive_owner is None
                    and self._drive_state == "off" and type(generation) is int
                    and generation + 1 == self._drive_generation
                    and getattr(self, "_last_policy_exit_lease", None) == (owner, generation)):
                # Repeating the last completed exit is read-only, never a new stop.
                return {"armed": False, "drive_state": "off", "already_off": True}
            if (self.config.mode in ("radxa", "linux") or ownership_only or policy_only) and not retired_exit and (
                    type(generation) is not int or not self._drive_owner
                    or owner != self._drive_owner or generation != self._drive_generation):
                if ownership_only:
                    return {"released": False, "drive_state": "off", "policy_changed": False,
                            "note": "当前页面已无控制权；未操作其他驾驶者"}
                raise denied("该页面已不持有驾驶控制权；不会停止或覆盖当前驾驶者")
            # Revocation forbids motion, but the same peer may still confirm shutdown.
            # This authority is discarded as soon as any newer lease is installed.
            if not policy_only:
                self._clear_virtual_keys(owner)
                self._retired_drive_lease = (owner, generation)
                self._drive_owner = owner
                self._drive_generation += 1
            exiting_generation = self._drive_generation
            self._cancel_skill_holds()
            # Retain identity until exit completes: cancellation during the initial stop
            # must still let WebSocket disconnect cleanup find and retire this owner.
            self._drive_state = "exiting"
            self.cancel_voice_input("驾驶已退出")
            self._armed = False
            self._mouth_target = 0.0
            self._set_target(0.0, 0.0, 0.0)
            self._applied = (0.0, 0.0, 0.0)
            if standing:
                await self.hal.cancel_stand()
            else:
                await self._send_speed(0.0, 0.0, 0.0)
            if self._drive_generation != exiting_generation:
                raise denied("退出驾驶请求已被更新的控制会话取代")
            if self.config.mode in ("radxa", "linux") and not ownership_only and not standing:
                self._drive_state = "exiting"
                try:
                    result = await self.hal.drive(False)
                except Exception as exc:
                    if self._drive_generation != exiting_generation:
                        raise denied("退出驾驶请求已被更新的控制会话取代") from exc
                    self._drive_state = "fault"
                    self._note = f"停止策略未确认：{exc}"
                    raise denied(self._note) from exc
            else:
                result = {"accepted": True}
            if self._drive_generation != exiting_generation:
                raise denied("退出驾驶请求已被更新的控制会话取代")
            if not policy_only:
                self._drive_owner = None
            if not ownership_only and not policy_only:
                self._last_policy_exit_lease = (owner, generation)
            self._drive_state = "owned" if policy_only else "off"
            self._note = ("已释放网页控制权并请求停车；未关闭策略" if ownership_only else
                          "策略关闭已确认；网页控制权保留" if policy_only else
                          "已退出驾驶；策略关闭已确认")
            if standing:
                self._note = "已结束本次起身会话"
            if result.get("warning"):
                self._note = str(result["warning"])
            self.log_event(self._note, cat="pad")
            return {"armed": False, "drive_state": self._drive_state,
                    "policy_changed": not ownership_only,
                    "lease_generation": self._drive_generation if policy_only else None,
                    "speed": {"vx": 0.0, "vy": 0.0, "wz": 0.0}, **result}
        if self.config.mode in ("radxa", "linux"):
            if not isinstance(owner, str) or not owner:
                raise denied("驾驶控制必须来自一个有效的网页会话")
            # Revoke old authority and clear its pending target before installing a new generation.
            if not policy_only:
                self.inhibit("正在接管网页遥控")
                self._drive_generation += 1
                self._drive_owner = owner
                self._retired_drive_lease = None
            enabling_generation = self._drive_generation
            if not policy_only:
                self._seq = -1
            self._armed = False
            self._mouth_target = 0.0
            self._set_target(0.0, 0.0, 0.0)
            await self._send_speed(0.0, 0.0, 0.0)
            if self._drive_generation != enabling_generation or self._drive_owner != owner:
                raise denied("驾驶请求已被更新的控制会话取代")
            if ownership_only:
                self._drive_state = "owned"
                self._note = "网页控制权已接管；未启用策略"
                return {"armed": False, "drive_state": "owned", "policy_changed": False,
                        "lease_generation": self._drive_generation}
            self._drive_state = "enabling"
            try:
                if "stand_request_id" in args:
                    result = await self.hal.drive(True, stand_request_id=args["stand_request_id"])
                else:
                    result = await self.hal.drive(True)
            except Exception as exc:
                if self._drive_generation != enabling_generation or self._drive_owner != owner:
                    raise denied("驾驶请求已被更新的控制会话取代") from exc
                self._drive_state = "fault"
                if policy_only:
                    self._drive_state = "stand" if standing else "owned"
                    self._note = f"无法启用策略：{exc}"
                else:
                    self.inhibit(f"无法启用驾驶：{exc}")
                raise denied(self._note) from exc
            if self._drive_generation != enabling_generation or self._drive_owner != owner:
                raise denied("驾驶请求已被更新的控制会话取代")
            self.ctx.hub.estop = {"state": "ready", "why": "已显式重新启用驾驶"}
            self._drive_state = "ready"
        else:
            result = {"accepted": True}
            self._drive_state = "ready"
            if ownership_only:
                if not isinstance(owner, str) or not owner:
                    raise denied("遥控必须来自有效的网页会话")
                self._drive_generation += 1
                self._drive_owner = owner
                self._armed = False
                self._drive_state = "owned"
                self._mouth_target = 0.0
                self._set_target(0.0, 0.0, 0.0)
                return {"armed": False, "drive_state": "owned", "policy_changed": False,
                        "lease_generation": self._drive_generation}
        self._armed = True
        self._last_sticks = time.monotonic()
        self._speech_since = self._last_sticks
        self._source = "virtual"
        self._note = "已进入驾驶"
        self.log_event("进入驾驶模式：推摇杆走", cat="pad")
        return {"armed": True, "mode": self._mode, "drive_state": self._drive_state,
                "lease_generation": self._drive_generation if self._drive_owner else None,
                **result}

    async def _op_stop(self, args: dict) -> dict:
        """Zero velocity only; retain page ownership and policy state."""
        if self.config.mode in ("radxa", "linux") and (
                type(args.get("lease_generation")) is not int
                or not self._drive_owner
                or args.get("_client_session") != self._drive_owner
                or args.get("lease_generation") != self._drive_generation):
            raise denied("该页面已不持有驾驶控制权；不会停止其他驾驶者")
        self.cancel_voice_input("手柄已要求停车")
        self._set_target(0.0, 0.0, 0.0)
        self._applied = (0.0, 0.0, 0.0)
        await self._send_speed(0.0, 0.0, 0.0)
        return {"stop_requested": True, "policy_changed": False,
                "note": "已请求速度归零；未关闭策略、未释放控制权。急停请点顶栏卸力"}

    async def disconnect_session(self, owner: str) -> None:
        self._clear_virtual_keys(owner)
        if owner != self._drive_owner:
            return
        await self._op_drive({"on": False, "_client_session": owner,
                              "lease_generation": self._drive_generation}, ownership_only=True)

    def _op_mode(self, args: dict) -> dict:
        mode = str(args.get("mode") or "")
        if mode not in ("drive", "walk", "action"):
            raise denied("模式只有三种：drive（摇杆开车）/ walk（走路策略）/ action（动作触发）")
        self._mode = mode
        self._save()
        self.log_event(f"手柄模式：{mode}", cat="pad")
        return {"mode": mode}

    def inhibit(self, reason="已停止驾驶，请显式重新启用") -> None:
        """Clear all queued intent before an emergency or failed request."""
        self.cancel_voice_input(reason)
        self._cancel_skill_holds()
        self._clear_virtual_keys()
        if self._drive_owner:
            # Preserve exit-only authority, never permission to send new velocity.
            if self._drive_state != "exiting":
                self._retired_drive_lease = (self._drive_owner, self._drive_generation)
        self._drive_generation += 1
        self._drive_owner = None
        self._armed = False
        self._drive_state = "inhibited"
        self._stand_reset = self._held_epoch = None
        self._mouth_target = 0.0
        self._moving = False
        self._applied = (0.0, 0.0, 0.0)
        self._set_target(0.0, 0.0, 0.0)
        self._note = reason

    async def _op_skill(self, args: dict) -> dict:
        name = str(args.get("name") or "").strip()
        self._check_skill_owner(args)
        return await self._request_slot(name, "pad.skill")

    def _check_skill_owner(self, args: dict) -> None:
        if self.config.mode in ("radxa", "linux") and (
                not self._drive_owner or args.get("_client_session") != self._drive_owner
                or type(args.get("lease_generation")) is not int
                or args.get("lease_generation") != self._drive_generation):
            raise denied("动作需要当前网页控制权；请先点开始走")

    # ---------------- 绑定 ----------------
    def _op_bind(self, args: dict) -> dict:
        button = str(args.get("button") or "").strip().lower()
        slot = str(args.get("slot") or "none").strip().lower()
        known = set(JS_BUTTONS.values()) | {"dpad_up"}
        if button not in known:
            raise denied(f"没有 {button} 这个键，可绑：{'、'.join(sorted(known))}")
        if slot and slot not in SLOTS and slot not in SYSTEM_ACTIONS:
            raise denied(f"没有 {slot} 这个槽位，可绑：{'、'.join(SLOTS + SYSTEM_ACTIONS)}")
        if self.config.mode in ("radxa", "linux") and slot in ("walk", "stand"):
            raise denied("行走使用开始走按钮，站姿初始化使用 Start；不能绑定训练用 stand 模型")
        if not slot or slot == "none":
            # Keep the override: removing it resurrects the default at reload.
            self._bindings[button] = "none"
        else:
            self._bindings[button] = slot
        self._save()
        self.log_event(f"键位：{button} → {slot or '（空）'}", cat="pad")
        return {"button": button, "slot": slot or None, "bindings": dict(self._bindings)}

    # ---------------- 设备 ----------------
    async def _op_scan(self, args: dict) -> dict:
        self._candidates = self._scan(include_events=bool(args.get("all", True)))
        names = [c["name"] for c in self._candidates]
        if not names:
            self.log_event("没找到手柄设备（/dev/input 里没有 js*）", level="warning", cat="pad")
        return {"devices": self._candidates, "found": len(self._candidates)}

    async def _op_pair(self, args: dict) -> dict:
        """配对向导：真正配对（蓝牙）在系统层做，这里负责"选中 + 打开 + 报名字"。"""
        pick = args.get("path") or args.get("pick")
        cands = self._scan(include_events=bool(args.get("all", True)))
        self._candidates = cands
        if pick:
            chosen = next((c for c in cands if c["path"] == pick or c["name"] == pick), None)
            if not chosen:
                chosen = {"path": str(pick), "name": Path(str(pick)).name, "kind": "js"
                          if "js" in Path(str(pick)).name else "event"}
        else:
            chosen = cands[0] if cands else None
        if not chosen:
            raise hardware("没插手柄。无线手柄请先用系统蓝牙配好（设置 → 蓝牙），再回来点扫描")
        self._preferred = chosen["path"]
        self._save()
        await self._open_device(chosen)
        steps = [
            "1. 无线手柄：先进『设置 → 蓝牙』配对，名字出现在系统里才算连上",
            "2. 有线手柄：插上 USB，等 1 秒，点『扫描』",
            "3. 在列表里点你的手柄，看到绿色『已连接』再离开本页",
            "4. 去下面的按键绑定，把 A/X/LB/RB 指到动作槽",
        ]
        self.log_event(f"已选手柄：{chosen['name']}（{chosen['path']}）", cat="pad")
        return {"device": chosen, "steps": steps, "devices": cands}

    async def _op_forget(self) -> dict:
        await self._close_device()
        self._preferred = None
        self._connected = False
        self._source = None
        self._axes = {k: 0.0 for k in self._axes}
        self._save()
        self.log_event("已忘记这台手柄，下次扫描重新选", cat="pad")
        return {"forgotten": True}

    # ---------------- 按键 ----------------
    async def _op_init(self, args) -> dict:
        """Virtual Start requests standing. Only the controller can confirm it."""
        owner = args.get('_client_session')
        if not isinstance(owner, str) or not owner:
            raise denied('起身必须来自有效的网页会话')
        if self._armed or (self._drive_owner and self._drive_owner != owner):
            raise denied('请先停下并释放网页控制权，再初始化站姿')
        generation = self._drive_generation
        previous_stop = self.ctx.hub.estop
        try:
            result = await self.hal.robot_init(ground_recovery=args.get('ground_recovery') is True)
        except Exception as exc:
            raise hardware(f'站姿请求失败：{exc}') from exc
        if result.get('accepted') is not True:
            raise denied(result.get('reason') or 'robotd did not accept init request')
        if result.get('ground_recovery'):
            if self._drive_generation != generation:
                await self.hal.cancel_stand()
                raise denied('起身请求已取消')
            if not self._drive_owner:
                self._drive_generation += 1
                self._drive_owner = owner
                self._retired_drive_lease = None
                self._seq = -1
            self._drive_state = 'stand'
            self._stand_reset = (result['ground_recovery'].get('request_id'), previous_stop)
            result = {**result, 'lease_generation': self._drive_generation}
        self._note = ('起身请求已接受，等待主控反馈' if result.get('ground_recovery')
                      else '已请求关节回中，请人工确认机身直立')
        self.log_event(self._note, cat='pad')
        return {**result, 'init_requested': True, 'drive_enabled': False}

    async def _op_key(self, args: dict) -> dict:
        """网页虚拟键盘。down 不传就是"点一下"，传了就按下去/抬起来。"""
        key = str(args.get("key") or "").strip().lower()
        if key not in set(JS_BUTTONS.values()):
            raise denied(f"没有 {key} 这个键")
        down = args.get("down")
        if down is not None and type(down) is not bool:
            raise denied("按键 down 必须是 true 或 false")
        owner = args.get("_client_session")
        virtual_keys = self._virtual_keys
        if key in virtual_keys and virtual_keys[key] != owner:
            raise denied("该按键由另一个网页会话持有")
        if down is False:
            if key in virtual_keys:
                virtual_keys.pop(key, None)
                await self._release(key)
            return {"key": key, "down": False}
        if self._bindings.get(key) in SLOTS + ("sit_toggle",):
            self._check_skill_owner(args)
        if key in self._pressed and key not in virtual_keys:
            raise denied("该按键由实体手柄持有")
        self._source = "virtual"
        self._virtual_at = time.monotonic()
        virtual_keys[key] = owner
        try:
            await self._press(key)
            if down is None:
                await asyncio.sleep(0.06)
                virtual_keys.pop(key, None)
                await self._release(key)
                return {"key": key, "tapped": True}
        except BaseException:
            virtual_keys.pop(key, None)
            await self._release(key)
            raise
        return {"key": key, "down": bool(down)}

    def _clear_virtual_keys(self, owner=None) -> None:
        """Retire held virtual keys and long holds when their controller goes away."""
        keys = getattr(self, "_virtual_keys", {})
        for key, held_owner in list(keys.items()):
            if owner is not None and held_owner != owner:
                continue
            keys.pop(key, None)
            self._pressed.discard(key)
            task = getattr(self, "_skill_holds", {}).pop(key, None)
            if task:
                task.cancel()
            if self._hold and self._hold.get("key") == key:
                if self._hold_task:
                    self._hold_task.cancel()
                    self._hold_task = None
                self._hold = None

    async def _press(self, key: str) -> None:
        if key in self._pressed:
            return
        self.cancel_voice_input("手柄按键已接管")
        self._pressed.add(key)
        action = self._bindings.get(key)
        if not action or action == "none":
            return
        if action == "estop":
            await self._estop()
        elif action == "servo_restart":
            await self._restart_servos()
        elif action == "gait_toggle":
            self._hold = {"key": key, "since": time.monotonic()}
            self._hold_task = asyncio.create_task(self._hold_gaits(key))
        elif action == "sit_toggle":
            await self._sit_toggle()
        else:
            await self._request_slot(action, f"pad.key.{key}")
            if action == "roulade" and self.config.mode in ("radxa", "linux"):
                self._start_skill_hold(key)

    def _start_skill_hold(self, key: str) -> None:
        """Refresh a chaining action only while its original live key is held."""
        holds = getattr(self, "_skill_holds", None)
        if holds is None:
            self._skill_holds = holds = {}
        generation = self._drive_generation

        async def refresh():
            try:
                while True:
                    await asyncio.sleep(0.1)
                    if (not self._armed or self._drive_state != "ready"
                            or generation != self._drive_generation or key not in self._pressed
                            or self._bindings.get(key) != "roulade"):
                        return
                    if key in self._virtual_keys and (
                            self._virtual_keys[key] != self._drive_owner
                            or time.monotonic() - self._virtual_at > HEARTBEAT_S):
                        return
                    if key not in self._virtual_keys and self._device is None:
                        return
                    await self._request_slot("roulade", "pad.hold")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._note = f"连续动作已停止续发：{exc}"
                self.log_event(self._note, level="warning", cat="pad")
            finally:
                if holds.get(key) is asyncio.current_task():
                    holds.pop(key, None)

        holds[key] = asyncio.create_task(refresh())

    def _cancel_skill_holds(self) -> None:
        holds = getattr(self, "_skill_holds", {})
        for task in list(holds.values()):
            task.cancel()
        holds.clear()

    async def _release(self, key: str) -> None:
        self._pressed.discard(key)
        task = getattr(self, "_skill_holds", {}).pop(key, None)
        if task:
            task.cancel()
        if self._hold and self._hold["key"] == key:
            if self._hold_task:
                self._hold_task.cancel()
                self._hold_task = None
            self._hold = None

    async def _hold_gaits(self, key: str) -> None:
        """十字上长按 3 s：走路 ↔ 轮滑。短按什么都不做，防误触。"""
        try:
            await asyncio.sleep(TAP_HOLD_S)
        except asyncio.CancelledError:
            return
        if key not in self._pressed:
            return
        if self.config.mode in ("radxa", "linux"):
            # A local label is not a robotd mode acknowledgement. Do not claim a
            # switch when the verified walking chain has no confirmed roller path.
            self._hold = None
            self._note = "未切换步态：当前网页链路尚未提供经确认的轮滑模式切换"
            self.log_event(self._note, level="warning", cat="pad")
            return
        self._gait = "wheel" if self._gait == "walk" else "walk"
        self._hold = None
        self._save()
        text = "轮滑（足底轮子滑行）" if self._gait == "wheel" else "走路（步态）"
        self.log_event(f"步态切到{text}", cat="pad")
        self.emit("pad.gait", {"gait": self._gait})
        self._note = f"步态：{text}"

    # ---------------- 系统动作 ----------------
    async def _estop(self) -> None:
        self._last_estop = time.time()
        self._set_target(0.0, 0.0, 0.0)
        self._applied = (0.0, 0.0, 0.0)
        self._armed = False
        self.log_event("手柄急停：全部卸力", level="warning", cat="pad")
        await self.ctx.hub.relax()     # 与顶栏红键、空格键同一条路

    async def _restart_servos(self) -> None:
        """十字右：舵机重新上电初始化。会先卸力再接管，鸭子会软一下，人得扶着。"""
        self.log_event("重启舵机总线…", level="warning", cat="pad")
        try:
            await self.hal.servo_release()
            await asyncio.sleep(0.08)
            await self.hal.servo_take()
            await self.hal.servo_torque(True)
        except Exception as exc:
            self.log_event(f"重启舵机失败：{exc}", level="error", cat="pad")
            raise hardware(f"重启舵机失败：{exc}") from exc
        self.log_event("舵机已重新初始化，保持住了；请重新让鸭子站好", cat="pad")

    async def _sit_toggle(self) -> None:
        if self.config.mode in ("radxa", "linux"):
            await self._request_slot("sitstand", "pad.sit_toggle")
            return
        going_sit = self.ctx.hub.posture != "sitting"
        try:
            await self.hal.pose("sit" if going_sit else "stand")
        except Exception as exc:
            raise hardware(f"换姿势失败：{exc}") from exc
        self.log_event("坐下" if going_sit else "站起来", cat="pad")

    async def _request_slot(self, slot: str, source: str) -> dict:
        self.cancel_voice_input("手柄已请求动作")
        if slot == "sit_toggle":
            slot = "sitstand"
        if slot not in SLOTS:
            raise denied(f"没有 {slot} 这个动作槽；可用的：{'、'.join(SLOTS)}")
        if self.config.mode in ("radxa", "linux"):
            if not self._armed or self._drive_state != "ready":
                raise denied("请先初始化并点击开始走，再触发动作")
            if slot in ("walk", "stand"):
                raise denied("行走请点开始走；站姿初始化请按 Start，不能作为一次性动作触发")
            name = "sit_toggle" if slot == "sitstand" else slot
            try:
                result = await self.hal.robot_skill(name)
            except Exception as exc:
                raise hardware(f"动作 {name} 未接受：{exc}") from exc
            if result.get("accepted") is not True:
                raise denied(result.get("reason") or "robotd 未确认动作请求")
            if source != "pad.hold":
                self.emit("pad.slot", {"slot": slot, "source": source, "accepted": True})
                self.log_event(f"robotd 已接受动作：{name}（不代表动作完成）", cat="pad")
            return {**result, "requested": slot, "source": source}
        # 轮滑模式仍用 walk 槽，靠 gait 区分，motiond 侧选不同权重
        posture = self.ctx.hub.posture
        if posture in ("limp", "absent", "homing") and self.config.mode != "sim":
            raise denied("鸭子现在是软的或者在校 0 位，先让它站好（舵机页 → 站姿）再触发动作")
        train = self.ctx.hub.modules.get("train")
        hook = getattr(train, "request_slot", None)
        if hook:
            info = hook(slot, source=source)
        else:
            info = {"slot": slot}
        self.emit("pad.slot", {"slot": slot, "source": source, "gait": self._gait})
        self.log_event(f"触发动作：{slot}", cat="pad")
        return {"requested": slot, "source": source, "gait": self._gait, **info}

    # ------------------------------------------------------------------ 速度环路
    async def _speed_loop(self) -> None:
        """唯一的刹车点：脏了就发速度；心跳超时就发零。"""
        period = 1.0 / SPEED_HZ
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=period)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()
            now = time.monotonic()

            if self._armed and self._last_sticks and now - self._last_sticks > HEARTBEAT_S:
                self.cancel_voice_input("手柄心跳已中断")
                # 心跳失联停车：页面卡死、WiFi 掉线、手指滑出浏览器都靠这一条兜住
                self._set_target(0.0, 0.0, 0.0)
                self._mouth_target = 0.0
                self._applied = (0.0, 0.0, 0.0)
                self._moving = False          # 必须落回去，否则下一轮又进这个分支，空转饿死事件循环
                self._last_sticks = 0.0  # Clear stale-input marker, not ownership or policy authority.
                generation = self._drive_generation
                await self._send_speed(0.0, 0.0, 0.0)
                if generation != self._drive_generation:
                    continue
                self.log_event("摇杆 0.45 秒没心跳了，自动停车", level="warning", cat="pad")
                self._note = "心跳失联自动停车"
                self._dirty = False
                continue

            if self._voice_forward and (not self._armed or self._drive_state != "ready"):
                self.cancel_voice_input("驾驶已退出")
            if not self._dirty and not self._armed:
                continue
            self._dirty = False
            vx, vy, wz = self._target
            window = self._voice_forward
            ending = window is not None and now >= window.until
            if window and not ending:
                vx = min(window.speed, self._limits["vx"])
            if not self._armed:
                vx = vy = wz = 0.0
            self._applied = (vx, vy, wz)
            self._moving = any(abs(v) > 1e-4 for v in self._applied)
            if window:
                # If a manual input arrives while robotd's RPC lock is occupied,
                # discard this queued write before the manual frame gets its turn.
                window.writing = asyncio.create_task(self._send_speed(vx, vy, wz))
                try:
                    await window.writing
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling() or self._voice_forward is window:
                        raise
                finally:
                    window.writing = None
                if self._voice_forward is not window:
                    continue
                if ending:
                    error = None if window.sent else ZeluxError("未确认前进指令送达", "unknown")
                    self._voice_forward = None
                    if not window.finished.done():
                        window.finished.set_result(error)
                else:
                    window.sent = True
            else:
                await self._send_speed(vx, vy, wz)

    async def _send_speed(self, vx: float, vy: float, wz: float) -> None:
        generation = self._drive_generation
        try:
            await asyncio.wait_for(self.hal.move(vx, vy, wz), timeout=0.2)
        except asyncio.TimeoutError:
            if generation != self._drive_generation:
                return
            self._speed_send_failed("速度指令超时；未确认送达，等待新的摇杆输入或退出驾驶")
            self.log_event("速度指令超时（实时层没响应）", level="warning", cat="pad")
        except Exception as exc:
            if generation != self._drive_generation:
                return
            self._speed_send_failed(f"速度指令失败：{exc}；可退出驾驶，断线或拒绝后需重新启用")
            self.log_event(f"速度指令失败：{exc}", level="error", cat="pad")
        if generation == self._drive_generation:
            await self._flush_mouth()

    async def _held_speech_loop(self):
        # No dependency on pad.sticks, a browser, or the velocity loop. robotd
        # expires the overlay even if this task or the Agent disappears.
        while True:
            await asyncio.sleep(SPEECH_MOUTH_PERIOD_S)
            try:
                await self._held_speech_tick()
            except Exception as exc:
                self._held_epoch = None
                self.log.warning("保持姿态时口型跟随已停止：%s", exc)

    def _held_context(self):
        if self._armed or self._drive_state not in ("off", "owned", "stand") or self._pressed:
            return None
        hub = self.ctx.hub
        robot = hub.modules.get("robot")
        feedback = robot.state()["robot"] if robot else {}
        frame = feedback.get("state") or {}
        execution = frame.get("execution") or {}
        safety = frame.get("safety") or {}
        if ((feedback.get("telemetry") or {}).get("fresh") is not True
                or execution.get("state") != "holding" or execution.get("policy_enabled") is not False
                or execution.get("healthy") is not True or execution.get("fault")
                or (execution.get("driver") or {}).get("armed") is not True
                or safety.get("fallen") is not False or safety.get("limp") is not False):
            return None
        recovery = execution.get("ground_recovery") or {}
        stand_id = None
        if self._drive_state == "stand":
            stand_id = recovery.get("request_id")
            if (type(stand_id) is not int or stand_id <= 0 or recovery.get("phase") != "standing"
                    or recovery.get("walk_ready") is not True or frame.get("policy") not in ("walk", "held")):
                return None
            # Only a new explicit Start followed by confirmed standing can
            # clear a previous stop. Never clear an intervening emergency.
            if self._stand_reset:
                requested, stop = self._stand_reset
                if requested != stand_id or hub.estop is not stop:
                    return None
                self._stand_reset = None
                if stop.get("state") in ("confirmed", "pending"):
                    hub.estop = {"state": "ready", "why": "主控已确认本次起身完成"}
        elif recovery.get("phase") != "idle" or frame.get("policy") != "held":
            return None
        if hub.estop.get("state") != "ready":
            return None
        return self._drive_generation, stand_id

    async def _held_speech_tick(self):
        epoch = self._held_context()
        if epoch != self._held_epoch:
            self._held_epoch = epoch
            self._held_since = time.monotonic()
            self._held_open = 0.0
        if epoch is None:
            return
        meter = getattr(self.ctx.hub.audio, "speech_level", None)
        level = meter(self._held_since) if meter else 0
        opening = _speech_target(level, self._held_open)
        if not opening and not self._held_open:
            return
        async with asyncio.timeout(0.12):
            await self.hal.held_mouth(opening, epoch[1])
        if opening:
            self._log_speech("holding", opening)
        self._held_open = opening

    def _log_speech(self, mode, opening):
        now = time.monotonic()
        if self._last_speech_log is None or now - self._last_speech_log > 1.0:
            self.log.info("voice.mouth accepted mode=%s open=%.2f", mode, opening)
        self._last_speech_log = now

    def _speech_opening(self, now: float) -> float:
        # Only observe local caches. Speech must never acquire a driver, refresh
        # its heartbeat, or count as manual input during a spoken action cue.
        if (self._speech_since is None or not self._drive_owner or self._drive_state != "ready"
                or self._mouth_sent is None or self.ctx.hub.estop.get("state") != "ready"):
            return 0.0
        hub = self.ctx.hub
        meter = getattr(getattr(hub, "audio", None), "speech_level", None)
        if not meter:
            return 0.0
        level = meter(self._speech_since)
        if not 0.015 <= level <= 1:
            return 0.0
        robot = hub.modules.get("robot")
        feedback = robot.state()["robot"] if robot else {}
        frame = feedback.get("state") or {}
        execution = frame.get("execution") or {}
        if ((feedback.get("telemetry") or {}).get("fresh") is not True
                or not isinstance(frame.get("policy"), str) or frame["policy"] not in REST_POLICIES
                or not isinstance(execution, dict)
                or execution.get("state") != "policy" or execution.get("policy_enabled") is not True
                or execution.get("fault") or self._pressed):
            return 0.0
        if now < self._speech_next:
            return self._mouth_sent
        return _speech_target(level, self._mouth_sent)

    async def _flush_mouth(self) -> None:
        if self._mouth_target == self._mouth_sent == 0 and self._speech_since is None:
            return
        async with self._mouth_lock:
            now = time.monotonic()
            if (not self._armed or self._source != "virtual" or not self._last_sticks
                    or now - self._last_sticks > HEARTBEAT_S):
                self._mouth_target = 0.0
                self._speech_since = None
            try:
                opening = self._mouth_target or self._speech_opening(now)
            except Exception:
                # An optional observer must never take down the driving loop.
                self._speech_since = None
                opening = 0.0
                self.log.warning("语音口型反馈不可用，已取消跟随", exc_info=True)
            if not opening or self._mouth_target:
                self._speech_next = 0.0
            if opening == self._mouth_sent:
                return
            if opening and not self._mouth_target:
                self._speech_next = now + SPEECH_MOUTH_PERIOD_S
            generation = self._drive_generation
            self._mouth_sent = None  # A missing acknowledgement can still mean it was delivered.
            try:
                async with asyncio.timeout(0.2):
                    await self.hal.drive_mouth(opening)
            except Exception as exc:
                if generation == self._drive_generation:
                    self._mouth_target = 0.0
                    self._speech_since = time.monotonic()
                    self._note = f"嘴部指令未确认，已清除扳机输入：{exc}"
                    self.log_event(self._note, level="warning", cat="pad")
            else:
                self._mouth_sent = opening
                if opening and not self._mouth_target:
                    self._log_speech("driving", opening)

    def _speed_send_failed(self, reason: str) -> None:
        # Transport delivery and page ownership are separate. Drop this intent,
        # not the lease, so its owner can still exit and confirm policy shutdown.
        # Do not replay failed movement while waiting for fresh input. Robotd's
        # deadman remains responsible for clearing any previously delivered speed.
        self.cancel_voice_input(reason, status="unknown")
        self._target = (0.0, 0.0, 0.0)
        self._applied = (0.0, 0.0, 0.0)
        self._mouth_target = 0.0
        self._speech_since = None
        self._moving = False
        self._dirty = False
        self._note = reason

    # ------------------------------------------------------------------ 热插拔
    async def _monitor_loop(self) -> None:
        while True:
            try:
                if self._device is None:
                    await self._auto_open()
                if self._device is None and self._lost_at and self._connected:
                    if time.monotonic() - self._lost_at > DISCONNECT_S:
                        self._mark_lost()
            except asyncio.CancelledError:
                raise
            except Exception:
                self.log.exception("手柄轮询出错")
            await asyncio.sleep(1.2)

    def _mark_lost(self) -> None:
        self._cancel_skill_holds()
        self._connected = False
        self._source = None
        self._axes = {k: 0.0 for k in self._axes}
        self._hat = {"x": 0, "y": 0}
        self._pressed.clear()
        self._set_target(0.0, 0.0, 0.0)
        self._note = "手柄断了，摇杆已回中"
        self.log_event("手柄断连超过 1.5 秒，摇杆已回中并停车", level="warning", cat="pad")

    async def _auto_open(self) -> None:
        cands = self._scan(include_events=False)
        self._candidates = cands or self._candidates
        pick = None
        if self._preferred:
            pick = next((c for c in cands if c["path"] == self._preferred), None)
        if not pick and cands:
            pick = cands[0]
        if pick:
            await self._open_device(pick)

    def _scan(self, include_events: bool = False) -> list[dict]:
        root = Path("/dev/input")
        if not root.exists():
            return []
        out: list[dict] = []
        for p in sorted(root.glob("js*")):
            out.append({"path": str(p), "kind": "js", "name": self._name_of(str(p), True)})
        if include_events:
            skip = ("keyboard", "mouse", "power button", "video bus", "consumer control",
                    "lid switch", "sleep button")
            for p in sorted(root.glob("event*")):
                name = self._name_of(str(p), False)
                if any(s in name.lower() for s in skip):
                    continue
                out.append({"path": str(p), "kind": "event", "name": name})
        return out

    def _name_of(self, path: str, is_js: bool) -> str:
        """用 ioctl 问内核要设备名；拿不到就用文件名（不算错）。"""
        try:
            import fcntl

            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            try:
                req = 0x80806A13 if is_js else 0x81004506   # JSIOCGNAME(128) / EVIOCGNAME(256)
                buf = fcntl.ioctl(fd, req, b"\x00" * (128 if is_js else 256))
                name = buf.split(b"\x00", 1)[0].decode("utf-8", "ignore").strip()
                return name or Path(path).name
            finally:
                os.close(fd)
        except Exception:
            return Path(path).name

    async def _open_device(self, dev: dict) -> None:
        await self._close_device()
        self._device = dev                    # 先登记再起任务：读取任务失败时会用它在 _lost 里认门
        try:
            if dev["kind"] == "js":
                self._reader = asyncio.create_task(self._read_js(dev))
            else:
                self._reader = asyncio.create_task(self._read_event(dev))
        except Exception as exc:
            self._device = None
            raise hardware(f"打不开 {dev['path']}：{exc}（可能没有权限，或设备已被别的进程独占）") from exc
        self._connected = True
        self._source = "device"
        self._lost_at = 0.0
        self._note = ""
        self.log_event(f"手柄已连接：{dev['name']}（{dev['path']}）", cat="pad")

    async def _close_device(self) -> None:
        if self._reader:
            self._reader.cancel()
            self._reader = None
        self._device = None

    async def _read_stream(self, path: str, size: int):
        """读一个字符设备：优先 epoll（add_reader），没有就 10 ms 轮询。产出 bytes 块。"""
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=512)
        use_reader = hasattr(loop, "add_reader") and os.name != "nt"

        def pump() -> None:
            try:
                data = os.read(fd, size * 64)
            except BlockingIOError:
                return
            except OSError:
                q.put_nowait(None)
                return
            if not data:
                q.put_nowait(None)
                return
            if not q.full():
                q.put_nowait(data)

        try:
            if use_reader:
                loop.add_reader(fd, pump)
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item
            else:
                while True:
                    pump()
                    while not q.empty():
                        item = q.get_nowait()
                        if item is None:
                            return
                        yield item
                    await asyncio.sleep(0.01)
        finally:
            if use_reader:
                try:
                    loop.remove_reader(fd)
                except Exception:
                    pass
            try:
                os.close(fd)
            except Exception:
                pass

    async def _read_js(self, dev: dict) -> None:
        buf = b""
        try:
            async for chunk in self._read_stream(dev["path"], JS_EVENT.size):
                buf += chunk
                while len(buf) >= JS_EVENT.size:
                    raw, buf = buf[:JS_EVENT.size], buf[JS_EVENT.size:]
                    _, value, etype, number = JS_EVENT.unpack(raw)
                    await self._on_js_event(etype, number, value)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log_event(f"读手柄失败：{exc}", level="error", cat="pad")
        finally:
            await self._lost(dev)

    async def _on_js_event(self, etype: int, number: int, value: int) -> None:
        kind = etype & 0x7F          # 0x80 位是"初始值"，同样要收，否则上电瞬间的摇杆位置会丢
        if kind == 0x01:
            btn = JS_BUTTONS.get(number)
            if not btn:
                return
            if value:
                await self._press(btn)
            else:
                await self._release(btn)
        elif kind == 0x02:
            if number in JS_AXES:
                axis = JS_AXES[number]
                self._axes[axis] = self._clamp1(value / 32767.0)
                if self._armed and self._source == "device":
                    await self._on_axis_moved()
            elif number in JS_HAT:
                raw = value if abs(value) <= 1 else value / 32767.0
                self._hat[JS_HAT[number]] = int(round(raw))
                await self._on_hat()

    async def _read_event(self, dev: dict) -> None:
        fmt = "<llHHi" if struct.calcsize("<llHHi") == 24 else "<IIHHi"
        ev = struct.Struct(fmt)
        ranges = self._abs_ranges(dev["path"])
        buf = b""
        try:
            async for chunk in self._read_stream(dev["path"], ev.size):
                buf += chunk
                while len(buf) >= ev.size:
                    raw, buf = buf[:ev.size], buf[ev.size:]
                    _, _, etype, code, value = ev.unpack(raw)
                    if etype == EV_KEY:
                        btn = BTN_MAP.get(code)
                        if btn:
                            if value:
                                await self._press(btn)
                            else:
                                await self._release(btn)
                    elif etype == EV_ABS:
                        await self._on_abs(code, value, ranges)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log_event(f"读手柄失败：{exc}", level="error", cat="pad")
        finally:
            await self._lost(dev)

    async def _on_abs(self, code: int, value: int, ranges: dict) -> None:
        key = ABS_MAP.get(code)
        if not key:
            return
        lo, hi = ranges.get(code, (0, 255))
        span = max(1, hi - lo)
        norm = (value - lo) / span * 2.0 - 1.0
        if key.startswith("hat_"):
            self._hat[key[-1]] = int(round(norm))
            await self._on_hat()
        else:
            self._axes[key] = self._clamp1(norm)
            if self._armed and self._source == "device":
                await self._on_axis_moved()

    def _abs_ranges(self, path: str) -> dict:
        """event 设备的轴量程（0–255 / -32767–32767 / 0–4095 都可能），不查就只能瞎猜。"""
        out: dict[int, tuple[int, int]] = {}
        try:
            import fcntl

            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            try:
                for code in (0x00, 0x01, 0x03, 0x04, 0x10, 0x11):
                    try:
                        buf = fcntl.ioctl(fd, 0x80184540 + code, b"\x00" * 24)
                        _, vmin, vmax, *_ = struct.unpack("<iiiiii", buf)
                        if vmax > vmin:
                            out[code] = (vmin, vmax)
                    except Exception:
                        continue
            finally:
                os.close(fd)
        except Exception:
            pass
        return out

    async def _on_axis_moved(self) -> None:
        self._last_sticks = time.monotonic()
        vx = -self._shape(self._axes["ly"]) * self._limits["vx"]
        vy = -self._shape(self._axes["lx"]) * min(self._limits["vx"], HARD_VY)
        wz = -self._shape(self._axes["rx"]) * self._limits["wz"]
        self._set_target(vx, vy, wz)

    async def _on_hat(self) -> None:
        """十字键在 js 里是 hat 轴，翻成按键按下/抬起，好让长按逻辑与数据通路一致。"""
        x, y = self._hat["x"], self._hat["y"]
        want = set()
        if y < 0:
            want.add("dpad_up")
        if y > 0:
            want.add("dpad_down")
        if x < 0:
            want.add("dpad_left")
        if x > 0:
            want.add("dpad_right")
        held = {b for b in self._pressed if b.startswith("dpad_")}
        for b in want - held:
            await self._press(b)
        for b in held - want:
            await self._release(b)

    async def _lost(self, dev: dict) -> None:
        if (self._device or {}).get("path") != dev["path"]:
            return
        self._device = None
        self._reader = None
        self._lost_at = time.monotonic()
        self.log_event(f"手柄读取中断（{dev['path']}），1.5 秒内回来会自动重连", level="warning", cat="pad")

    # ------------------------------------------------------------------ 小工具
    @staticmethod
    def _shape(v: float) -> float:
        """Reduced low-stick sensitivity; keep larger commands softer and predictable."""
        value = Module._clamp1(v)
        magnitude = abs(value)
        if magnitude <= DEADZONE:
            return 0.0
        scaled = (magnitude - DEADZONE) / (1.0 - DEADZONE)
        return math.copysign(min(1.0, scaled) ** EXPO, value)

    @staticmethod
    def _clamp1(v) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(f):
            return 0.0
        return -1.0 if f < -1.0 else 1.0 if f > 1.0 else f

    @staticmethod
    def _cap(v: float, soft: float, hard: float) -> float:
        lim = min(abs(v), soft, hard)
        return math.copysign(lim, v)

    @staticmethod
    def _lim(raw, default: float, hard: float) -> float:
        try:
            v = abs(float(raw))
        except (TypeError, ValueError):
            return default
        if not math.isfinite(v) or v <= 0:
            return default
        return min(v, hard)

    def _save(self) -> None:
        self.save_store({"bindings": self._bindings, "limits": self._limits,
                         "mode": self._mode, "gait": self._gait, "device": self._preferred,
                         "updated": round(time.time(), 1)})
