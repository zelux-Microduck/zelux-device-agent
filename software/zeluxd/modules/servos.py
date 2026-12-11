"""舵机页（`name = "servos"`）：接管会话、寄存器编辑、0 位微调、官方姿势、草稿落盘。

三条产品语义，写在这里是因为页面和后端全靠它们对齐：

1. **接管是"会话"，不是"请求"**：`bus take` 成功后一直保持，离开页面也不交还
   ——交还/卸力会让鸭子当场趴下，摔一次可能就是几百块的腿。只有显式 `release` 才还。
2. **草稿与标定分离**：任何写（0 位、方向、限位）先只进 `state_dir/servos_draft.json`，
   只有 `commit_draft` 才写 `state_dir/servo_calib.json` 并落到舵机 EEPROM。
   这样标定过程中随时能反悔，不会把现场写坏。
3. **撤销只回一步**：草稿里带上一份快照（`prev`），`undo` 回滚并同步写回舵机。

姿势常量直接抄 microduck 场景关键帧，弧度制；刻度换算 `2048 + rad × 4096/2π`。
15 个值顺序与 `hal/base.py` 的 `JOINT_IDS` 严格一致：右腿 10–14、左腿 20–24、头颈 30–34。
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import secrets
import time
from pathlib import Path

from ..errors import ZeluxError, denied, hardware, unsupported
from ..hal.base import JOINT_IDS, JOINT_NAMES
from ..servo_mapping import mirror_leg_id
from ..servo_pose import PoseMove, SPEED as POSE_SPEED
from .base import BaseModule

CENTER = 2048
TICKS_PER_RAD = 4096 / (2 * math.pi)

# 寄存器号（与 hal/radxa_servo.py 的表同源；这里只用到 0 位/方向/限位）
R_OFFSET, R_PHASE, R_MIN, R_MAX = 31, 18, 9, 11

try:  # 单一真源：危险寄存器文案在驱动里，页面文案跟着它走
    from ..hal.radxa_servo import DANGER_TEXT as _DANGER
except Exception:  # pragma: no cover - 只在本机缺依赖时兜底
    _DANGER = {}

DANGER: dict[int, str] = dict(_DANGER) or {
    5: "改 ID 后这颗就再也找不到了，只能单独接上、用新 ID 重新扫",
    6: "改了波特率整条总线立刻失联，得单颗用默认波特率救回来",
    8: "应答级别改成不回复，之后所有读取都会超时",
    9: "限位设反会让关节顶死在机构上，堵转几秒就烫手",
    11: "限位设反会让关节顶死在机构上，堵转几秒就烫手",
    18: "方向反了姿势就是镜像的，两条腿会互相打架",
    19: "关掉卸载保护后堵转不卸力，会烧线圈",
    33: "运行模式不对时，位置指令会变成电机一直转",
}

# 官方姿势（弧度）。顺序同 JOINT_IDS。
POSES: dict[str, dict[int, float]] = {
    "zero": {sid: 0.0 for sid in JOINT_IDS},
    "stand": {20: 0, 21: -0.0873, 22: -0.4579, 23: -0.0049, 24: 0.453,
              30: 0.3491, 31: 0.3491, 32: 0, 33: 0, 34: 0,
              10: 0, 11: 0.0873, 12: 0.4579, 13: 0.0049, 14: -0.453},
    "sit": {20: 0, 21: 0, 22: -0.5236, 23: 1.0472, 24: 0,
            # The simulation keyframe uses 1.6 rad; the head pitch hinge ends at 90 degrees.
            30: 0.5, 31: math.pi / 2, 32: 0, 33: 0, 34: 0,
            10: 0, 11: 0, 12: 0.5236, 13: -1.0472, 14: 0},
    "fold": {20: 0, 21: 0, 22: 1.57, 23: 1.57, 24: 0,
             30: 1, 31: 1, 32: 0, 33: 0, 34: 0,
             10: 0, 11: 0, 12: -1.57, 13: -1.57, 14: 0},
}

def pose_ticks(name: str, directions: dict[int, int] | None = None,
               leg_ids_mirrored: bool = False) -> list[int]:
    """姿势名 → 15 个刻度值。超出 0–4095 的直接夹住（姿势表是理论值，真机有限位）。"""
    rad = POSES.get(name)
    if rad is None:
        raise unsupported(f"没有「{name}」这个姿势，只有 {'/'.join(POSES)}")
    directions = directions or {sid: 1 for sid in JOINT_IDS}
    return [max(0, min(4095, int(round(CENTER + directions[sid] * rad.get(mirror_leg_id(sid, leg_ids_mirrored), 0.0) * TICKS_PER_RAD)))) for sid in JOINT_IDS]


def _load_json(path: Path, default: dict) -> dict:
    try:
        data = json.loads(path.read_text("utf-8"))
        return data if isinstance(data, dict) else default
    except (OSError, ValueError):
        return default


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(path)


def _legacy_center_preflight_failure(record: dict) -> bool:
    """Identify the old driver's two failures that preceded every offset write."""
    if (set(record) != {"status", "results", "target", "error", "ts", "ids", "backup"}
            or type(record["ts"]) not in (float, int) or not 0 < record["ts"] < math.inf
            or type(record["target"]) is not int or record["target"] != CENTER
            or record["status"] != "failed" or record["results"] != {}
            or record.get("error") not in ("invalid STS center preview",
                                           "center offset is at the unrepresentable half-turn boundary")):
        return False
    ids, saved = record.get("ids"), record.get("backup")
    if (not isinstance(ids, list) or not ids or any(type(i) is not int or i not in JOINT_IDS for i in ids)
            or len(ids) != len(set(ids)) or not isinstance(saved, dict) or set(saved) != {str(i) for i in ids}):
        return False
    first_error = None
    for sid in ids:
        sample = saved[str(sid)]
        if not isinstance(sample, dict) or set(sample) != {"torque", "pos", "offset"} or sample["torque"] is not False:
            return False
        pos, offset = sample.get("pos"), sample.get("offset")
        if type(pos) is not int or not 0 <= pos <= 65535 or type(offset) is not int or abs(offset) > 2047:
            return False
        if first_error is None:
            if pos >= 4096:
                first_error = "invalid STS center preview"
            elif (pos + offset) % 4096 == 0:
                first_error = "center offset is at the unrepresentable half-turn boundary"
    return first_error == record["error"]


class Module(BaseModule):
    name = "servos"

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        d = Path(self.config.state_dir)
        self.draft_path = d / "servos_draft.json"
        self.calib_path = d / "servo_calib.json"
        self.center_backup_path = d / "servo_center_backup.json"
        self._draft: dict = _load_json(self.draft_path, {})
        if not self._draft:
            self._draft = {"ts": 0.0, "items": {}, "prev": None, "writes": []}
        self._draft.setdefault("items", {})
        self._draft.setdefault("writes", [])
        self._session: dict | None = None
        self._pose_move: PoseMove | None = None
        self._center_ticket = None
        self._calib: dict = _load_json(self.calib_path, {})
        if self._calib:
            self.ctx.state["servo_calibrated"] = True
        self._alias()

    # ---------------- 生命周期 ----------------
    async def start(self) -> None:
        hub = getattr(self.ctx, "hub", None)
        locks = getattr(hub, "locks", None)
        if isinstance(locks, dict):
            lock = locks.get(self.name)
            if lock is not None:
                locks.setdefault("servo", lock)

    def _alias(self) -> None:
        """给 `servo` 挂个别名。

        契约 §3.3 的命令前缀是单数（`servo.bus`、`servo.pose`），而模块名/状态键是复数
        `servos`（见 §4 的 `"servos"`）。hub 按模块名派发，两者对不上前端就全打到空处；
        hub 不归我改，所以在这里让同一份实例有两个键。锁在 `start()` 里对齐（那时
        hub 已经给 `servos` 建好锁，共用一把才能保证两条前缀不会并发碰总线）。
        """
        hub = getattr(self.ctx, "hub", None)
        mods = getattr(hub, "modules", None)
        if isinstance(mods, dict):
            mods.setdefault("servo", self)

    def state(self) -> dict:
        snap = dict(self.hal.snapshot_servos() or {})
        robot = getattr(getattr(self.ctx, "hub", None), "modules", {}).get("robot")
        robot_state = robot.state().get("robot", {}).get("state") if robot else None
        if isinstance(robot_state, dict) and type(robot_state.get("leg_ids_mirrored")) is bool:
            snap["leg_ids_mirrored"] = robot_state["leg_ids_mirrored"]
        snap.setdefault("online", 0)
        snap.setdefault("items", [])
        snap.setdefault("bus", "shared")
        part = getattr(self.hal, "servo", self.hal)
        maintenance = snap.get("maintenance") or {
            "schema": "zelux.servo-maintenance/v1", "available": False, "joints": [], "capabilities": {},
            "reason": "当前驱动未提供维护配置，请更新驱动和 robotd" if self._session else "请先接管舵机总线"}
        snap["maintenance"] = maintenance
        snap["capabilities"] = {
            "feedback_pose": all(callable(getattr(part, method, None)) for method in
                                 ("servo_pose_limits", "read_all", "write_goal_batch")),
            "single_goal": callable(getattr(part, "servo_goal", None)),
            "center": maintenance.get("available") is True and maintenance.get("capabilities", {}).get("center") is True,
        }
        snap["draft"] = self._draft_summary()
        saved_items = self._calib.get("items") or {}
        saved_ids = set()
        for sid in saved_items:
            try:
                saved_ids.add(int(sid))
            except (TypeError, ValueError):
                continue
        ids = self._joint_names()
        saved_count = len(saved_ids.intersection(ids))
        snap["calibration"] = {
            "saved_servos": saved_count,
            "total_servos": len(ids),
            "complete": bool(ids) and saved_count == len(ids),
        }
        return {"servos": snap, "servo_session": self._session_view()}

    def _session_view(self) -> dict | None:
        if not self._session:
            return None
        snap = self.hal.snapshot_servos() or {}
        items = snap.get("items") or []
        online = snap.get("online") or self._session.get("online", 0)
        return {
            "since": self._session.get("since"),
            "took_ms": self._session.get("took_ms"),
            "online": online,
            "holding": sum(1 for i in items if i.get("torque")),
            "unknown": max(0, len(self._joint_names()) - int(online or 0)),
            "missing": self._session.get("missing", []),
            "draft_dirty": self._dirty_count() > 0,
        }

    def _draft_summary(self) -> dict:
        return {"dirty": self._dirty_count(), "changed": sorted(
            int(k) for k, v in self._draft["items"].items() if v.get("touched")),
            "undo": self._draft.get("prev") is not None, "ts": self._draft.get("ts", 0)}

    def _dirty_count(self) -> int:
        base = (self._calib.get("items") or {})
        n = 0
        for sid, item in self._draft["items"].items():
            ref = base.get(sid) or {}
            for key in ("offset", "direction", "min", "max"):
                if key in item and item[key] != ref.get(key):
                    n += 1
                    break
        return n

    # ---------------- 命令入口 ----------------
    async def cmd(self, op: str, args: dict) -> dict:
        args = args or {}
        # A v1 device explicitly authorizes each operation. Older daemons still
        # perform their existing checks for operations that preceded profiles.
        needed = {"goal": ("goal",), "stop": ("goal",), "pose": ("goal", "torque"),
                  "read": ("read",), "write": ("registers",), "trim": ("registers",),
                  "export_regs": ("read",), "undo": ("registers",), "commit_draft": ("registers",)}.get(op, ())
        if op == "torque" and args.get("on", True):
            needed = ("torque",)
        if op == "direction" and args.get("action", "status") != "status":
            needed = ("software_direction",)
        if needed:
            profile = (self.hal.snapshot_servos() or {}).get("maintenance") or {}
            capabilities = profile.get("capabilities") or {}
            if any(cap in capabilities and capabilities[cap] is not True for cap in needed):
                raise unsupported(f"当前设备没有开放操作 {op}")
            if ("registers" in needed and profile.get("available") is True
                    and profile.get("register_map") != "feetech-sts-hd1910/v1"):
                raise unsupported("此寄存器编辑器需要设备声明兼容的寄存器表")
        if op == "bus":
            return await self._bus(args)
        if op == "direction":
            return await self._direction(args)
        if op == "protocol":
            return await self._protocol(args)
        if op == "read":
            return await self._read(args)
        if op == "write":
            return await self._write(args)
        if op == "trim":
            return await self._trim(args)
        if op == "goal":
            return await self._goal(args)
        if op == "center_plan":
            return await self._center_plan(args)
        if op == "center":
            return await self._center(args)
        if op == "center_undo":
            return await self._center_undo(args)
        if op == "pose":
            return await self._pose(args)
        if op == "torque":
            return await self._torque(args)
        if op == "commit_draft":
            return await self._commit(args)
        if op == "export_regs":
            return await self._export(args)
        if op == "stop":
            return await self._stop(args)
        if op == "undo":
            return await self._undo(args)
        if op == "draft":
            return {"draft": self._draft, "calib": self._calib, "summary": self._draft_summary()}
        raise unsupported(f"servos 不支持 {op}")

    # ---------------- 总线会话 ----------------
    async def _protocol(self, args: dict) -> dict:
        """Live robotd or the restricted offline helper owns config writes; no serial IO."""
        action = args.get("action", "status")
        if action not in ("status", "save", "restart") or set(args) - {"action", "protocol", "expected", "confirmed", "instance_id", "supported"}:
            raise denied("舵机协议仅支持读取、确认保存和安全重启")
        params = {"action": action}
        if action == "restart":
            if (args.get("confirmed") is not True or args.get("supported") is not True
                    or args.get("expected") not in ("feetech-sts", "dynamixel2")
                    or not isinstance(args.get("instance_id"), str) or not args["instance_id"]):
                raise denied("请确认机械支撑、断开舵机电源并重新读取协议状态后重启")
            params.update(expected=args["expected"], instance_id=args["instance_id"], confirmed=True, supported=True)
        if action == "save":
            if args.get("confirmed") is not True:
                raise denied("请明确确认协议变更；仅保存，不在线切换")
            if args.get("protocol") not in ("feetech-sts", "dynamixel2") or args.get("expected") not in ("feetech-sts", "dynamixel2"):
                raise denied("无效协议或过期配置，请重新读取")
            params.update(protocol=args["protocol"], expected=args["expected"], confirmed=True)
        writer = None
        try:
            try:
                reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(self.config.robotd_socket)), 3)
            except (FileNotFoundError, ConnectionRefusedError):
                if action == "restart":
                    raise hardware("robotd 未运行，无法重启；请重新读取协议，未启动服务") from None
                return await self._offline_protocol(params)
            writer.write((json.dumps({"jsonrpc": "2.0", "id": 1, "method": "robot.servoProtocol", "params": params}) + "\n").encode())
            await asyncio.wait_for(writer.drain(), 3)
            response = json.loads(await asyncio.wait_for(reader.readline(), 6))
            if not isinstance(response, dict) or response.get("id") != 1:
                raise hardware("robotd 协议配置响应格式或请求编号无效，请检查配套程序；未确认操作结果")
            if response.get("error"):
                error = response["error"]
                if not isinstance(error, dict):
                    raise hardware("robotd 返回了无效的协议配置错误响应")
                code = error.get("code")
                message = str(error.get("message", "未提供原因"))[:600]
                if code == -32601:
                    raise hardware(f"运行中的 robotd 缺少 robot.servoProtocol 接口（{code}：{message}）。请重新编译并部署配套 robotd/robotctl（当前源码 API46）；只更新 Studio、Agent 或重打安装包无效")
                raise hardware(f"robotd 拒绝协议配置请求（{code}）：{message}；未确认操作结果")
            result = response.get("result")
            if not isinstance(result, dict) or result.get("accepted") is not True:
                raise denied(result.get("reason", "robotd 未确认协议配置") if isinstance(result, dict) else "无效协议响应")
            if result.get("schema") != "zelux.servo-protocol/v1":
                raise hardware("robotd 返回了无效协议配置，不能确认保存结果")
            return result
        except (OSError, ValueError, asyncio.TimeoutError) as exc:
            raise hardware(f"无法确认协议配置结果，请重新读取，勿重复提交：{exc}") from None
        finally:
            if writer is not None:
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass

    async def _offline_protocol(self, params: dict) -> dict:
        # Fixed installed paths only: never silently write a different robot's config when
        # this Agent has been explicitly pointed at another socket or config file.
        if (str(self.config.robotd_socket) != "/run/robotd.sock"
                or str(getattr(self.config, "robotd_config", "/etc/robot/robotd.toml")) != "/etc/robot/robotd.toml"):
            raise denied("自定义 robotd 路径不支持离线配置，请检查服务及 socket 设置")
        writer = None
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_unix_connection("/run/zelux/robot-config.sock"), 3)
            writer.write((json.dumps(params) + "\n").encode())
            await asyncio.wait_for(writer.drain(), 3)
            response = json.loads(await asyncio.wait_for(reader.readline(), 12))
            if not isinstance(response, dict) or response.get("ok") is not True:
                raise denied(response.get("error", "离线协议配置未确认") if isinstance(response, dict) else "无效离线响应")
            result = response.get("result")
            if (not isinstance(result, dict) or result.get("schema") != "zelux.servo-protocol/v1"
                    or result.get("accepted") is not True or result.get("daemon_running") is not False
                    or result.get("runtime") is not None or result.get("saved") not in ("feetech-sts", "dynamixel2")
                    or result.get("pending_restart") is not False or result.get("pending_start") is not True):
                raise hardware("离线配置响应无效，请重新读取核对；未启动服务")
            return result
        except (FileNotFoundError, ConnectionRefusedError):
            raise hardware("robotd 未运行，离线协议配置服务也未就绪；请部署并启用配套 zelux-robot-configd 和 robotctl，无需手动编辑配置文件") from None
        except (OSError, ValueError, asyncio.TimeoutError) as exc:
            raise hardware(f"离线协议配置结果未确认，请重新读取，勿重复保存：{exc}") from None
        finally:
            if writer is not None:
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass

    async def _direction(self, args: dict) -> dict:
        """robotd owns both the persistent direction config and its runtime application."""
        action = args.get("action", "status")
        if action not in ("status", "save", "restart", "mirror_legs"):
            raise denied("软件配置仅支持 status/save/restart/mirror_legs")
        params = {"action": action}
        if action != "status":
            if args.get("confirmed") is not True:
                raise denied("请确认软件方向变更；不会写入舵机相位寄存器")
            expected = args.get("expected")
            if not isinstance(expected, list) or not 1 <= len(expected) <= 254 or any(type(d) is not int or d not in (-1, 1) for d in expected):
                raise denied("方向配置已过期或无效，请重新读取")
            params.update(expected=expected, confirmed=True)
        if action == "save":
            sid, direction = args.get("id"), args.get("direction")
            if type(sid) is not int or not 0 <= sid < 254 or type(direction) is not int or direction not in (-1, 1):
                raise denied("请选择有效舵机 ID 和软件方向 +1/-1")
            params.update(servo_id=sid, direction=direction)
        if action == "mirror_legs":
            if type(args.get("mirrored")) is not bool or type(args.get("expected_mirrored")) is not bool:
                raise denied("左右腿映射必须带明确的目标和原配置，请刷新")
            params.update(mirrored=args["mirrored"], expected_mirrored=args["expected_mirrored"])
        if action == "restart" and "expected_leg_ids_mirrored" in args:
            if type(args["expected_leg_ids_mirrored"]) is not bool:
                raise denied("无效的左右腿映射确认")
            params["expected_leg_ids_mirrored"] = args["expected_leg_ids_mirrored"]
        writer = None
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(self.config.robotd_socket)), 3)
            request = {"jsonrpc": "2.0", "id": 1, "method": "robot.servoDirections", "params": params}
            writer.write((json.dumps(request) + "\n").encode())
            await asyncio.wait_for(writer.drain(), 3)
            line = await asyncio.wait_for(reader.readline(), 6)
            response = json.loads(line)
            if not isinstance(response, dict) or response.get("id") != 1:
                raise hardware("robotd 返回了无效的软件方向响应")
            if response.get("error"):
                raise hardware(f"robotd 软件方向接口不可用，请检查配套版本：{response['error'].get('message', '')}")
            result = response.get("result") or {}
            if not isinstance(result, dict):
                raise hardware("robotd 返回了无效的软件方向结果")
            if result.get("accepted") is not True:
                raise denied(result.get("reason") or "robotd 未确认方向操作")
            return result
        except (OSError, ValueError, asyncio.TimeoutError) as exc:
            raise hardware(f"无法确认 robotd 软件方向状态，请重新读取，勿重复提交：{exc}") from None
        finally:
            if writer is not None:
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass

    async def _bus(self, args: dict) -> dict:
        sub = str(args.get("op", "status"))
        if sub == "take":
            self._center_ticket = None
            t0 = time.monotonic()
            res = await self.hal.servo_take(supported=args.get("supported") is True)
            res = res if isinstance(res, dict) else {}
            took = res.get("took_ms")
            if took is None:      # 模拟 HAL 不报耗时，这里自己量
                took = int((time.monotonic() - t0) * 1000)
            snap = self.hal.snapshot_servos() or {}
            if not snap.get("items") and not res.get("online"):
                # 模拟 HAL 的首帧缓存要等一个采样周期，别让页面第一眼看到 0 颗在线
                await asyncio.sleep(0.06)
                snap = self.hal.snapshot_servos() or {}
            online = int(res.get("online") or snap.get("online") or 0)
            self._session = {"since": time.time(), "took_ms": took, "online": online,
                             "missing": list(res.get("missing") or [])}
            self.ctx.hub.posture = "servo_session"
            self.log_event(f"已接管舵机总线：{online}/{len(self._joint_names())} 在线"
                           + (f"，缺 {self._session['missing']}" if self._session["missing"] else ""))
            return {"ok": True, "session": self._session_view(), "took_ms": took,
                    "online": online, "missing": self._session["missing"],
                    "note": "会话会一直保持，离开页面也不交还"}
        if sub == "release":
            self._center_ticket = None
            await self.hal.servo_release()
            self._session = None
            self.ctx.hub.posture = "holding"
            note = ("已退出 robotd 舵机调试；策略保持关闭，当前是否保持取决于扭矩状态"
                    if (self.hal.snapshot_servos() or {}).get("source") == "robotd"
                    else "舵机保持在当前位置")
            self.log_event("已退出舵机调试会话（姿态保持，不会卸力）")
            return {"ok": True, "session": None, "note": note}
        if sub not in ("status", "", None):
            raise unsupported(f"bus 只有 take/release/status，收到 {sub}")
        snap = self.hal.snapshot_servos() or {}
        return {"ok": True, "taken": self._session is not None,
                "session": self._session_view(),
                "port": snap.get("port"), "baud": snap.get("baud"),
                "online": snap.get("online", 0), "bus": snap.get("bus"),
                "hal": self.hal.info() if hasattr(self.hal, "info") else {}}

    def _need_session(self) -> None:
        if not self._session:
            raise hardware("还没接管舵机总线：先在页面上点「开始调舵机」")

    def _joint_names(self):
        profile = (self.hal.snapshot_servos() or {}).get("maintenance") or {}
        if profile.get("joints"):
            return {joint["id"]: joint["name"] for joint in profile["joints"]}
        return dict(zip(JOINT_IDS, JOINT_NAMES))

    async def _maintenance_profile(self, capability):
        get_profile = getattr(self.hal, "center_profile", None)
        if not callable(get_profile):
            raise unsupported("设备缺少舵机维护配置，请更新设备驱动和 robotd")
        profile = await get_profile()
        if profile.get("available") is not True or profile.get("capabilities", {}).get(capability) is not True:
            raise unsupported(f"当前设备未提供舵机维护能力 {capability}")
        return profile

    # ---------------- 单颗读写 ----------------
    async def _read(self, args: dict) -> dict:
        self._need_session()
        sid = self._sid(args)
        rec = await self.hal.servo_read(sid)
        draft = self._draft["items"].get(str(sid)) or {}
        return {"servo": {**rec, "draft": draft,
                          "name": self._joint_names().get(sid)}}

    async def _write(self, args: dict) -> dict:
        self._need_session()
        sid = self._sid(args)
        try:
            reg = int(args["reg"])
            value = int(args["value"])
        except (KeyError, TypeError, ValueError):
            raise ZeluxError("写寄存器要带 id / reg / value", "denied") from None

        if (reg in DANGER or args.get("eeprom")) and args.get("confirm") is not True:
            # 这里故意把后果写全：让人在点确认之前就知道会坏在哪
            raise denied(f"寄存器 {reg} 是危险寄存器，改了会出事：{DANGER.get(reg, '写入会掉电保持')}。"
                         f"确实要改请带 confirm:true")

        await self.hal.servo_write(sid, reg, value, bool(args.get("eeprom", False)),
                                   confirmed=args.get("confirm") is True)
        self._touch(sid, reg, value)
        self._save_draft()
        self.log_event(f"{sid} 号 寄存器 {reg} ← {value}")
        return {"ok": True, "id": sid, "reg": reg, "value": value,
                "draft": self._draft["items"].get(str(sid))}

    def _sid(self, args: dict) -> int:
        try:
            sid = int(args["id"])
        except (KeyError, TypeError, ValueError):
            raise ZeluxError("要指名是哪一颗舵机（id）", "denied") from None
        if type(args.get("id")) not in (str, int) or sid not in self._joint_names():
            raise denied(f"{sid} 不在设备当前维护关节中")
        return sid

    # ---------------- 滑块目标 / 0 位微调 ----------------
    async def _goal(self, args: dict) -> dict:
        self._need_session()
        sid = self._sid(args)
        try:
            pos = int(args["pos"])
        except (KeyError, TypeError, ValueError):
            raise denied("拖动目标需要整数 pos（0–4095）") from None
        profile = (self.hal.snapshot_servos() or {}).get("maintenance") or {}
        if not profile.get("position_min", 0) <= pos <= profile.get("position_max", 4095):
            raise denied("拖动目标超出设备位置范围")
        setter = getattr(self.hal, "servo_goal", None)
        if setter is None or not callable(getattr(getattr(self.hal, "servo", self.hal), "servo_goal", None)):
            raise unsupported("当前舵机驱动不支持单颗拖动")
        result = await setter(sid, pos)
        return {"ok": True, **(result or {"id": sid, "pos": pos})}

    async def _trim(self, args: dict) -> dict:
        self._need_session()
        sid = self._sid(args)
        try:
            delta = int(args.get("delta", 0))
        except (TypeError, ValueError):
            delta = 0
        item = self._item(sid)
        if "offset" in item:
            cur = int(item["offset"])
        else:
            # 第一次微调要从舵机里真实的 0 位起步，否则跨会话会越调越偏
            rec = await self.hal.servo_read(sid)
            cur = int(rec.get("offset", 0) or 0)
            item["offset"] = cur
        new = max(-1024, min(1024, cur + delta))
        await self._apply_offset(sid, new)
        self._snapshot()
        item["offset"] = new
        item["touched"] = True
        self._save_draft()
        return {"ok": True, "id": sid, "offset": new, "delta": new - cur,
                "rad": round((new) / TICKS_PER_RAD, 4), "dirty": self._dirty_count()}

    async def _apply_offset(self, sid: int, ticks: int) -> None:
        """有专用方法就用（它会顺手处理补码），没有就退回写寄存器。"""
        setter = getattr(self.hal, "set_offset", None)
        if setter:
            await setter(sid, ticks)
        else:
            await self.hal.servo_write(sid, R_OFFSET, ticks, True, confirmed=True)

    # ---------------- 中位校准 ----------------
    def _ids(self, args: dict, joint_ids) -> list[int]:
        raw = args.get("ids")
        if raw is None:
            return list(joint_ids)
        if not isinstance(raw, (list, tuple)):
            raise denied("ids 必须是舵机 ID 数组")
        ids = []
        for value in raw:
            try:
                sid = int(value)
            except (TypeError, ValueError):
                raise denied(f"舵机 ID {value!r} 不是整数") from None
            if type(value) not in (str, int) or sid not in joint_ids:
                raise denied(f"{sid} 不是这台鸭子的舵机 ID")
            if sid in ids and "plan_id" in args:
                raise denied("确认预览时不能重复指定关节")
            if sid not in ids:
                ids.append(sid)
        if not ids:
            raise denied("至少选择一颗舵机")
        return ids

    async def _center_plan(self, args: dict) -> dict:
        self._need_session()
        self._center_ticket = None
        profile = await self._maintenance_profile("center")
        names = {joint["id"]: joint["name"] for joint in profile["joints"]}
        ids = self._ids(args, names)
        samples = await self.hal.center_backup(ids)
        if list(samples) != ids:
            raise denied("设备未返回完整的选中关节预览")
        plan_id = secrets.token_urlsafe(24)
        self._center_ticket = (plan_id, self._session, profile, ids, samples)
        rows = [{**samples[sid], "name": names[sid]} for sid in ids]
        return {"ok": True, "target": profile["target"], "unit": profile["unit"], "rows": rows,
                "plan_id": plan_id, "warning_deg": 30, "can_undo": self.center_backup_path.exists()}

    @staticmethod
    def _journal_profile(profile):
        identity = {key: profile.get(key) for key in ("profile_id", "layout_id", "register_map", "target", "unit",
                    "ticks_per_turn", "position_min", "position_max", "offset_min", "offset_max")}
        identity["joints"] = [{"id": joint["id"], "name": joint["name"]} for joint in profile["joints"]]
        return identity

    def _check_journal_profile(self, record, profile):
        if not record:
            return
        if "maintenance" in record:
            current = self._journal_profile(profile)
            if record["maintenance"] == current:
                return
            joints = current["joints"]
            if (current["profile_id"] == "feetech-hd1910" and current["layout_id"] == "microduck-15"
                    and current["register_map"] == "feetech-sts-hd1910/v1"
                    and sorted(j["id"] for j in joints) == sorted(JOINT_IDS)):
                # robotd lists joints in model order. A leg-bank switch changes only
                # their displayed IDs; offsets and undo records stay keyed by physical ID.
                mirrored = [{**j, "id": mirror_leg_id(j["id"], True)} for j in joints]
                if record["maintenance"] == {**current, "joints": mirrored}:
                    return
            raise denied("中位备份与当前设备维护配置不同，请检查备份所属设备")
        elif (profile["profile_id"] != "feetech-hd1910" or profile.get("layout_id") != "microduck-15"
              or {j["id"] for j in profile["joints"]} != set(JOINT_IDS)):
            raise denied("旧版中位备份只支持原 HD-1910 Microduck 关节布局")

    async def _center(self, args: dict) -> dict:
        self._need_session()
        if args.get("confirm") is not True:
            raise denied("中位校准会写舵机 EEPROM；请先预览并带 confirm:true 确认")
        profile = await self._maintenance_profile("center")
        ids = self._ids(args, [joint["id"] for joint in profile["joints"]])
        center = getattr(self.hal, "center_servos", None)
        backup_reader = getattr(self.hal, "center_backup", None)
        if center is None or backup_reader is None or not callable(getattr(getattr(self.hal, "servo", self.hal), "center_servos", None)):
            raise unsupported("当前舵机驱动不支持中位校准")
        previous = _load_json(self.center_backup_path, {})
        self._check_journal_profile(previous, profile)
        retry_preflight = _legacy_center_preflight_failure(previous)
        if self.center_backup_path.exists() and previous.get("status") != "complete" and not retry_preflight:
            raise denied("已有未完成中位校准备份：请先恢复，不能覆盖失败或中断的备份")
        ticket, self._center_ticket = self._center_ticket, None
        if "plan_id" in args and (not ticket or ticket[0] != args["plan_id"] or ticket[1] is not self._session
                                  or ticket[2] != profile or ticket[3] != ids):
            raise denied("中位预览已失效，请重新预览所选关节")
        approved = ticket[4] if "plan_id" in args else None
        backup = await backup_reader(ids, expected=approved) if approved is not None else await backup_reader(ids)
        fields = ("id", "raw_pos", "pos", "target", "offset", "planned_offset", "torque")
        if list(backup) != ids or (approved is not None and any(
                row.get(key) != approved[sid].get(key) for sid, row in backup.items() for key in fields)):
            raise denied("设备读数或偏移已改变，请重新预览后确认")
        if retry_preflight:
            # An earlier version journaled the samples before doing its batch
            # validation. Preserve even that journal and verify ALL original
            # offsets, including joints omitted from this new request.
            for key, saved in previous["backup"].items():
                sid = int(key)
                actual = backup[sid] if sid in backup else await self.hal.servo_read(sid)
                current = actual.get("offset")
                if type(current) is not int or current != saved["offset"]:
                    raise denied(f"{sid} 号当前偏移与旧备份不一致，保留备份，请先检查校准记录")
            archive = self.center_backup_path.with_name(f"servo_center_backup.preflight-{time.time_ns()}.json")
            self.center_backup_path.rename(archive)
            previous = {}
        original = dict(previous.get("backup") or {})
        for key, row in backup.items():
            original.setdefault(str(key), row)  # Preserve the first pre-calibration state for undo.
        target = profile["target"]
        record = {"ts": time.time(), "target": target,
                  "maintenance": previous.get("maintenance", self._journal_profile(profile)),
                  "ids": sorted(int(key) for key in original),
                  "status": "prepared", "backup": original,
                  "results": dict(previous.get("results") or {})}
        _write_json(self.center_backup_path, record)
        try:
            result = await center(ids, target, backup)
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = str(exc)
            _write_json(self.center_backup_path, record)
            raise
        record["status"] = "complete"
        record["results"].update({str(k): v for k, v in result.get("results", {}).items()})
        _write_json(self.center_backup_path, record)
        for sid in ids:
            item = self._item(sid)
            item["offset"] = int(record["results"].get(str(sid), {}).get("offset_after", item.get("offset", 0)))
            item["centered"] = True
            item["touched"] = True
        self._save_draft()
        self.log_event(f"中位校准完成：{len(ids)} 颗当前位置已设为 {target}")
        return {"ok": True, "centered": ids, "target": target, "results": record["results"],
                "backup_path": str(self.center_backup_path)}

    async def _center_undo(self, args: dict) -> dict:
        self._need_session()
        if args.get("confirm") is not True:
            raise denied("恢复偏移会写 EEPROM，请确认机体已固定支撑并带 confirm:true")
        record = _load_json(self.center_backup_path, {})
        backup = record.get("backup") or {}
        if not backup:
            raise denied("没有可撤销的中位校准备份")
        self._check_journal_profile(record, await self._maintenance_profile("restore"))
        self._center_ticket = None
        restore = getattr(self.hal, "restore_center_backup", None)
        if restore is None or not callable(getattr(getattr(self.hal, "servo", self.hal), "restore_center_backup", None)):
            raise unsupported("当前舵机驱动不支持恢复中位备份")
        result = await restore(backup)
        # Preserve original evidence for every completed restore, not only
        # exceptional encodings. Archive must succeed before removing activity.
        archive = self.center_backup_path.with_name(f"servo_center_backup.restored-{time.time_ns()}.json")
        _write_json(archive, record)
        result["backup_archive"] = str(archive)
        self.center_backup_path.unlink(missing_ok=True)
        for sid in result.get("restored", []):
            item = self._item(int(sid))
            item["offset"] = int(backup[str(sid)]["offset"])
            item.pop("centered", None)
            item["touched"] = True
        self._save_draft()
        self.log_event(f"已撤销中位校准：恢复 {len(result.get('restored', []))} 颗舵机偏移")
        return {"ok": True, **result}

    # ---------------- 官方姿势 ----------------
    def interrupt_pose(self) -> bool:
        if self._pose_move is None:
            return False
        self._pose_move.interrupt(handoff=True)
        return True

    async def _pose(self, args: dict) -> dict:
        self._need_session()
        name = str(args.get("name") or args.get("pose") or "")
        profile = (self.hal.snapshot_servos() or {}).get("maintenance") or {}
        if (profile.get("available") is not True or profile.get("layout_id") != "microduck-15"
                or set(self._joint_names()) != set(JOINT_IDS)
                or profile.get("target") != CENTER or profile.get("ticks_per_turn") != 4096):
            raise unsupported("当前设备与此官方姿势的机械布局或刻度不同")
        if self.ctx.hub.estop["state"] == "pending":
            raise denied("正在卸力，请稍后重新选择姿势")
        move = self._pose_move = PoseMove(self.hal)
        worker = asyncio.create_task(self._execute_pose(move, name))
        try:
            # Drain in-flight threaded driver I/O before releasing the servo lock on disconnect.
            result = await asyncio.shield(worker)
            move.check()
            return result
        except asyncio.CancelledError:
            move.interrupt()
            await asyncio.gather(worker, return_exceptions=True)
            raise
        except ZeluxError as exc:
            self.log.warning("servo.pose %s: %s", name, exc)
            raise
        finally:
            self._pose_move = None

    async def _execute_pose(self, move, name):
        snapshot = await self.hal.read_all()
        move.check()
        directions = {int(row["id"]): row.get("model_direction") for row in snapshot.get("items", [])}
        simulated = snapshot.get("source") == "sim"
        if not simulated and any(directions.get(sid) not in (-1, 1) for sid in JOINT_IDS):
            raise unsupported("robotd 尚未提供完整关节方向，请更新配套版本；不能猜测方向执行姿势")
        ticks = pose_ticks(name, None if simulated else directions,
                           snapshot.get("leg_ids_mirrored") is True)
        goals = dict(zip(JOINT_IDS, ticks))
        positions = await move.run(goals)
        widest = max(goals, key=lambda sid: abs(positions[str(sid)] - goals[sid]))
        self.log.info("servo.pose %s confirmed; max error %d ticks at ID %d",
                      name, abs(positions[str(widest)] - goals[widest]), widest)
        self.log_event(f"已确认 15 颗舵机到达「{name}」姿势")
        return {"ok": True, "confirmed": True, "pose": name, "positions": positions,
                "goals": {str(k): v for k, v in goals.items()},
                "speed": POSE_SPEED}

    async def _torque(self, args: dict) -> dict:
        on = bool(args.get("on", True))
        # 卸力/急停必须随时可用；只有“加力”才要求已进入调试会话。
        if on:
            self._need_session()
        ids = self._ids(args, self._joint_names()) if args.get("ids") is not None else None
        await self.hal.servo_torque(on, ids)
        self.log_event("全部加力（保持）" if on else "卸力——鸭子会软下来，扶一下",
                       level="info" if on else "warning")
        return {"ok": True, "on": on, "ids": ids or list(self._joint_names())}

    # ---------------- 停止 ----------------
    async def _stop(self, args: dict) -> dict:
        self._need_session()
        snap = await self.hal.read_all()
        items = snap.get("items") or []
        if not items:
            items = [await self.hal.servo_read(sid) for sid in self._joint_names()]
        goals = {int(i["id"]): int(i["pos"]) for i in items if "pos" in i}
        sync = getattr(self.hal, "write_goal_batch", None)
        if sync:
            await sync(goals, 0)          # 速度 0 = 不限速，但目标是"原地"，所以是急停
        else:
            await self.hal.servo_sync_goal(goals)
        self.log_event("就地急停：目标改成当前位置", level="warning")
        return {"ok": True, "frozen": len(goals), "goals": {str(k): v for k, v in goals.items()}}

    # ---------------- 草稿 / 落盘 ----------------
    def _item(self, sid: int) -> dict:
        return self._draft["items"].setdefault(str(sid), {})

    def _snapshot(self) -> None:
        """把当前草稿压进 prev（一份），undo 就靠它。"""
        self._draft["prev"] = {"ts": time.time(), "items": json.loads(json.dumps(self._draft["items"]))}

    def _touch(self, sid: int, reg: int, value: int) -> None:
        self._snapshot()
        item = self._item(sid)
        if reg == R_OFFSET:
            item["offset"] = value
        elif reg == R_PHASE:
            item["phase"] = value
            item["direction"] = -1 if value & 0x01 else 1
        elif reg == R_MIN:
            item["min"] = value
        elif reg == R_MAX:
            item["max"] = value
        else:
            # 其它寄存器不进标定文件，但要留在会话日志里，方便回看"刚才改了什么"
            self._draft["writes"].append({"ts": time.time(), "id": sid, "reg": reg, "value": value})
            del self._draft["writes"][:-50]
            return
        item["touched"] = True

    def _save_draft(self) -> None:
        self._draft["ts"] = time.time()
        _write_json(self.draft_path, self._draft)

    async def _undo(self, args: dict) -> dict:
        prev = self._draft.get("prev")
        if not prev:
            raise ZeluxError("没有可撤销的改动（只保留上一份草稿）", "denied")
        restored = prev.get("items") or {}
        # 先把舵机拉回去，再改文件：顺序反了会出现"文件对了但机器没动"
        for sid, item in restored.items():
            try:
                if "offset" in item:
                    await self._apply_offset(int(sid), int(item["offset"]))
                # direction 是模型坐标的软件方向，不写舵机相位寄存器。相位只能从高级寄存器工具显式修改。
            except ZeluxError as exc:
                self.log_event(f"撤销时 {sid} 号没写回去：{exc.message}", level="warning")
        self._draft["items"] = restored
        self._draft["prev"] = None
        self._save_draft()
        self.log_event("已撤销上一步")
        return {"ok": True, "items": restored}

    async def _commit(self, args: dict) -> dict:
        self._need_session()
        items = {sid: {k: v for k, v in item.items() if k != "touched"}
                 for sid, item in self._draft["items"].items() if item}
        if not items:
            raise ZeluxError("草稿是空的：先调 0 位或方向再落盘", "denied")

        before = (self._calib.get("items") or {})
        diff = {sid: {"before": before.get(sid, {}), "after": item}
                for sid, item in items.items() if before.get(sid) != item}
        if args.get("dry_run"):
            return {"ok": True, "dry_run": True, "diff": diff, "changed": len(diff),
                    "note": "确认无误后再调一次（不带 dry_run）"}

        # 1) 先写硬件：0 位/方向走专用接口，其它（限位）走寄存器
        applied: list[int] = []
        for sid, item in items.items():
            sid_i = int(sid)
            try:
                if "offset" in item:
                    await self._apply_offset(sid_i, int(item["offset"]))
                # 软件方向仅保存到标定文件；不能把 -1 错写成舵机相位 bit0。
                for key, reg in (("min", R_MIN), ("max", R_MAX)):
                    if key in item:
                        await self.hal.servo_write(sid_i, reg, int(item[key]), True, confirmed=True)
                applied.append(sid_i)
            except ZeluxError as exc:
                raise hardware(f"{sid} 号写不进去（{exc.message}），先检查这颗的线再重新落盘") from None

        # 2) 再写标定文件（整份替换，带时间戳，方便对比上一版）
        calib = {"ts": time.time(), "items": items, "source": "servos",
                 "count": len(items)}
        prev = _load_json(self.calib_path, {})
        if prev:
            calib["previous"] = {"ts": prev.get("ts"), "items": prev.get("items", {})}
        _write_json(self.calib_path, calib)
        self._calib = calib
        self.ctx.state["servo_calibrated"] = True
        self.ctx.hub.posture = "servo_session"
        self.log_event(f"标定已落盘：{len(items)} 颗（0 位/方向/限位）")
        return {"ok": True, "path": str(self.calib_path), "items": len(items),
                "applied": applied, "diff": diff, "changed": len(diff)}

    # ---------------- 导出 ----------------
    async def _export(self, args: dict) -> dict:
        self._need_session()
        reader = getattr(self.hal, "read_all", None)
        if reader:
            snap = await reader()
        else:
            snap = self.hal.snapshot_servos() or {}
        items = list(snap.get("items") or [])
        if not items:
            items = [await self.hal.servo_read(sid) for sid in self._joint_names()]

        buf = io.StringIO()
        wr = csv.writer(buf)
        wr.writerow(["id", "name", "pos", "speed", "load", "volt", "temp", "torque",
                     "offset", "direction", "min", "max"])
        for it in items:
            sid = int(it["id"])
            draft = self._draft["items"].get(str(sid), {})
            wr.writerow([sid, self._joint_names().get(sid, ""),
                         it.get("pos"), it.get("speed", 0), it.get("load"), it.get("volt"),
                         it.get("temp"), int(bool(it.get("torque"))),
                         draft.get("offset", 0), draft.get("direction", 1),
                         draft.get("min", ""), draft.get("max", "")])
        text = buf.getvalue()
        path = Path(self.config.state_dir) / f"servo_regs_{time.strftime('%Y%m%d-%H%M%S')}.csv"
        try:
            path.write_text(text, "utf-8")
        except OSError as exc:
            self.log.warning("导出文件写不进去：%s", exc)
        return {"ok": True, "items": items, "csv": text, "path": str(path),
                "ts": time.time()}
