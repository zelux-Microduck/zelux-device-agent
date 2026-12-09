"""真机 HAL：把四块硬件拼起来，并对外保持与 `sim.SimHal` 完全一致的接口。

分工：
* `radxa_servo.RadxaServo` —— 15 颗总线舵机（/dev/ttyS2 @ 1 Mbps）
* `radxa_imu.RadxaIMU`     —— I²C 外部 IMU（QMI8658 / MPU6050 / ICM42688 自动探测）
* `radxa_tof.RadxaTof`     —— VL53L5CX 8×8（I²C-3 / 0x52）
* 独立风扇驱动 —— fanctl socket 客户端（root 服务独占 PWM/GPIO）

"拼"这件事本身有风险，所以：
1. 任何一块起不来都只降级那一块，不许拉着整机崩；
2. 电池没有专门的检测芯片时，用舵机回报的母线电压估算（会标注 `source:"servo_volt"` 和误差）；
3. 摄像头的采集、取流与释放由选定的摄像头驱动负责。
"""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import anyio

from .base import JOINT_IDS, Hal
from ..errors import ZeluxError
from ..servo_mapping import mirror_leg_id
from ..robotd_motion import RobotdMotion
try:
    # 正式路径：驱动由独立仓库/包发布，Agent 不随驱动版本一起升级。
    from zelux_drivers import create as create_driver, descriptor as driver_descriptor

    DRIVER_SOURCE = "zelux-device-drivers"
except ImportError:
    create_driver = None
    driver_descriptor = None
    DRIVER_SOURCE = "builtin-fallback"

try:
    from zelux_drivers.radxa import RadxaFan, RadxaIMU, RadxaServo, RadxaTof
except ImportError:
    RadxaFan = None
    from .radxa_imu import RadxaIMU
    RadxaServo = None
    from .radxa_tof import RadxaTof

SERVO_MIN_V = 6.4     # 2S 锂电保护点
SERVO_MAX_V = 8.1     # 满电
DEFAULT_DRIVER_IDS = {
    "servo": "zelux.servo.feetech-sts-scs",
    "tof": "zelux.tof.st-vl53l5cx",
    "camera": "zelux.camera.v4l2-libcamera",
    "fan": "zelux.fan.radxa-pwm",
    "imu": "zelux.imu.multi-i2c",
}


class RadxaHal(Hal):
    backend = "radxa"

    def __init__(self, ctx, selection: dict[str, str] | None = None, factory=None) -> None:
        super().__init__(ctx)
        self._selection = dict(selection or {})
        self._factory = factory if factory is not None else create_driver
        self._speakers = {}
        self.driver_report: dict[str, dict] = {}
        self.servo = self._construct("servo")
        self.imu = self._construct("imu")
        self.tof = self._construct("tof")
        self.fan = self._construct("fan")
        self.camera = self._construct("camera")
        self._camera_info = {}
        self._power = {"pct": None, "v": None, "source": "none"}
        self._temp: float | None = None
        self._motion_sock = Path("/run/zelux/motiond.sock")
        self._robot_motion = RobotdMotion(getattr(ctx.config, "robotd_socket", "/run/robotd.sock"))
        self._tasks: list[asyncio.Task] = []
        self._intent = {"vx": 0.0, "vy": 0.0, "wz": 0.0, "ts": 0.0}

    async def get_speaker(self, driver_id: str):
        if driver_id in self._speakers:
            return self._speakers[driver_id]
        if self._factory is None:
            raise ZeluxError("扬声器驱动包未安装，请更新设备驱动包", "unavailable")
        try:
            speaker = self._factory(driver_id, self.ctx)
            await speaker.start()
        except Exception as exc:
            raise ZeluxError(f"无法加载扬声器驱动 {driver_id}，请检查设备驱动包：{exc}", "unavailable") from exc
        self._speakers[driver_id] = speaker
        return speaker

    def _args(self, kind: str) -> tuple[tuple, dict]:
        if kind == "tof":
            return (self.ctx,), {"bus": self.ctx.config.i2c_bus, "addr": self.ctx.config.tof_addr}
        return (self.ctx,), {}

    def _builtin(self, kind: str):
        classes = {"servo": RadxaServo, "imu": RadxaIMU, "tof": RadxaTof,
                   "fan": RadxaFan}
        cls = classes[kind]
        if cls is None:
            return None
        args, kwargs = self._args(kind)
        return cls(*args, **kwargs)

    def _construct(self, kind: str, *, force_default: bool = False):
        wanted = DEFAULT_DRIVER_IDS[kind] if force_default else self._selection.get(kind, DEFAULT_DRIVER_IDS[kind])
        args, kwargs = self._args(kind)
        try:
            if self._factory is None:
                raise ImportError("独立驱动包未安装")
            part = self._factory(wanted, *args, **kwargs)
            # Metadata lookup is not construction: an injected/third-party factory
            # may provide a valid implementation outside the package catalog.
            version = None
            metadata_error = None
            if driver_descriptor is not None:
                try:
                    version = driver_descriptor(wanted).version
                except Exception as exc:
                    metadata_error = str(exc)
                    self.log.warning("%s driver %s metadata unavailable: %s", kind, wanted, exc)
            self.driver_report[kind] = {"requested": self._selection.get(kind, wanted), "loaded": wanted,
                                        "version": version, "metadata_error": metadata_error,
                                        "fallback": force_default, "error": None}
            return part
        except Exception as exc:
            if kind == "camera":
                self.driver_report[kind] = {"requested": wanted, "loaded": None, "fallback": False,
                                            "error": f"无法加载摄像头驱动 {wanted}：{exc}"}
                self.log.error("%s", self.driver_report[kind]["error"])
                return None
            if wanted != DEFAULT_DRIVER_IDS[kind]:
                self.log.error("%s 驱动 %s 构造失败（%s），回退默认驱动", kind, wanted, exc)
                part = self._construct(kind, force_default=True)
                self.driver_report[kind].update({"requested": wanted, "fallback": True,
                                                 "error": f"构造失败：{exc}"})
                return part
            try:
                part = self._builtin(kind)
                self.driver_report[kind] = {"requested": self._selection.get(kind, wanted),
                                            "loaded": wanted if part is not None else None,
                                            "fallback": True, "error": f"独立包加载失败：{exc}"}
                return part
            except Exception as fallback_exc:
                self.driver_report[kind] = {"requested": self._selection.get(kind, wanted), "loaded": None,
                                            "fallback": True, "error": f"默认驱动构造失败：{fallback_exc}"}
                return None

    # ---------------- 生命周期 ----------------
    async def start(self) -> None:
        parts = [("servo", "舵机"), ("imu", "IMU"), ("tof", "ToF"),
                 ("fan", "风扇"), ("camera", "摄像头")]
        for kind, name in parts:
            part = getattr(self, kind)
            if part is None:
                continue
            try:
                await part.start()
                self.log.info("%s 已启动", name)
            except Exception as exc:
                report = self.driver_report[kind]
                if kind == "camera":
                    try:
                        await part.stop()
                    except Exception:
                        self.log.warning("摄像头启动失败后的清理出错", exc_info=True)
                    self.camera = None
                    report.update(loaded=None, error=f"摄像头驱动 {report['requested']} 启动失败：{exc}")
                    self.log.error("%s", report["error"])
                    continue
                if report.get("loaded") != DEFAULT_DRIVER_IDS[kind]:
                    self.log.error("%s 的所选驱动起不来（%s），尝试默认驱动", name, exc)
                    try:
                        await part.stop()
                    except Exception:
                        pass
                    fallback = self._construct(kind, force_default=True)
                    setattr(self, kind, fallback)
                    try:
                        await fallback.start()
                        self.driver_report[kind].update({"requested": report.get("requested"), "fallback": True,
                                                         "error": f"启动失败：{exc}"})
                        continue
                    except Exception as fallback_exc:
                        self.driver_report[kind]["error"] = f"所选驱动：{exc}；默认驱动：{fallback_exc}"
                if not self.driver_report[kind].get("error"):
                    self.driver_report[kind]["error"] = f"启动失败：{exc}"
                self.log.error("%s 起不来（%s），这一块会显示不可用", name, exc)
        self.snapshot_camera(refresh=True)
        self._tasks = [asyncio.create_task(self._poll_power()), asyncio.create_task(self._poll_temp())]

    async def stop(self) -> None:
        await self._robot_motion.close()
        for t in self._tasks:
            t.cancel()
        for part in (self.servo, self.imu, self.tof, self.fan, self.camera, *self._speakers.values()):
            if part is None:
                continue
            try:
                await part.stop()
            except Exception:
                pass
        self._speakers.clear()

    def info(self) -> dict:
        return {"backend": self.backend,
                "board": {"id": getattr(self.ctx.config, "board_id", "radxa-zero3w"),
                          "name": getattr(self.ctx.config, "board_name", "Radxa ZERO 3W")},
                "driver_source": DRIVER_SOURCE, "drivers": self.driver_report,
                "servo": self.servo.info() if self.servo else {"available": False},
                "imu": self.imu.info() if self.imu else {"available": False},
                "tof": self.tof.info() if self.tof else {"available": False},
                "fan": self.fan.info() if self.fan else {"available": False},
                "camera": self.snapshot_camera(),
                "motiond": self._motion_sock.exists()}

    # ---------------- 舵机 ----------------
    def _servo_driver(self):
        if self.servo is None:
            raise ZeluxError("未安装独立舵机驱动，无法访问舵机维护", "unavailable")
        return self.servo

    async def center_profile(self) -> dict:
        method = getattr(self._servo_driver(), "center_profile", None)
        if not callable(method):
            raise ZeluxError("请更新独立舵机驱动以读取维护配置", "unavailable")
        return await method()

    async def servo_take(self, supported: bool = False) -> dict:
        return await self._servo_driver().take(supported=supported)

    async def servo_release(self) -> dict:
        return await self._servo_driver().release()

    async def servo_read(self, sid: int) -> dict:
        return await self._servo_driver().servo_read(sid)

    async def servo_write(self, sid: int, reg: int, value: int, eeprom: bool = False,
                          confirmed: bool = False) -> None:
        return await self._servo_driver().servo_write(sid, reg, value, eeprom, confirmed)

    async def servo_torque(self, on: bool, ids: list[int] | None = None) -> None:
        return await self._servo_driver().servo_torque(on, ids)

    async def servo_sync_goal(self, goals: dict[int, int]) -> None:
        return await self._servo_driver().servo_sync_goal(goals)

    async def read_all(self) -> dict:
        return await self._servo_driver().read_all()

    async def write_goal_batch(self, goals: dict[int, int], speed=None) -> None:
        return await self._servo_driver().write_goal_batch(goals, speed)

    async def set_offset(self, sid: int, ticks: int) -> None:
        return await self._servo_driver().set_offset(sid, ticks)

    async def servo_goal(self, sid: int, pos: int) -> dict:
        return await self._servo_driver().servo_goal(sid, pos)

    async def center_backup(self, ids: list[int], expected=None) -> dict:
        return await self._servo_driver().center_backup(ids, expected=expected)

    async def center_servos(self, ids: list[int], target=2048, backup=None) -> dict:
        return await self._servo_driver().center_servos(ids, target, backup)

    async def restore_center_backup(self, backup: dict) -> dict:
        return await self._servo_driver().restore_center_backup(backup)

    def snapshot_servos(self) -> dict:
        return self.servo.snapshot_servos() if self.servo is not None else {
            "online": 0, "items": [], "bus": "shared", "maintenance": {
                "schema": "zelux.servo-maintenance/v1", "available": False, "joints": [], "capabilities": {},
                "reason": "独立舵机驱动未安装或无法加载"}}

    # ---------------- 传感器 ----------------
    def snapshot_imu(self) -> dict:
        return self.imu.snapshot_imu() if self.imu else {"available": False, "why": "IMU adapter not configured"}

    def snapshot_tof(self) -> dict:
        return self.tof.snapshot_tof() if self.tof else {"available": False, "why": "I2C bus not configured"}

    def snapshot_fan(self) -> dict:
        if self.fan is not None:
            return self.fan.snapshot_fan()
        return {"available": False, "items": [], "reason": "风扇驱动不可用，请检查板卡档案和驱动包"}

    def snapshot_temp(self) -> float | None:
        return self._temp

    def snapshot_power(self) -> dict:
        return self._power

    async def _poll_power(self) -> None:
        """优先读电池管理芯片；没有就用 15 颗舵机回报的母线电压平均（这是最接近真实的近似）。"""
        while True:
            try:
                cap = self._battery_capacity()
                if cap is not None:
                    self._power = {"pct": cap, "v": None, "source": "fuel_gauge"}
                else:
                    volts = [it.get("volt") for it in (self.snapshot_servos().get("items") or [])
                             if it.get("volt")]
                    if volts:
                        v = sum(volts) / len(volts)
                        pct = max(0.0, min(100.0, (v - SERVO_MIN_V) / (SERVO_MAX_V - SERVO_MIN_V) * 100))
                        self._power = {"pct": round(pct, 0), "v": round(v, 2),
                                       "source": "servo_volt", "note": "查表估算，误差约 ±15%"}
            except Exception:
                pass
            await asyncio.sleep(3)

    @staticmethod
    def _battery_capacity() -> float | None:
        for p in Path("/sys/class/power_supply").glob("*"):
            cap = p / "capacity"
            if cap.exists():
                try:
                    return float(cap.read_text().strip())
                except Exception:
                    continue
        return None

    async def _poll_temp(self) -> None:
        while True:
            best = None
            for z in Path("/sys/class/thermal").glob("thermal_zone*"):
                try:
                    val = int((z / "temp").read_text().strip()) / 1000.0
                except Exception:
                    continue
                if 0 < val < 150 and (best is None or val > best):
                    best = val
            self._temp = round(best, 1) if best else None
            await asyncio.sleep(2)

    # ---------------- 运动意图 ----------------
    async def move(self, vx: float, vy: float, wz: float) -> None:
        """The robotd control loop remains the only actuator owner."""
        self._intent = {"vx": vx, "vy": vy, "wz": wz, "ts": time.time()}
        await self._robot_motion.move(vx, vy, wz)

    async def drive(self, on: bool) -> dict:
        return await self._robot_motion.drive(on)

    async def robot_init(self) -> dict:
        return await self._robot_motion.init()

    async def robot_skill(self, name: str) -> dict:
        return await self._robot_motion.skill(name)

    async def pose(self, name: str) -> None:
        if await self._to_motiond({"t": "pose", "name": name}):
            return
        # 没有实时层：直接写舵机（仅调试用，没有平衡控制）
        rad = {
            "zero": [0] * 15,
            "stand": [0, -0.0873, -0.4579, -0.0049, 0.453, 0.3491, 0.3491, 0, 0, 0, 0, 0.0873, 0.4579, 0.0049, -0.453],
            "sit": [0, 0, -0.5236, 1.0472, 0, 0.5, 1.6, 0, 0, 0, 0, 0, 0.5236, -1.0472, 0],
            "fold": [0, 0, 1.57, 1.57, 0, 1, 1, 0, 0, 0, 0, 0, -1.57, -1.57, 0],
        }.get(name)
        if not rad:
            return
        snapshot = self.snapshot_servos() or {}
        if type(snapshot.get("leg_ids_mirrored")) is not bool:
            raise hardware("缺少 robotd 实际左右腿映射，拒绝猜测姿势，请先读取舵机")
        directions = {int(row["id"]): row.get("model_direction") for row in snapshot.get("items", [])}
        model_ids = [20, 21, 22, 23, 24, 30, 31, 32, 33, 34, 10, 11, 12, 13, 14]
        physical_ids = [mirror_leg_id(sid, snapshot["leg_ids_mirrored"]) for sid in model_ids]
        if any(directions.get(sid) not in (-1, 1) for sid in physical_ids):
            raise hardware("缺少逐舵机软件方向，拒绝猜测姿势")
        goals = {sid: int(2048 + directions[sid] * r * 4096 / 6.283185)
                 for sid, r in zip(physical_ids, rad)}
        await self._servo_driver().servo_torque(True)
        await self._servo_driver().servo_sync_goal(goals)
        self.log.warning("没有 motiond：姿势 %s 是直接写舵机摆出来的，没有平衡控制", name)

    async def relax(self) -> dict:
        self._robot_motion.inhibit()
        # A maintenance lease uses its existing authenticated channel, never
        # acquires a new lease or opens the UART merely to emergency-stop.
        if (self.snapshot_servos() or {}).get("bus") == "taken":
            await self._servo_driver().servo_torque(False)
        else:
            await self._robot_motion.relax()
            return {"ok": True, "pending": True}
        return {"ok": True, "released": len(JOINT_IDS)}

    async def _to_motiond(self, payload: dict) -> bool:
        if not self._motion_sock.exists():
            return False
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(str(self._motion_sock)), timeout=0.3)
            writer.write((json.dumps(payload) + "\n").encode())
            await writer.drain()
            writer.close()
            return True
        except Exception:
            return False

    # ---------------- 视觉 ----------------
    def snapshot_camera(self, *, refresh: bool = False) -> dict:
        if self.camera is None:
            return {"available": False, "snapshot_available": False, "preview_available": False,
                    "reason": self.driver_report["camera"].get("error") or "未加载摄像头驱动"}
        if refresh:
            try:
                self._camera_info = dict(self.camera.info())
            except Exception as exc:
                self._camera_info = {"reason": f"无法读取摄像头状态：{exc}"}
            if not callable(getattr(self.camera, "preview_frames", None)):
                self._camera_info["preview_available"] = False
        return self._camera_info.copy()

    async def camera_snapshot(self, path: str) -> bool:
        if self.camera is None:
            raise ZeluxError(self.snapshot_camera()["reason"], "unavailable")
        if not await self.camera.snapshot(path):
            raise ZeluxError(getattr(self.camera, "last_error", "") or "摄像头未出图", "hardware")
        return True

    async def camera_preview_frames(self):
        camera = self.camera
        if camera is None:
            raise ZeluxError(self.snapshot_camera()["reason"], "unavailable")
        preview = getattr(camera, "preview_frames", None)
        if not callable(preview):
            raise ZeluxError("当前摄像头驱动不支持连续预览", "unsupported")
        frames = preview()
        try:
            async for frame in frames:
                yield frame
        finally:
            # Starlette can cancel an in-progress read as well as a suspended send.
            with anyio.CancelScope(shield=True):
                try:
                    close = getattr(frames, "aclose", None)
                    if close:
                        await close()
                finally:
                    wait = getattr(camera, "wait_preview_closed", None)
                    if wait:
                        await wait()

    def camera_stream_url(self) -> str | None:
        return self.camera.stream_url() if self.camera is not None else None

    async def speak(self, text: str, *, playback_device: str | None = None) -> bool:
        """Fall back to espeak, directing its WAV to the selected PCM when mounted."""
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not exe:
            return False

        async def run(*args, stdin=None, stdout=subprocess.DEVNULL):
            proc = await asyncio.create_subprocess_exec(*args, stdin=stdin, stdout=stdout,
                                                        stderr=subprocess.DEVNULL)
            try:
                return await asyncio.wait_for(proc.wait(), timeout=10) == 0
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()

        try:
            if playback_device is None:
                return await run(exe, "-v", "zh", "--", text)
            with tempfile.TemporaryFile() as wav:
                if not await run(exe, "--stdout", "-v", "zh", "--", text, stdout=wav):
                    raise RuntimeError("espeak 合成失败")
                wav.seek(0)
                if not await run("aplay", "-q", "-D", playback_device, stdin=wav):
                    raise RuntimeError(f"无法向所选扬声器播放语音（{playback_device}）")
            return True
        except (OSError, TimeoutError) as exc:
            if playback_device is None:
                return False
            raise RuntimeError(f"扬声器语音播放失败（{playback_device}）：{exc}") from exc
