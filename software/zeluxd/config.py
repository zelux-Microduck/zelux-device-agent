"""全局配置。环境变量优先，便于同一个代码在板子和本机跑不同后端。"""
from __future__ import annotations

import os
import json
from pathlib import Path

VERSION = "1.0.0"
PROTOCOL = 1


def _flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class Config:
    def __init__(self) -> None:
        # linux = shared hardware runtime; radxa remains a legacy alias.
        self.mode = os.environ.get("ZELUX_MODE", "sim").strip().lower()
        if self.mode not in ("sim", "radxa", "linux"):
            raise ValueError("ZELUX_MODE must be sim, linux or legacy radxa")
        self.board_id = os.environ.get("ZELUX_BOARD_ID", "radxa-zero3w" if self.mode == "radxa" else "generic-linux" if self.mode == "linux" else "sim")
        self.board_name = os.environ.get("ZELUX_BOARD_NAME", self.board_id)
        self.host = os.environ.get("ZELUX_HOST", "0.0.0.0")
        self.port = int(os.environ.get("ZELUX_PORT", "8000"))
        # 状态目录：放口令哈希、标定草稿、技能、模型、照片
        self.state_dir = Path(os.environ.get("ZELUX_STATE", "var")).resolve()
        # 前端目录：默认取仓库里的 software/web
        here = Path(__file__).resolve().parent
        default_web = here.parent / "web"
        self.web_dir = Path(os.environ.get("ZELUX_WEB", str(default_web))).resolve()
        # 技能库目录
        self.skills_dir = Path(os.environ.get("ZELUX_SKILLS", str(here.parent / "skills"))).resolve()
        self.models_dir = self.state_dir / "models"
        self.shots_dir = self.state_dir / "shots"
        self.drivers_dir = self.state_dir / "drivers"
        self.firmware_dir = self.state_dir / "firmware"
        self.hardware_path = self.state_dir / "hardware.json"
        # 初始口令（首次启动写入哈希；之后改口令走页面）
        self.initial_password = os.environ.get("ZELUX_PASSWORD", "zelux")
        self.allow_no_password = _flag("ZELUX_NO_PASSWORD", False)
        # 调试：跳过 Origin 校验（仅本机开发）
        self.dev = _flag("ZELUX_DEV", False)
        # 硬件参数
        self.servo_port = os.environ.get("ZELUX_SERVO_PORT", "" if self.mode == "linux" else "/dev/ttyS2")
        if self.mode == "linux" and not self.servo_port:
            raise ValueError("Linux hardware mode requires an explicit board serial port")
        self.servo_baud = int(os.environ.get("ZELUX_SERVO_BAUD", "1000000"))
        self.i2c_bus = int(os.environ.get("ZELUX_I2C_BUS", "-1" if self.mode == "linux" else "3"))
        self.tof_addr = int(os.environ.get("ZELUX_TOF_ADDR", "0x52"), 16)
        self.fan_socket = os.environ.get("ZELUX_FAN_SOCK", "/run/zelux/fan.sock")
        self.camera_device = os.environ.get("ZELUX_CAMERA_DEVICE", "").strip() or None
        self.pwm_setup_socket = os.environ.get("ZELUX_PWM_SETUP_SOCK", "/run/zelux/pwm-setup.sock")
        self.pwm_setup_profile = os.environ.get("ZELUX_PWM_SETUP_PROFILE")
        if self.mode == "linux" and self.pwm_setup_profile is None:
            # Older launchers exported the board ID but kept the capability in board.json.
            try:
                board = json.loads(Path("/etc/zelux/board.json").read_text("utf-8"))
                if isinstance(board, dict) and board.get("id") == self.board_id:
                    self.pwm_setup_profile = board.get("pwm_setup")
            except (OSError, ValueError):
                pass
        self.robotctl = os.environ.get("ZELUX_ROBOTCTL", "/opt/robot/daemon/current/bin/robotctl")
        self.robotd_config = Path(os.environ.get("ZELUX_ROBOTD_CONFIG", "/etc/robot/robotd.toml"))
        self.robotd_socket = Path(os.environ.get("ZELUX_ROBOTD_SOCKET", "/run/robotd.sock"))
        self.robotd_imu_socket = os.environ.get(
            "ZELUX_ROBOTD_IMU_SOCK", "/run/zelux/robotd-imu.sock")
        self.robotd_imu_publish = _flag("ZELUX_ROBOTD_IMU_PUBLISH", self.mode in ("radxa", "linux"))
        self._load_hardware()

    def _load_hardware(self) -> None:
        try:
            raw = json.loads(self.hardware_path.read_text("utf-8"))
        except Exception:
            return
        tof = raw.get("tof") if isinstance(raw, dict) else None
        if isinstance(tof, dict):
            try:
                bus, address = int(tof.get("i2c_bus")), int(tof.get("address"))
                if 0 <= bus <= 32 and 0x08 <= address <= 0xFE:
                    self.i2c_bus, self.tof_addr = bus, address
            except (TypeError, ValueError):
                pass

    def save_hardware(self, section: str, value: dict) -> None:
        try:
            raw = json.loads(self.hardware_path.read_text("utf-8"))
        except Exception:
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        raw[section] = value
        self.hardware_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.hardware_path.with_suffix(".tmp")
        temp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), "utf-8")
        temp.replace(self.hardware_path)

    def ensure_dirs(self) -> None:
        for d in (self.state_dir, self.models_dir, self.shots_dir, self.drivers_dir,
                  self.firmware_dir):
            d.mkdir(parents=True, exist_ok=True)


CONFIG = Config()
