"""Read and notify the image service that deploys HAT speaker support."""
from __future__ import annotations

import json
import os
import stat


DEPLOYMENT_REASONS = {
    "queued": "等待系统准备 HAT 扬声器。",
    "preparing": "系统正在准备 HAT 扬声器驱动和音频配置。",
    "reboot_required": "扬声器驱动已准备好。请固定机器人、断开舵机电源后重启主控。",
    "error": "HAT 扬声器部署失败。",
}


def unavailable_deployment(phase, detail=""):
    return {"available": False, "deployment": phase, "reason": DEPLOYMENT_REASONS[phase] + detail}


def notify_deployment(root):
    request = root / "run/zelux-hat-audio/request"
    try:
        flags = os.O_WRONLY | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(request, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
        with os.fdopen(fd, "wb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("部署通知文件类型异常")
            stream.write(b"1")
    except FileNotFoundError:
        if (root / "etc/systemd/system/zelux-hat-audio.path").exists():
            return "缺少系统的扬声器部署通知文件。"
    except OSError as exc:
        return f"无法通知系统准备扬声器：{exc}"
    return None


def deployment_status(root, fingerprint, notification_error=None):
    """Read the current boot's deployment state; older images rely on the runtime driver."""
    if notification_error:
        return unavailable_deployment("error", notification_error)
    path = root / "run/zelux-hat-audio/status.json"
    try:
        record = json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        record = None
    except (OSError, ValueError) as exc:
        return unavailable_deployment("error", f"无法读取系统部署状态：{exc}")
    if record is None or isinstance(record, dict) and record.get("board_fingerprint") != fingerprint:
        if (root / "etc/systemd/system/zelux-hat-audio.path").is_file():
            return unavailable_deployment("queued")
        return None
    phase = record.get("state") if isinstance(record, dict) else None
    if phase == "ready":
        return None
    if phase in ("preparing", "reboot_required", "error"):
        detail = str(record.get("detail") or "")[:1024] if phase == "error" else ""
        return unavailable_deployment(phase, detail)
    return unavailable_deployment("error", "无法识别系统返回的扬声器部署状态。")
