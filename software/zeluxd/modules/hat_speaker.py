"""Read and notify the image service that deploys HAT speaker support."""
from __future__ import annotations

import json
import os
import stat

from ..errors import ZeluxError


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


def legacy_route(catalog, board, profiles, stored):
    """Use the driver-only catalog API on images predating deployment routes."""
    catalog.resolve_topology(board, profiles, {"schema": stored.get("schema"), "hats": stored.get("hats"), "bindings": []})
    if stored.get("board_id") != board["id"] or stored.get("board_fingerprint") != board["fingerprint"]:
        raise ZeluxError("主控身份或档案已变化，请重新应用 HAT 拓扑", "not_ready")
    profile_id = stored["hats"][0]["profile_id"]
    profile = next(profile for profile in profiles if profile["id"] == profile_id)
    if not profile.get("speaker"):
        return None
    if not hasattr(catalog, "speaker_driver_id"):
        raise ZeluxError("请更新设备镜像组件以识别已挂载 HAT 的扬声器驱动", "unavailable")
    driver = catalog.speaker_driver_id(board, profile)
    if not driver:
        raise ZeluxError("当前主控与 HAT 组合尚无适配的扬声器驱动", "not_ready")
    return {"driver_id": driver, "board_fingerprint": board["fingerprint"], "accepts_legacy_status": True}


def deployment_status(root, route, notification_error=None):
    """Read the current boot's deployment state; older images rely on the runtime driver."""
    if "deployment_id" in route and route["deployment_id"] is None:
        return None
    if notification_error:
        return unavailable_deployment("error", notification_error)
    path = root / "run/zelux-hat-audio/status.json"
    try:
        record = json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        record = None
    except (OSError, ValueError) as exc:
        return unavailable_deployment("error", f"无法读取系统部署状态：{exc}")
    if record is not None and not isinstance(record, dict):
        return unavailable_deployment("error", "无法识别系统返回的扬声器部署状态。")
    if record is None or not _matches_route(record, route):
        if (root / "etc/systemd/system/zelux-hat-audio.path").is_file():
            return unavailable_deployment("queued")
        return None
    phase = record.get("state")
    if phase == "ready":
        return None
    if phase in ("preparing", "reboot_required", "error"):
        detail = str(record.get("detail") or "")[:1024] if phase == "error" else ""
        return unavailable_deployment(phase, detail)
    return unavailable_deployment("error", "无法识别系统返回的扬声器部署状态。")


def _matches_route(record, route):
    if record.get("board_fingerprint") != route["board_fingerprint"]:
        return False
    if "route_fingerprint" not in record:
        return route.get("accepts_legacy_status") and "driver_id" not in record and "deployment_id" not in record
    return (bool(route.get("route_fingerprint"))
            and record["route_fingerprint"] == route["route_fingerprint"]
            and record.get("driver_id") == route["driver_id"]
            and record.get("deployment_id") == route.get("deployment_id"))
