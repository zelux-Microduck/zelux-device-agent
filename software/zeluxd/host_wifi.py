"""Studio client for the restricted host Wi-Fi service. No sudo or shell."""
import asyncio
import json
import re

from .errors import ZeluxError
from .robotd_motion import RobotdMotion


SOCKET = "/run/zelux-wifi/control.sock"


async def _request(request):
    try:
        async with asyncio.timeout(15):
            reader, writer = await asyncio.open_unix_connection(SOCKET)
            try:
                writer.write(json.dumps(request).encode() + b"\n")
                await writer.drain()
                response = json.loads(await reader.readline())
            finally:
                writer.close()
                await writer.wait_closed()
    except (FileNotFoundError, ConnectionRefusedError, PermissionError):
        raise ZeluxError("主控未提供 Wi-Fi 配置服务，请安装配套的设备包", "unavailable") from None
    except (OSError, TimeoutError, ValueError):
        raise ZeluxError("未收到主控网络状态，请重新查看连接", "unavailable") from None
    if not isinstance(response, dict):
        raise ZeluxError("主控网络服务响应无效", "unavailable")
    if response.get("ok") is not True:
        raise ZeluxError(response.get("error") or "主控未接受 Wi-Fi 请求", "failed")
    result = response.get("result")
    if not isinstance(result, dict):
        raise ZeluxError("主控未确认 Wi-Fi 状态", "unavailable")
    return result


async def _check_idle(config):
    # Independent read-only socket. Never open a driver or maintenance lease.
    robot = RobotdMotion(config.robotd_socket)
    try:
        health = await robot.read_health()
        session = await robot.call("robot.servoSession", {"action": "status"})
    except (OSError, RuntimeError, ValueError, TimeoutError):
        raise ZeluxError("无法确认舵机状态，请检查 robotd 后再更换 Wi-Fi", "unavailable") from None
    execution = health.get("execution") if isinstance(health, dict) else None
    if (not isinstance(execution, dict) or not isinstance(session, dict)
            or execution.get("state") != "limp" or execution.get("policy_enabled") is not False
            or session.get("active") is not False):
        raise ZeluxError("切换 Wi-Fi 会断开遥控，请先卸力并退出舵机调试", "denied")


async def wifi_command(config, op, args):
    if config.mode not in ("linux", "radxa"):
        raise ZeluxError("模拟模式不支持配置主控 Wi-Fi", "unsupported")
    if op in ("wifi_status", "wifi_scan"):
        return await _request({"action": op[5:]})
    if op == "wifi_connect":
        if args.get("confirm") is not True:
            raise ZeluxError("请确认切换 Wi-Fi", "denied")
        ssid, password = args.get("ssid"), args.get("password")
        if not isinstance(ssid, str) or not isinstance(password, str) or len(ssid) > 32 or len(password) > 64:
            raise ZeluxError("请检查 Wi-Fi 名称和密码", "invalid")
        await _check_idle(config)
        return await _request({"action": "connect", "ssid": ssid, "password": password})
    if op in ("wifi_keep", "wifi_revert"):
        trial = args.get("trial")
        if not isinstance(trial, str) or not re.fullmatch("[0-9a-f]{32}", trial):
            raise ZeluxError("连接已更新，请刷新 Wi-Fi 状态", "invalid")
        return await _request({"action": op[5:], "trial": trial})
    raise ZeluxError("不支持此 Wi-Fi 操作", "unsupported")
