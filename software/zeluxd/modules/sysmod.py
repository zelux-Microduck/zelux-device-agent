"""系统模块：不涉及硬件的那些（时间、WiFi 扫描、重启、版本、日志）。

放这里的原因：这些能力每个镜像都要有，但它们跟"鸭子"没关系，单独一页"系统"。
"""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import time

from .. import __version__
from ..errors import ZeluxError
from ..host_wifi import wifi_command
from .base import BaseModule


_LOGIN1 = ("org.freedesktop.login1", "/org/freedesktop/login1", "org.freedesktop.login1.Manager")


def _login1(verb: str, *args: str) -> str:
    try:
        result = subprocess.run(
            ["busctl", "--system", "--allow-interactive-authorization=no", "--timeout=4s", "--json=short",
             verb, *_LOGIN1, *args],
            capture_output=True, encoding="utf-8", errors="replace", timeout=5,
        )
    except FileNotFoundError as exc:
        raise ZeluxError("主控缺少系统电源工具 busctl", "unavailable") from exc
    except subprocess.TimeoutExpired as exc:
        raise ZeluxError("系统电源服务应答超时，请先检查主控状态", "timeout") from exc
    except OSError as exc:
        raise ZeluxError(f"无法调用系统电源服务：{exc}", "unavailable") from exc
    if result.returncode:
        reason = result.stderr.strip() or f"busctl 退出码 {result.returncode}"
        raise ZeluxError(f"系统电源服务拒绝或无法处理请求：{reason}", "unavailable")
    return result.stdout


class Module(BaseModule):
    name = "sys"

    def __init__(self, ctx):
        super().__init__(ctx)
        self._cache: dict = {}

    def state(self) -> dict:
        return {"sys": {"version": __version__, "uptime_s": round(time.time() - self.ctx.hub.started_at),
                        "backend": self.config.mode, "hostname": self._hostname(),
                        "board": self._board()}}

    def _board(self) -> dict:
        hardware = getattr(self.ctx.hub, "modules", {}).get("hardware")
        if hardware:
            return hardware.cached.get("board", {})
        return {"id": getattr(self.config, "board_id", "unknown"),
                "name": getattr(self.config, "board_name", "unknown")}

    def _hostname(self) -> str:
        try:
            import socket

            return socket.gethostname()
        except Exception:
            return "zelux-duck"

    async def cmd(self, op: str, args: dict) -> dict:
        if op == "info":
            return {"version": __version__, "backend": self.config.mode,
                    "board": self._board(), "state_dir": str(self.config.state_dir)}
        if op == "logs":
            items = list(self.ctx.hub.log_bus.items)[-int(args.get("n", 200)):]
            return {"items": items}
        if op == "time":
            return {"now": time.time(), "text": time.strftime("%Y-%m-%d %H:%M:%S")}
        if op in ("wifi_status", "wifi_scan", "wifi_connect", "wifi_keep", "wifi_revert"):
            try:
                return await wifi_command(self.config, op, args)
            except ZeluxError as exc:
                if op == "wifi_scan" and exc.code == "unavailable" and shutil.which("nmcli"):
                    return {"networks": await self._wifi_scan(), "can_connect": False}
                raise
        if op in ("reboot", "poweroff"):
            label = "重启" if op == "reboot" else "关机"
            if args.get("confirm") is not True:
                raise ZeluxError(f"请先固定支撑机器人并确认{label}", "denied")
            if self.config.mode not in ("linux", "radxa"):
                raise ZeluxError("模拟模式下无法控制主机电源", "unsupported")
            await self._schedule_power(op)
            self.log_event(f"系统已接受{label}请求", cat="sys")
            return {"ok": True, "accepted": True, "action": op}
        if op == "sim_hook":
            hook = getattr(self.hal, "sim_hook", None)
            if not hook:
                raise ZeluxError("只有模拟模式才有仿真钩子", "unsupported")
            return await hook(str(args.get("name")), args)
        raise ZeluxError(f"sys 不支持 {op}", "unsupported")

    async def _schedule_power(self, action: str) -> None:
        # ScheduleShutdown replaces an existing plan. Preserve power requests
        # made by another Studio session or the host administrator.
        status = await asyncio.to_thread(_login1, "get-property", "ScheduledShutdown")
        try:
            prop = json.loads(status)
            if prop["type"] != "(st)":
                raise ValueError
            pending, _ = prop["data"]
            if not isinstance(pending, str):
                raise ValueError
        except (ValueError, TypeError, KeyError) as exc:
            raise ZeluxError("无法确认主控当前的电源计划", "unavailable") from exc
        if pending:
            raise ZeluxError("系统已有待执行的电源操作", "busy")
        # logind owns the timer so its acknowledgement can reach the browser
        # before shutdown stops the Agent. The timestamp is wall-clock usec.
        when = time.time_ns() // 1000 + 3_000_000
        await asyncio.to_thread(_login1, "call", "ScheduleShutdown", "st", action, str(when))

    async def _wifi_scan(self) -> list:
        if not shutil.which("nmcli"):
            return []
        try:
            out = await asyncio.wait_for(
                asyncio.create_subprocess_exec("nmcli", "-t", "-f", "SSID,SIGNAL,SECURITY", "dev", "wifi",
                                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL), timeout=8)
            raw = (await out.communicate())[0].decode(errors="ignore")
        except Exception:
            return []
        nets = []
        for line in raw.splitlines():
            parts = line.split(":")
            if len(parts) >= 3 and parts[0].strip():
                nets.append({"ssid": parts[0], "signal": int(parts[1] or 0), "security": parts[2] or "open"})
        return sorted(nets, key=lambda n: -n["signal"])[:20]
