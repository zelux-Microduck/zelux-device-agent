"""Read-only robotd telemetry for CAD; never opens the servo bus."""
from __future__ import annotations

import asyncio
from collections import deque
import json
import math
import time

from .base import BaseModule

FRESH_SECONDS = 0.25
HEALTH_INTERVAL = 0.15


class Module(BaseModule):
    name = "robot"

    def __init__(self, ctx):
        super().__init__(ctx)
        self._frame = None
        self._sample = None
        self._sample_at = 0.0
        self._arrivals = deque(maxlen=101)
        self._execution = None
        self._execution_until = 0.0
        self._error = "等待 robotd 实时反馈"

    async def start(self):
        if self.config.mode in ("radxa", "linux"):
            self.spawn(self._stream())

    def _accept(self, message):
        if not isinstance(message, dict):
            return
        if message.get("method") != "robot.state":
            return
        frame = message.get("params")
        if not isinstance(frame, dict):
            return
        joints = frame.get("joints")
        stamp = frame.get("t_ns")
        if (not isinstance(joints, list) or len(joints) != 15
                or not all(type(v) in (int, float) and math.isfinite(v) for v in joints)
                or type(stamp) is not int or stamp <= 0):
            return
        # Coasted frames retain their timestamp, never refresh their age.
        if stamp != self._sample:
            self._sample, self._sample_at = stamp, time.monotonic()
            self._arrivals.append(self._sample_at)
        self._frame = {k: frame[k] for k in (
            "joints", "leg_ids_mirrored", "safety", "t_ns", "loop", "control_loop", "move", "policy", "execution") if k in frame}
        self._error = ""

    def _accept_health(self, reply, sent_at):
        self._execution = None
        health = reply.get("result")
        if not isinstance(health, dict):
            return
        execution = health.get("execution")
        loop = health.get("control_loop")
        recovery = execution.get("ground_recovery") if isinstance(execution, dict) else None
        age = loop.get("last_tick_age_ms") if isinstance(loop, dict) else None
        if not isinstance(execution, dict) or type(age) not in (int, float) or not 0 <= age <= 100:
            return
        self._execution = {k: execution[k] for k in ("state", "policy_enabled", "fault") if k in execution}
        driver = execution.get("driver")
        if isinstance(driver, dict):
            self._execution["driver"] = {"armed": driver.get("armed") is True}
            self._execution["healthy"] = health.get("healthy") is True and (health.get("imu") or {}).get("ready") is True
        if isinstance(recovery, dict):
            if recovery.get("walk_ready") is True and (
                    health.get("healthy") is not True or (health.get("imu") or {}).get("ready") is not True):
                recovery = {**recovery, "walk_ready": False}
            self._execution["ground_recovery"] = recovery
        self._execution_until = sent_at + FRESH_SECONDS - age / 1000

    def state(self):
        now = time.monotonic()
        age = now - self._sample_at if self._frame else None
        fresh = age is not None and age < FRESH_SECONDS
        frame = self._frame if fresh else None
        if frame is not None and self._execution is not None and now < self._execution_until:
            frame = {**frame, "execution": {**(frame.get("execution") or {}), **self._execution}}
        rate = ((len(self._arrivals) - 1) / (self._arrivals[-1] - self._arrivals[0])
                if fresh and len(self._arrivals) > 1 and self._arrivals[-1] > self._arrivals[0] else 0)
        return {"robot": {"state": frame,
                          "telemetry": {"fresh": fresh, "sample_age_ms": round(age * 1000) if age is not None else None,
                                        "source": "robotd.robot.state", "requested_hz": 50,
                                        "sample_hz": round(rate, 1),
                                        "reason": self._error or ("" if fresh else "robotd 关节反馈已过期")}}}

    async def _stream(self):
        while True:
            writer = None
            try:
                reader, writer = await asyncio.open_unix_connection(str(self.config.robotd_socket))
                # Subscribe at native cadence. A 50 Hz time decimator can drop
                # alternating samples when the 50 Hz source has timing jitter.
                writer.write(b'{"jsonrpc":"2.0","id":1,"method":"robot.subscribe","params":{}}\n')
                await writer.drain()
                health_id, pending, sent_at = 1, False, None
                while True:
                    line = await asyncio.wait_for(reader.readline(), 2)
                    if not line:
                        raise ConnectionError("robotd 状态连接已关闭")
                    message = json.loads(line)
                    if not isinstance(message, dict):
                        continue
                    if pending and message.get("id") == health_id:
                        self._accept_health(message, sent_at)
                        pending = False
                    elif message.get("id") == 1 and message.get("error"):
                        raise ConnectionError(str(message["error"]))
                    else:
                        self._accept(message)
                    # Native state carries joint samples. Recovery progress is published
                    # by robot.health on this same read-only IPC connection.
                    now = time.monotonic()
                    if sent_at is None or now - sent_at >= (FRESH_SECONDS if pending else HEALTH_INTERVAL):
                        health_id += 1
                        request = {"jsonrpc": "2.0", "id": health_id, "method": "robot.health", "params": {}}
                        sent_at, pending = now, True
                        writer.write((json.dumps(request) + "\n").encode())
                        await writer.drain()
            except (OSError, ValueError, asyncio.TimeoutError) as exc:
                self._error = str(exc)
            finally:
                self._frame, self._sample = None, None
                self._execution = None
                self._arrivals.clear()
                if writer is not None:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except OSError:
                        pass
            await asyncio.sleep(1)
