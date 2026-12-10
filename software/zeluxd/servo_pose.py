"""Feedback-paced motion during an exclusive, mechanically supported maintenance session."""
import asyncio
import time

from .errors import denied, hardware

# Move matching leg joints together, then the neck, head and beak.
GROUPS = ((10, 20), (11, 21), (12, 22), (13, 23), (14, 24), (30, 31), (32, 33), (34,))
STEP = 32                 # 2.8 degrees on a 4096-tick joint
TOLERANCE = 16            # 1.4 degrees for a measured maintenance pose
SETTLED_TICKS = 22        # within 2 degrees on a 4096-tick joint
SETTLE_SECONDS = 0.25
SETTLE_LOAD_PCT = 10      # only allow the extra six ticks on a lightly loaded joint
STILL_TICKS = 8
STILL_INTERVAL = 0.08
INTERVAL = 0.04           # minimum seconds between position samples during motion
STALL_SECONDS = 1.5
TIMEOUT = 120
SPEED = 200               # same register setting as a single Studio slider move


class PoseMove:
    def __init__(self, hal):
        self.hal = hal
        self.interrupted = asyncio.Event()
        self.handoff = False
        self.started = False
        self.deadline = time.monotonic() + TIMEOUT
        self.sample_started = 0.0
        self.settling = {}

    def interrupt(self, *, handoff=False):
        # When stop, release or relax takes over, it owns the final torque state.
        self.handoff |= handoff
        self.interrupted.set()

    def check(self):
        if self.interrupted.is_set():
            raise denied("姿势动作已中止")
        if time.monotonic() >= self.deadline:
            raise hardware("姿势动作超时，关节未全部到位")

    async def sample(self, limits):
        self.check()
        before = time.monotonic()
        snapshot = await self.hal.read_all()
        self.check()
        if time.monotonic() - before > 0.75:
            raise hardware("舵机位置回读超时")
        self.sample_started = before
        rows = snapshot.get("items") or []
        items = {row["id"]: row for row in rows}
        if len(items) != len(rows) or items.keys() != limits.keys():
            raise hardware("未收到完整的 15 颗舵机反馈")
        for sid, (lower, upper) in limits.items():
            pos = items[sid].get("pos")
            if type(pos) is not int or not lower <= pos <= upper:
                raise hardware(f"{sid} 号舵机位置 {pos} 超出单圈限位 {lower}–{upper}")
            if type(items[sid].get("torque")) is not bool:
                raise hardware(f"{sid} 号舵机缺少扭矩反馈")
        return items

    async def tick(self, interval):
        delay = self.sample_started + interval - time.monotonic()
        if delay > 0:
            try:
                await asyncio.wait_for(self.interrupted.wait(), delay)
            except asyncio.TimeoutError:
                pass
        self.check()

    def at_final_goal(self, sid, row, target, now):
        """Called only after the exact final goal was issued for this joint."""
        pos = row["pos"]
        error = abs(target - pos)
        speed, load = row.get("speed"), row.get("load")
        if not (error <= SETTLED_TICKS and type(speed) is int and speed == 0
                and type(load) in (float, int) and abs(load) <= SETTLE_LOAD_PCT):
            self.settling.pop(sid, None)
            return error <= TOLERANCE
        since, anchor, previous = self.settling.get(sid, (now, pos, now))
        if abs(pos - anchor) > 2 or now - previous > SETTLE_SECONDS / 2:
            since, anchor = now, pos
        self.settling[sid] = (since, anchor, now)
        return error <= TOLERANCE or now - since >= SETTLE_SECONDS

    async def run(self, goals):
        limits = {}
        for sid, target in goals.items():
            self.check()
            lower, upper = await self.hal.servo_pose_limits(sid)
            if not lower <= target <= upper:
                raise denied(f"{sid} 号姿势目标 {target} 超出舵机限位 {lower}–{upper}")
            limits[sid] = (lower, upper)
        initial = await self.sample(limits)
        await self.tick(STILL_INTERVAL)
        current = await self.sample(limits)
        for sid in goals:
            if abs(current[sid]["pos"] - initial[sid]["pos"]) > STILL_TICKS:
                raise denied(f"{sid} 号舵机仍在移动，请扶稳机体后再选择姿势")
        settled = set()
        try:
            for group in GROUPS:
                self.check()
                self.started = True  # even a failed enable may have powered part of this group
                # robotd preloads the measured position before enabling just these IDs.
                await self.hal.servo_torque(True, list(group))
                items = await self.sample(limits)
                items = await self.move_group(group, goals, limits, settled, items)
                settled.update(group)
        except Exception as exc:
            if not self.started or self.handoff:
                raise
            try:
                await self.hal.servo_torque(False)
            except Exception as release_error:
                raise hardware(f"{exc}；无法确认卸力：{release_error}") from exc
            raise hardware(f"{exc}；已全部卸力") from exc
        return {str(sid): row["pos"] for sid, row in items.items()}

    async def move_group(self, group, goals, limits, settled, items):
        last = {sid: items[sid]["pos"] for sid in group}
        best_error = {sid: abs(goals[sid] - last[sid]) for sid in group}
        last_progress = dict.fromkeys(group, time.monotonic())
        issued = set()
        drift_since = {}
        confirmations = 0
        while True:
            self.check()
            now = time.monotonic()
            for sid in (*settled, *group):
                if not items[sid]["torque"]:
                    raise hardware(f"{sid} 号舵机已失去保持扭矩")
            for sid in settled:
                actual = items[sid]["pos"]
                error = abs(goals[sid] - actual)
                if self.at_final_goal(sid, items[sid], goals[sid], now):
                    drift_since.pop(sid, None)
                elif error > STEP or now - drift_since.setdefault(sid, now) >= STALL_SECONDS:
                    raise hardware(f"{sid} 号舵机已偏离到位位置（实测 {actual}，姿势目标 {goals[sid]}）")

            next_goals = {}
            reached = not drift_since
            for sid in group:
                actual, target = items[sid]["pos"], goals[sid]
                error = abs(target - actual)
                if sid in issued and last[sid] == target and self.at_final_goal(sid, items[sid], target, now):
                    best_error[sid], last_progress[sid] = error, now
                    continue
                reached = False
                if error <= best_error[sid] - 2:
                    best_error[sid], last_progress[sid] = error, now
                if now - last_progress[sid] >= STALL_SECONDS:
                    row = items[sid]
                    raise hardware(f"{sid} 号舵机未跟上目标（实测 {actual}，指令 {last[sid]}，姿势目标 {target}，"
                                   f"速度读数 {row.get('speed')}，负载 {row.get('load')}%）")
                # Advance monotonically within one step of BOTH the last command and
                # the measured joint. A blocked joint cannot accumulate a larger goal.
                if target >= last[sid]:
                    goal = min(target, last[sid] + STEP, actual + STEP)
                    advance = goal > last[sid]
                else:
                    goal = max(target, last[sid] - STEP, actual - STEP)
                    advance = goal < last[sid]
                if (advance or sid not in issued) and abs(goal - actual) <= STEP:
                    next_goals[sid] = goal
            if next_goals:
                await self.hal.write_goal_batch(next_goals, SPEED)
                last.update(next_goals)
                issued.update(next_goals)
            confirmations = confirmations + 1 if reached else 0
            if confirmations == 2:
                return items
            await self.tick(INTERVAL)
            items = await self.sample(limits)
