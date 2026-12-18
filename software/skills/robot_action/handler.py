"""Translate spoken commands into motion intents.

The Agent checks the motion intent before dispatch and returns the controller
result. Other gestures use the existing SkillContext entry points.
"""
from __future__ import annotations

import re
import threading
import time

from zeluxd.errors import ZeluxError

# 顺序有讲究：更具体的说法放前面，避免"站起来"被"站"之类先命中
ACTIONS = [
    (("停下", "别动", "停住", "不许动"), "stop"),
    (("点个头", "点点头", "点头"), "nod"),
    (("摇个头", "摇摇头", "摇头"), "shake"),
    (("捡一下东西", "捡个东西", "捡东西", "拾取"), "ground_pick"),
    (("翻个跟头", "翻跟头", "翻一个跟头", "前滚翻", "向前滚一圈"), "roulade"),
    (("走两步", "往前走", "往前一点", "向前走"), "forward"),
    (("后退", "往后退", "退后"), "back"),
    (("转个圈", "转圈", "转一圈"), "spin"),
    (("坐下", "坐下来", "蹲下"), "sit"),
    (("站起来", "起身", "起立"), "stand"),
    (("趴下", "折叠", "收起来"), "fold"),
    (("抬个头", "抬起头", "抬头"), "look_up"),
]


def _kind(text):
    command = text.strip().rstrip("吧。！!？? ").removeprefix("请").removeprefix("帮我")
    if re.fullmatch(r"(?:前进|向前)(?:一下|两步)?", command):
        return "forward"
    if re.fullmatch(r"(?:翻滚|翻个滚|翻(?:个|一个)?(?:筋斗|跟斗))(?:一下)?", command):
        return "roulade"
    for keys, name in ACTIONS:
        if any(k in text for k in keys):
            return name
    return ""


def motion_intent(text, args):
    """Return the controller action, if this command uses the active driver."""
    kind = _kind(text)
    if not kind and "action" in args:
        kind = args["action"]
        if kind not in ("forward", "ground_pick", "roulade") or set(args) != {"action"}:
            raise ZeluxError("当前语音模型动作仅支持短程前进、拾取和单次翻滚。", "unsupported")
    return kind if kind in ("forward", "ground_pick", "roulade") else None


def run(ctx, text, args) -> dict:
    kind = _kind(text)
    if kind in ("ground_pick", "roulade"):
        return _said("当前后台未提供这个模型动作，请更新设备端。")
    if not kind:
        return _said("我能点头、摇头、走两步、转个圈、坐下、站起来。要哪个？", action="unknown")

    if kind == "stop":
        ctx.stop_motion()
        return _said("停了。", action="stop")

    speech = {
        "nod": "好，点个头。",
        "shake": "好，摇摇头。",
        "forward": "好，往前走两步。",
        "back": "好，往后退一点。",
        "spin": "好，转个圈。",
        "sit": "好，我坐下。",
        "stand": "好，我站起来。",
        "fold": "好，收起来了。",
        "look_up": "好，抬头看看。",
    }[kind]

    if kind == "forward":
        # ctx.move queues a timed velocity and sends zero when its timer ends.
        # Keep the original 950 ms window under one cancellable request.
        ctx.move(vx=0.15, ms=950)
    else:
        threading.Thread(target=_perform, args=(ctx, kind), daemon=True).start()
    return _said(speech, action=kind)


def _perform(ctx, kind: str) -> None:
    try:
        if kind == "nod":
            ctx.head(pitch=14, ms=220)
            time.sleep(0.36)
            ctx.head(pitch=-10, ms=220)
        elif kind == "shake":
            ctx.head(yaw=18, ms=260)
            time.sleep(0.42)
            ctx.head(yaw=-18, ms=260)
        elif kind == "look_up":
            ctx.head(pitch=10, ms=300)
        elif kind == "back":
            ctx.move(vx=-0.12, ms=500)
        elif kind == "spin":
            ctx.move(wz=0.6, ms=1200)
        elif kind == "sit":
            ctx.pose("sit")
        elif kind == "stand":
            ctx.pose("stand")
        elif kind == "fold":
            ctx.pose("fold")
    except ZeluxError as exc:
        # 站不起来、急停中、总线被占：说人话，别静默失败
        ctx.speak(exc.message)
    except Exception as exc:  # 动作线程不许把进程带崩
        ctx.log(f"动作 {kind} 失败：{type(exc).__name__}: {exc}", level="warning")


def _said(text: str, **data) -> dict:
    return {"speech": text, "data": data, "display": {"kind": "action", **data}}
