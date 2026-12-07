"""ALSA playback controls for the mounted D1 HAT."""
from __future__ import annotations

import asyncio
import io
import json
import math
import os
import re
import stat
import struct
import wave

from ..errors import ZeluxError


PCM = "PCM Playback Volume"
LINE_DAC = "Line DAC Playback Volume"
LINE_SWITCH = "Line Playback Switch"
DEPLOYMENT_REASONS = {
    "queued": "等待系统准备 D1 扬声器。",
    "preparing": "系统正在准备 D1 扬声器驱动和音频配置。",
    "reboot_required": "扬声器驱动已准备好。请固定机器人、断开舵机电源后重启主控。",
    "error": "D1 扬声器部署失败。",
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
    """Read the image's boot-local deployment result. Earlier images expose ALSA directly."""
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


async def alsa(*command, audio=None):
    try:
        child = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.PIPE if audio is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "LC_ALL": "C"},
        )
    except OSError as exc:
        raise ZeluxError(f"无法运行 {command[0]}：{exc.strerror}", "unavailable") from None
    try:
        output, error = await asyncio.wait_for(child.communicate(audio), timeout=3)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
        if child.returncode is None:
            try:
                child.kill()
            except ProcessLookupError:
                pass
        await child.wait()
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise ZeluxError("声卡操作超时，请刷新状态", "unavailable") from None
    if child.returncode:
        reason = error.decode(errors="replace").strip().splitlines()
        raise ZeluxError(reason[-1] if reason else "声卡操作失败", "unavailable")
    return output.decode(errors="replace")


async def mixer(action, control, *values):
    return await alsa("amixer", "-c", "aic3104", action, f"name={control}", *values)


async def mixer_values(control, pattern):
    output = await mixer("cget", control)
    match = re.search(rf"^\s*: values=({pattern}),({pattern})\s*$", output, re.MULTILINE)
    if not match:
        raise ZeluxError(f"无法读取声卡控件 {control}", "unavailable")
    return match.groups()


async def state():
    pcm = tuple(map(int, await mixer_values(PCM, r"\d{1,3}")))
    dac = tuple(map(int, await mixer_values(LINE_DAC, r"\d{1,3}")))
    switches = await mixer_values(LINE_SWITCH, "on|off")
    if any(value > 127 for value in pcm) or any(value > 118 for value in dac):
        raise ZeluxError("声卡控件超出 D1 档案支持的范围", "unavailable")
    volume = None
    if pcm[0] == pcm[1]:
        volume = max(1, round(100 * 10 ** ((pcm[0] - 127) / 40))) if pcm[0] else 0
    return {
        "available": True,
        "volume": volume,
        "muted": switches == ("off", "off"),
        "line_balanced": switches[0] == switches[1],
        "can_test": switches == ("on", "on") and all(pcm) and all(dac),
    }


def test_tone():
    sample_rate = 48000
    note_frames = sample_rate * 320 // 1000
    fade_frames = sample_rate // 100
    silence = bytes((sample_rate // 10) * 4)
    samples = bytearray(silence)
    for frequency, level in ((440, 0.08), (880, 0.14), (1320, 0.20)):
        for index in range(note_frames):
            envelope = min(index, note_frames - 1 - index, fade_frames) / fade_frames
            value = round(32767 * level * envelope * math.sin(2 * math.pi * frequency * index / sample_rate))
            samples.extend(struct.pack("<hh", value, value))
        samples.extend(silence)
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((2, 2, sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes(samples)
    return output.getvalue()


async def command(op, args):
    if op == "speaker_volume":
        percent = args.get("volume")
        if type(percent) is not int or not 0 <= percent <= 100:
            raise ZeluxError("音量必须是 0 到 100 的整数", "denied")
    if op == "speaker_mute" and type(args.get("muted")) is not bool:
        raise ZeluxError("必须明确指定静音状态", "denied")
    try:
        current = await state()
    except ZeluxError as exc:
        if op == "speaker_status":
            return {"available": False, "reason": exc.message}
        raise
    if op == "speaker_volume":
        if percent == 0:
            await mixer("cset", LINE_SWITCH, "off,off")
        else:
            raw = round(127 + 40 * math.log10(percent / 100))
            await mixer("cset", PCM, f"{raw},{raw}")
    elif op == "speaker_mute":
        switches = "off,off" if args["muted"] else "on,on"
        await mixer("cset", LINE_SWITCH, switches)
    elif op == "speaker_test":
        if not current["can_test"]:
            raise ZeluxError("请先取消静音并检查 Line DAC 和 PCM 状态", "not_ready")
        await alsa("aplay", "-q", "-D", "plughw:CARD=aic3104,DEV=0", audio=test_tone())
        return {**current, "test_played": True}
    else:
        return current
    return await state()
