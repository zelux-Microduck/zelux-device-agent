"""ALSA playback controls for the mounted D1 HAT."""
from __future__ import annotations

import asyncio
import io
import math
import os
import re
import struct
import wave

from ..errors import ZeluxError


PCM = "PCM Playback Volume"
LINE_DAC = "Line DAC Playback Volume"
LINE_SWITCH = "Line Playback Switch"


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
