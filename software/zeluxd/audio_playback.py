"""Launch a media player on the selected ALSA PCM, or on the system output."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def _player_output(command: list[str], device: str | None) -> tuple[list[str], dict[str, str] | None]:
    env = None
    if device is not None:
        player = Path(command[0]).name
        if player == "mpv":
            command = [command[0], "--no-config", f"--audio-device=alsa/{device}", *command[1:]]
        elif player == "aplay":
            command = [command[0], "-D", device, *command[1:]]
        elif player == "ffplay":
            # ffplay opens the SDL default. SDL2 and SDL3 use different ALSA hints.
            env = os.environ.copy()
            env.pop("SDL_AUDIO_DEVICE_NAME", None)
            env.update(SDL_AUDIODRIVER="alsa", AUDIODEV=device,
                       SDL_AUDIO_DRIVER="alsa", SDL_AUDIO_ALSA_DEFAULT_PLAYBACK_DEVICE=device)
        else:
            raise ValueError(f"{player} 无法指定 ALSA 输出")
    return command, env


def start_player(command: list[str], device: str | None, *, stdin=None) -> subprocess.Popen:
    command, env = _player_output(command, device)
    return subprocess.Popen(command, stdin=stdin, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env=env)


async def speak_espeak(text: str, device: str | None) -> bool:
    """Use the system speech engine, routing its WAV when a PCM is selected."""
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        return False

    async def run(*args, stdin=None, stdout=subprocess.DEVNULL, env=None):
        proc = await asyncio.create_subprocess_exec(*args, stdin=stdin, stdout=stdout,
                                                    stderr=subprocess.DEVNULL, env=env)
        try:
            return await asyncio.wait_for(proc.wait(), timeout=10) == 0
        finally:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()

    try:
        if device is None:
            return await run(exe, "-v", "zh", "--", text)
        with tempfile.TemporaryFile() as wav:
            if not await run(exe, "--stdout", "-v", "zh", "--", text, stdout=wav):
                raise RuntimeError("espeak 合成失败")
            wav.seek(0)
            command, env = _player_output(["aplay", "-q"], device)
            if not await run(*command, stdin=wav, env=env):
                raise RuntimeError(f"无法向所选扬声器播放语音（{device}）")
        return True
    except (OSError, TimeoutError) as exc:
        if device is None:
            return False
        raise RuntimeError(f"扬声器语音播放失败（{device}）：{exc}") from exc
