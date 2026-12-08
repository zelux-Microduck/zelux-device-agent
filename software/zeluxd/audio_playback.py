"""Launch a media player on the selected ALSA PCM, or on the system output."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess


def start_player(command: list[str], device: str | None, *, stdin=None) -> subprocess.Popen:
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
    return subprocess.Popen(command, stdin=stdin, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env=env)
