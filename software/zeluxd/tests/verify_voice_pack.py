"""Offline integration check with actual models, isolated state and an in-memory speaker.

Run as zelux: python -m zeluxd.tests.verify_voice_pack --state /var/lib/zelux
Optionally supply a real Mandarin wake recording with --wake-wav.
"""
import argparse
import asyncio
import io
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import wave

from zeluxd.host_audio_pcm import Converter
from zeluxd.modules.ai import Module


class Audio:
    def __init__(self):
        self.wav = b""

    async def play_wav(self, data, *, kind, on_started):
        self.wav = data
        on_started()

    def cancel(self, kind):
        pass

    def status(self):
        return {}


def mono16k(data):
    with wave.open(io.BytesIO(data), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("WAV input must contain signed 16-bit PCM")
        converter = Converter(wav.getframerate(), wav.getnchannels(), 16000, 1)
        return converter.convert(wav.readframes(wav.getnframes()))


async def wake_offset(runtime, pcm):
    data = pcm + bytes(32000)
    for pos in range(0, len(data), 2560):
        if await runtime.wake(data[pos:pos+2560], "小鸭小鸭", pos == 0, "sherpa-kws"):
            return min(pos + 2560, len(data))
    return None


async def verify(args, tmp):
    pack = args.state / "voice-pack/current"
    for name, rel in (("ZELUX_VOICE_MODELS", "models"), ("ZELUX_PIPER", "piper/piper"),
                      ("ZELUX_VOICE_PYTHON", "venv/bin/python")):
        if (pack / rel).exists():
            os.environ.setdefault(name, str(pack / rel))
    # No access to the installed Agent's ai.json, hardware topology, or cloud credentials.
    cfg = SimpleNamespace(state_dir=tmp, models_dir=args.state/"models",
                          skills_dir=Path(__file__).resolve().parents[2]/"skills", mode="linux")
    sink = Audio()
    hub = SimpleNamespace(audio=sink, log_line=lambda *a, **kw: None,
                          emit_event=lambda *a, **kw: None)
    mod = Module(SimpleNamespace(config=cfg, hal=None, hub=hub))
    mod.registry.load_all()
    runtime = mod.pipeline.runtime
    runtime.socket = tmp / "no-external-engine"
    try:
        await runtime._probe_engines()
        caps = mod.pipeline.capabilities(force=True)
        modes = {key: caps[key]["mode"] for key in ("asr", "tts", "wake")}
        print(json.dumps({"engines": modes, "errors": runtime.failures}, ensure_ascii=False), flush=True)
        if modes != {"asr": "sherpa", "tts": "sherpa", "wake": "sherpa-kws"}:
            raise RuntimeError("Required offline engines did not load")
        pids = [runtime.proc.pid, runtime._synth_proc.pid]
        await runtime.speak(sink, "现在几点", modes["tts"], "local-huayan", lambda _: None)
        question = mono16k(sink.wav)
        text = await runtime.recognize(question, "sherpa")
        route = mod.registry.match(text)
        print(json.dumps({"recognized": text, "route": route.skill.id if route else None}, ensure_ascii=False), flush=True)
        if not route or route.skill.id != "datetime":
            raise RuntimeError("The recognized utterance did not match the local time skill")
        reply = await mod.handle_text(text, conversation="voice-pack-test")
        await mod.pipeline.wait_silent()
        if reply["skill"] != "datetime" or route.skill.calls != 1 or not mono16k(sink.wav):
            raise RuntimeError("Expected one local time response and a nonempty spoken answer")
        negative = await wake_offset(runtime, question) is not None
        if args.wake_wav:
            wake_wav = args.wake_wav.read_bytes()
        else:
            await runtime.speak(sink, "小鸭小鸭", modes["tts"], "local-huayan", lambda _: None)
            wake_wav = sink.wav
        wake_pcm = mono16k(wake_wav)
        positive = await wake_offset(runtime, wake_pcm) is not None
        print(json.dumps({"answer": reply["speech"], "time_calls": route.skill.calls,
                          "wake_positive": positive, "wake_negative": negative,
                          "engine_pids": pids}, ensure_ascii=False), flush=True)
        if negative or not positive:
            raise RuntimeError("Unexpected keyword result for positive or negative WAV")
        # In a wake conversation ASR receives the audio following the keyword hit.
        # Join the two synthetic recordings with a short pause, then locate the hit
        # with the installed KWS model instead of assuming a known clip boundary.
        await runtime.speak(sink, "前进。", modes["tts"], "local-huayan", lambda _: None)
        utterance = wake_pcm + bytes(6400) + mono16k(sink.wav)
        offset = await wake_offset(runtime, utterance)
        if offset is None or offset >= len(utterance):
            raise RuntimeError("The wake keyword was not detected before the command ended")
        command = await runtime.recognize(utterance[offset:], "sherpa")
        route = mod.registry.match(command, spoken=True)
        print(json.dumps({"recognized_command": command}, ensure_ascii=False), flush=True)
        if not (route and route.skill.id == "robot_action"
                and route.skill.motion_intent(route.matched, route.args) == "forward"):
            raise RuntimeError("Offline ASR did not recognize the spoken forward command")
        if [runtime.proc.pid, runtime._synth_proc.pid] != pids:
            raise RuntimeError("Resident model process was replaced during verification")
    finally:
        await mod.pipeline.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("/var/lib/zelux"))
    parser.add_argument("--wake-wav", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    with TemporaryDirectory() as tmp:
        asyncio.run(verify(args, Path(tmp)))
