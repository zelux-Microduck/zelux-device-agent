"""Codec-free client for the resident speech engines and text-to-WAV fallback."""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import wave

from .audio_playback import _reap, render, speak_espeak
from .errors import ZeluxError
from .voice_settings import VOICES

# Raise pitch by 1.45x, compensate the tempo, then colour the Huayan voice.
_DUCK_FILTER = ("aresample=22050,asetrate=22050*1.45,atempo=1/1.45,aresample=22050,"
                "volume=-6dB,equalizer=f=2600:t=q:w=1.2:g=8,"
                "equalizer=f=350:t=q:w=1:g=-6,equalizer=f=5000:t=q:w=1.5:g=4")


class VoiceRuntime:
    def __init__(self, mod):
        self.mod = mod
        self.root, self.python, self.piper = self._paths()
        self.probe = {}
        self.failures = {}
        self._probe_task = None
        self._synth_proc = None
        self._synth_engine = None
        # At most 2 MiB of short local utterances. Keep generated speech in RAM.
        self._local_wavs: OrderedDict[tuple[str, str, str], bytes] = OrderedDict()
        self._synth_lock = asyncio.Lock()
        self._edge = False
        self._espeak = False
        self._rescan = asyncio.Event()
        self._edge_cli = None
        self.socket = Path(os.environ.get("ZELUX_VOICE_ENGINE_SOCKET", "/run/zelux-voice-engine/engine.sock"))
        self.proc = None
        self._work = None
        self._lock = asyncio.Lock()

    def _paths(self):
        pack = (Path(self.mod.config.state_dir) / "voice-pack/current").resolve()
        models = pack / "models"
        py = pack / "venv/bin/python"
        piper = pack / "piper/piper"
        return (Path(os.environ.get("ZELUX_VOICE_MODELS") or (models if models.is_dir() else self.mod.config.models_dir)),
                os.environ.get("ZELUX_VOICE_PYTHON") or (str(py) if py.is_file() else sys.executable),
                os.environ.get("ZELUX_PIPER") or (str(piper) if piper.is_file() else shutil.which("piper")))

    def _workdir(self):
        folder = Path(self.mod.config.state_dir) / "voice-work"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        return folder

    def capabilities(self, voice=None):
        cloud = (self.mod.cfg.get("asr") or {}).get("cloud") or {}
        asr = self.probe.get("asr") or ("cloud" if cloud.get("base_url") and cloud.get("api_key") else "none")
        voice = voice or self.mod.cfg.get("voice_id", "local-huayan")
        tts = self.probe.get("tts")
        if tts != "resident" and voice.startswith("edge-") and self._edge:
            tts = "edge"
        tts = tts or ("espeak" if self._espeak else "text")
        tts_reason = self.failures.get("tts", "")
        if voice == "local-duck":
            if tts not in ("piper", "sherpa", "resident"):
                tts, tts_reason = "text", "本地鸭子音色需要安装华妍离线语音包"
            elif not shutil.which("ffmpeg"):
                tts, tts_reason = "text", "本地鸭子音色需要 ffmpeg"
        return {"asr": {"mode": asr, "why": self.failures.get("asr") or ("缺少本地识别模型或云端识别配置" if asr == "none" else "")},
                "tts": {"mode": tts, "why": tts_reason},
                "wake": {"mode": self.probe.get("wake", "ptt"), "why": self.failures.get("wake", ""),
                         "label": self.mod.cfg.get("wake_keyword", "小鸭小鸭")}}

    def start(self):
        if self._probe_task is None or self._probe_task.done():
            self._probe_task = asyncio.create_task(self._probe_loop())

    async def _probe_loop(self):
        while True:
            self._rescan.clear()
            try:
                await self._probe_engines()
            except (OSError, ValueError, ZeluxError) as exc:
                self.mod.log.warning("语音能力探测失败：%s", exc)
            try:
                await asyncio.wait_for(self._rescan.wait(), 30)
            except TimeoutError:
                pass

    def keyword_changed(self):
        self.probe.pop("wake", None)
        self.failures.pop("wake", None)
        self._rescan.set()

    async def _probe_engines(self):
        paths = self._paths()
        if paths != (self.root, self.python, self.piper):
            if self.mod.pipeline.capture.session or self.mod.pipeline.speaking:
                return
            async with self._lock:
                async with self._synth_lock:
                    await self._close_worker()
                    if self._synth_proc:
                        await _reap(self._synth_proc)
                        self._synth_proc = None
                    self.root, self.python, self.piper = paths
                    self._synth_engine = None
                    self._local_wavs.clear()
                    self.probe.clear()
                    self.failures.clear()
        bundled_edge = Path(self.python).parent / "edge-tts"
        self._edge_cli = str(bundled_edge) if bundled_edge.is_file() else shutil.which("edge-tts")
        self._edge = bool((self._edge_cli or importlib.util.find_spec("edge_tts")) and shutil.which("ffmpeg"))
        self._espeak = bool(shutil.which("espeak-ng") or shutil.which("espeak"))
        resident = False
        if self.socket.is_socket():
            try:
                reply = await self.request("health", external=True)
                resident = reply.get("state") == "ready"
            except (OSError, ValueError, ZeluxError):
                pass
        if resident:
            self.probe.update(asr="resident", tts="resident")
            self.failures.pop("asr", None)
            self.failures.pop("tts", None)
        for name in ("asr", "tts", "wake"):
            if resident and name != "wake":
                continue
            folder = self.root / name
            models = sorted(folder.glob("*.onnx"))
            tokens = (folder / "tokens.txt").is_file()
            if name == "tts" and self.piper and any(Path(str(model)+".json").is_file() for model in models):
                # First load runs actual inference: an executable and a filename alone do not prove compatibility.
                if self.probe.get(name) == self._synth_engine and self._synth_proc and self._synth_proc.returncode is None:
                    continue
                engines = ["piper"]
                if (folder / "zh_CN-huayan-medium.onnx") in models and (Path(self.piper).parent / "espeak-ng-data").is_dir():
                    engines.insert(0, "sherpa")
                for engine in engines:
                    try:
                        with tempfile.TemporaryDirectory(dir=self._workdir()) as tmp:
                            await self._render_local("好", Path(tmp)/"probe.wav", engine)
                        self.probe[name] = engine
                        self.failures.pop(name, None)
                        break
                    except (OSError, ValueError, ZeluxError, EOFError, wave.Error, TimeoutError) as exc:
                        self.failures[name] = str(exc)
                        self.mod.log.warning("本地合成器 %s 探测失败：%s", engine, exc)
                if self._synth_proc and self._synth_proc.returncode is None:
                    continue
            valid = bool(tokens and models)
            transducer = all(any(folder.glob(k + "*.onnx")) for k in ("encoder", "decoder", "joiner"))
            mode = "sherpa"
            if name == "asr":
                valid = valid and (transducer or any(m.name.startswith("model") or "sense" in m.name for m in models))
            elif name == "tts":
                valid = valid and bool(os.environ.get("ZELUX_PIPER_PHONEMIZE") or shutil.which("piper_phonemize"))
            else:
                mode = "sherpa-kws" if transducer and tokens else "openwakeword"
                valid = bool(models or list(folder.glob("*.tflite")))
            if not valid:
                self.probe.pop(name, None)
                continue
            # A repeated KWS probe must not reset a live wake stream.
            if self.probe.get(name) == mode and self.proc and self.proc.returncode is None:
                continue
            try:
                if name == "wake":
                    await self.wake(b"\0"*2560, self.mod.cfg.get("wake_keyword", "小鸭小鸭"), True, mode)
                else:
                    await self.request("probe_" + name)
                self.probe[name] = mode
                self.failures.pop(name, None)
            except (OSError, ValueError, ZeluxError, TimeoutError) as exc:
                self.probe.pop(name, None)
                self.failures[name] = str(exc)

    async def _render_local(self, text, path, engine="piper"):
        async with self._synth_lock:
            if self._synth_proc and self._synth_engine != engine:
                await _reap(self._synth_proc)
                self._synth_proc = None
            if not self._synth_proc or self._synth_proc.returncode is not None:
                models = sorted((self.root / "tts").glob("*.onnx"))
                model = next((m for m in models if Path(str(m) + ".json").is_file()), None)
                if not model:
                    raise ZeluxError("缺少 Piper 中文模型和同名 .onnx.json", "not_ready")
                command = [self.piper, "--model", str(model), "--json-input", "--quiet"]
                if engine == "sherpa":
                    command = [self.python, "-I", str(Path(__file__).with_name("huayan_tts.py")),
                               str(self.root / "tts/zh_CN-huayan-medium.onnx"),
                               str(Path(self.piper).parent / "espeak-ng-data")]
                cpus = os.environ.get("ZELUX_PIPER_CPUS")
                if cpus:
                    launcher = Path(__file__).with_name("piper_cpu.py")
                    command = [sys.executable, "-I", "-S", str(launcher), cpus, *command]
                self._synth_proc = await asyncio.create_subprocess_exec(
                    *command,
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=None if cpus else asyncio.subprocess.DEVNULL,
                )
                self._synth_engine = engine
            proc = self._synth_proc
            try:
                proc.stdin.write((json.dumps({"text": text, "output_file": str(path)}) + "\n").encode())
                await proc.stdin.drain()
                reply = await asyncio.wait_for(proc.stdout.readline(), 40)
                if os.fsdecode(reply).strip() != str(path):
                    raise ZeluxError(f"{engine} 没有确认 WAV 输出", "failed")
                # The CLI prints its acknowledgment immediately before closing the WAV file.
                for retry in range(3):
                    try:
                        with wave.open(str(path), "rb") as wav:
                            if wav.getnframes() > 0:
                                return
                    except (EOFError, wave.Error):
                        pass
                    await asyncio.sleep(.01)
                raise ZeluxError(f"{engine} 未生成音频", "failed")
            except BaseException:
                await _reap(proc)
                self._synth_proc = None
                raise

    async def _close_worker(self):
        proc, self.proc = self.proc, None
        if proc and proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.communicate()
        if self._work:
            self._work.cleanup()
            self._work = None

    async def close(self):
        self._local_wavs.clear()
        if self._probe_task:
            self._probe_task.cancel()
            await asyncio.gather(self._probe_task, return_exceptions=True)
            self._probe_task = None
        self.probe.clear()
        if self._synth_proc:
            await _reap(self._synth_proc)
            self._synth_proc = None
        async with self._lock:
            await self._close_worker()

    async def request(self, op, *, external=False, **args):
        data = (json.dumps({"op": op, **args}) + "\n").encode()
        if external:
            reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(self.socket)), 2)
            try:
                writer.write(data)
                await writer.drain()
                line = await asyncio.wait_for(reader.readline(), 45)
            finally:
                writer.close()
                await writer.wait_closed()
        else:
            async with self._lock:
                if not self.proc or self.proc.returncode is not None:
                    await self._close_worker()
                    self._work = tempfile.TemporaryDirectory(dir=self._workdir())
                    self.proc = await asyncio.create_subprocess_exec(
                        self.python, str(Path(__file__).with_name("voice_worker.py")),
                        str(self.root), self._work.name,
                        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                try:
                    self.proc.stdin.write(data)
                    await self.proc.stdin.drain()
                    line = await asyncio.wait_for(self.proc.stdout.readline(), 45)
                    if not line:
                        raise ZeluxError("语音引擎退出，请检查模型和运行时", "unavailable")
                except (asyncio.CancelledError, OSError, TimeoutError, ZeluxError):
                    await self._close_worker()
                    raise
        try:
            result = json.loads(line)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ZeluxError("语音引擎返回了无效响应", "failed") from exc
        if not result.get("ok"):
            raise ZeluxError(str(result.get("error") or "语音引擎失败"), "failed")
        return result

    async def recognize(self, pcm, mode):
        with tempfile.TemporaryDirectory(dir=self._workdir()) as tmp:
            path = Path(tmp) / "question.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(pcm)
            reply = await self.request("asr", external=mode == "resident", path=str(path))
            return str(reply.get("text", "")).strip()

    async def wake(self, pcm, keyword, reset, mode):
        result = await self.request("wake", keyword=keyword, reset=reset, mode=mode,
                                    samples=base64.b64encode(pcm).decode("ascii"))
        return result["hit"]

    async def speak(self, audio, text, mode, voice, on_started):
        if mode == "text":
            if voice == "local-duck":
                raise ZeluxError(self.capabilities(voice)["tts"]["why"] or "本地鸭子音色不可用", "unavailable")
            return "text"
        if audio is None:
            raise ZeluxError("主控音频服务不可用", "unavailable")
        if mode == "espeak":
            # The fallback writes WAV to stdout and uses the same host playback path.
            await speak_espeak(text, audio, on_started=lambda: on_started(mode))
            return mode
        local_renderer = mode == "piper" or (mode == "sherpa" and self._synth_engine == "sherpa")
        rendering_at = time.monotonic()
        cache_key = (mode, voice, text) if local_renderer and len(text) <= 48 else None
        if cache_key in self._local_wavs:
            self._local_wavs.move_to_end(cache_key)
            self.mod.log.info("voice.tts wav_ready engine=%s cached=true render_ms=0", mode)
            await audio.play_wav(self._local_wavs[cache_key], kind="speech", on_started=lambda: on_started(mode))
            return mode
        with tempfile.TemporaryDirectory(dir=self._workdir()) as tmp:
            path = Path(tmp) / "answer.wav"
            if local_renderer:
                await self._render_local(text, path, mode)
            elif mode in ("sherpa", "resident"):
                await self.request("tts", external=mode == "resident", text=text,
                                   output=str(path), voice="local-huayan" if voice == "local-duck" else voice)
            elif mode == "edge":
                mp3 = Path(tmp) / "answer.mp3"
                try:
                    variant = {"pitch": "+45Hz", "rate": "-12%"} if voice == "edge-zhiling" else {}
                    if self._edge_cli:
                        await render([self._edge_cli, "--voice", VOICES[voice], "--text", text,
                                      "--write-media", str(mp3), *(f"--{k}={v}" for k, v in variant.items())],
                                     timeout=15)
                    else:
                        import edge_tts
                        synth = edge_tts.Communicate(text, VOICES[voice], **variant)
                        await asyncio.wait_for(synth.save(str(mp3)), 15)
                    await render([shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-i", str(mp3),
                                  "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(path)])
                except Exception:
                    fallback = self.capabilities("local-huayan")["tts"]["mode"]
                    if fallback == "text":
                        raise ZeluxError("在线音色不可用，本机没有安装离线合成", "unavailable") from None
                    return await self.speak(audio, text, fallback, "local-huayan", on_started)
            if voice == "local-duck":
                colored = Path(tmp) / "duck.wav"
                await render(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-af", _DUCK_FILTER,
                              "-c:a", "pcm_s16le", str(colored)])
                path = colored
            wav = path.read_bytes()
            self.mod.log.info("voice.tts wav_ready engine=%s cached=false render_ms=%d",
                              mode, round((time.monotonic() - rendering_at) * 1000))
            if cache_key is not None and len(wav) <= 256 * 1024:
                self._local_wavs[cache_key] = wav
                if len(self._local_wavs) > 8:
                    self._local_wavs.popitem(last=False)
            await audio.play_wav(wav, kind="speech", on_started=lambda: on_started(mode))
            return mode
