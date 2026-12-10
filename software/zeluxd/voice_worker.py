"""Resident CPU recognizer/synthesizer. Only the parent exchanges audio files/frames."""
import argparse
import array
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import wave


def first(directory, pattern):
    return str(next(iter(sorted(directory.glob(pattern))), ""))


def samples(data):
    pcm = array.array("h")
    pcm.frombytes(data)
    return [s / 32768.0 for s in pcm]


class Engines:
    def __init__(self, root, work):
        self.root = root
        self.work = work
        self.recognizer = None
        self.online = False
        self.tts = None
        self.kws = None
        self.stream = None
        self.keyword = ""
        self.ow = None

    @property
    def sherpa(self):
        import sherpa_onnx
        return sherpa_onnx

    def open_wake(self, chunk, reset):
        import numpy
        from openwakeword.model import Model
        if self.ow is None:
            model = first(self.root / "wake", "*.onnx") or first(self.root / "wake", "*.tflite")
            self.ow = Model(wakeword_models=[model], inference_framework=Path(model).suffix[1:])
        if reset:
            self.ow.reset()
        scores = self.ow.predict(numpy.frombuffer(base64.b64decode(chunk, validate=True), dtype="<i2"))
        return any(float(score) >= 0.65 for score in scores.values())

    def load_asr(self):
        if self.recognizer is None:
            d = self.root / "asr"
            models = {n: first(d, n + "*.onnx") for n in ("encoder", "decoder", "joiner")}
            self.online = all(models.values())
            if self.online:
                self.recognizer = self.sherpa.OnlineRecognizer.from_transducer(
                    tokens=str(d / "tokens.txt"), **models, num_threads=2,
                    sample_rate=16000, feature_dim=80, decoding_method="greedy_search")
            else:
                self.recognizer = self.sherpa.OfflineRecognizer.from_sense_voice(
                    model=first(d, "model*.onnx") or first(d, "*sense*onnx"), tokens=str(d / "tokens.txt"),
                    language="zh", use_itn=True, num_threads=2, provider="cpu")

    def asr(self, path):
        self.load_asr()
        with wave.open(path, "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                raise ValueError("识别输入需为 16 kHz 单声道 PCM")
            stream = self.recognizer.create_stream()
            stream.accept_waveform(16000, samples(wav.readframes(wav.getnframes())))
        if self.online:
            stream.accept_waveform(16000, [0.0] * 4800)
            stream.input_finished()
            while self.recognizer.is_ready(stream):
                self.recognizer.decode_stream(stream)
            return str(self.recognizer.get_result(stream)).strip()
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip()

    def load_tts(self):
        if self.tts is None:
            d = self.root / "tts"
            cfg = self.sherpa.OfflineTtsConfig()
            cfg.model.vits.model = first(d, "*.onnx")
            cfg.model.vits.tokens = str(d / "tokens.txt")
            cfg.model.num_threads = 2
            if cfg.validate() is False:
                raise ValueError("中文合成模型配置无效")
            self.tts = self.sherpa.OfflineTts(cfg)

    def synthesize(self, text, output):
        self.load_tts()
        exe = os.environ.get("ZELUX_PIPER_PHONEMIZE") or shutil.which("piper_phonemize")
        if not exe:
            raise ValueError("缺少中文 piper_phonemize")
        cmd = [exe, "--language", "cmn", "--json_input"]
        if os.environ.get("ZELUX_ESPEAK_DATA"):
            cmd.extend(["--espeak_data", os.environ["ZELUX_ESPEAK_DATA"]])
        result = subprocess.run(cmd, input=json.dumps({"text": text}) + "\n", capture_output=True,
                                text=True, encoding="utf-8", check=True, timeout=20)
        gen = self.sherpa.GenerationConfig()
        gen.phoneme_codepoints = [[ord(c) for c in json.loads(result.stdout)["phonemes"]]]
        gen.sid = 0
        gen.speed = 1.0
        audio = self.tts.generate("", gen)
        with wave.open(output, "wb") as wav:
            wav.setparams((1, 2, audio.sample_rate, 0, "NONE", ""))
            wav.writeframes(array.array("h", (min(32767, max(-32768, round(s * 32767)))
                                             for s in audio.samples)).tobytes())

    def _keywords_file(self, folder, label):
        for name in ("zelux-keywords.txt", "keywords.txt"):
            base = folder / name
            if not base.is_file():
                continue
            matching = [line for line in base.read_text("utf-8").splitlines()
                        if line.strip().split()[-1:] == ["@" + label]]
            if matching:
                break
        else:
            try:
                from pypinyin import lazy_pinyin, Style
            except ImportError as exc:
                raise ValueError("当前词表中没有该唤醒词，自定义中文唤醒词需要 pypinyin") from exc
            initials = sorted("zh ch sh b p m f d t n l g k h j q x r z c s y w".split(), key=len, reverse=True)
            tokens = []
            for syllable in lazy_pinyin(label, style=Style.TONE):
                initial = next((i for i in initials if syllable.startswith(i) and i != syllable), "")
                tokens.extend([initial, syllable[len(initial):]] if initial else [syllable])
            vocabulary = {line.split()[0] for line in (folder / "tokens.txt").read_text("utf-8").splitlines()
                          if line.split()}
            if not tokens or not set(tokens) <= vocabulary:
                raise ValueError("唤醒词包含模型词表以外的音节")
            matching = [" ".join([*tokens, "@" + label])]
        output = self.work / "keywords.txt"
        output.write_text("\n".join(matching) + "\n", encoding="utf-8")
        return str(output)

    def wake(self, chunk, label, reset):
        if self.kws is None or self.keyword != label:
            d = self.root / "wake"
            models = {n: first(d, n + "*.onnx") for n in ("encoder", "decoder", "joiner")}
            self.kws = self.sherpa.KeywordSpotter(
                tokens=str(d / "tokens.txt"), **models, keywords_file=self._keywords_file(d, label),
                num_threads=2, sample_rate=16000, feature_dim=80, keywords_score=2.2,
                keywords_threshold=0.07, num_trailing_blanks=1, provider="cpu")
            self.keyword = label
            reset = True
        if reset or self.stream is None:
            self.stream = self.kws.create_stream()
        self.stream.accept_waveform(16000, samples(base64.b64decode(chunk, validate=True)))
        while self.kws.is_ready(self.stream):
            self.kws.decode_stream(self.stream)
            hit = self.kws.get_result(self.stream)
            if hit:
                self.stream = None
                return True
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("work", type=Path)
    args = ap.parse_args()
    engine = Engines(args.root, args.work)
    for line in sys.stdin.buffer:
        try:
            req = json.loads(line)
            op = req["op"]
            if op == "probe_asr":
                engine.load_asr()
                data = {}
            elif op == "probe_tts":
                engine.load_tts()
                data = {}
            elif op == "asr":
                data = {"text": engine.asr(req["path"])}
            elif op == "tts":
                engine.synthesize(req["text"], req["output"])
                data = {}
            elif op == "wake":
                if req["mode"] == "openwakeword":
                    data = {"hit": engine.open_wake(req["samples"], req["reset"])}
                else:
                    data = {"hit": engine.wake(req["samples"], req["keyword"], req["reset"])}
            else:
                raise ValueError("未知语音操作")
            response = {"ok": True, **data}
        except Exception as exc:
            response = {"ok": False, "error": str(exc)[:400]}
        sys.stdout.buffer.write((json.dumps(response) + "\n").encode())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
