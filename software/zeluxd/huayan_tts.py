"""Resident Sherpa renderer for the verified Huayan medium Piper voice pack."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import wave


def load_model(source, data_dir, work):
    import sherpa_onnx

    # ONNX ModelProto.metadata_props (field 14). The upstream Sherpa export has
    # the same graph as the Piper pack, followed by these seven short entries.
    # Verify the derived files before loading them. Never edit the installed model.
    model = work / "huayan.onnx"
    shutil.copyfile(source, model)
    with model.open("ab") as out:
        for key, value in ((b"model_type", b"vits"), (b"comment", b"piper"), (b"language", b"Chinese"),
                           (b"voice", b"cmn"), (b"has_espeak", b"1"), (b"n_speakers", b"1"),
                           (b"sample_rate", b"22050")):
            entry = bytes([10, len(key)]) + key + bytes([18, len(value)]) + value
            out.write(bytes([114, len(entry)]) + entry)
    with model.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != "04234ec24907e9efa7e153669e07d4e0cf6d260adc005323aa929386dae53f86":
            raise ValueError("Unsupported Huayan model")
    config = json.loads(Path(str(source) + ".json").read_text(encoding="utf-8"))
    tokens = work / "tokens.txt"
    tokens.write_bytes("".join(f"{char} {ids[0]}\n" for char, ids in config["phoneme_id_map"].items()).encode())
    if hashlib.sha256(tokens.read_bytes()).hexdigest() != "2619c1a9de1bcf928162f40c583caf39368cfd6b2340c7bcad51dc634411ec36":
        raise ValueError("Unsupported Huayan token map")
    cfg = sherpa_onnx.OfflineTtsConfig()
    cfg.model.vits.model = str(model)
    cfg.model.vits.tokens = str(tokens)
    cfg.model.vits.data_dir = str(data_dir)
    cfg.model.num_threads = 2
    if not cfg.validate():
        raise ValueError("Invalid Huayan TTS configuration")
    return sherpa_onnx.OfflineTts(cfg)


def serve(model, data_dir):
    import numpy as np

    tts = None
    for line in sys.stdin:
        request = json.loads(line)
        path = Path(request["output_file"])
        if tts is None:
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                tts = load_model(model, data_dir, Path(tmp))
        audio = tts.generate(request["text"], sid=0, speed=1.0)
        pcm = np.clip(np.asarray(audio.samples) * 32767, -32768, 32767).astype("<i2")
        if not pcm.size:
            raise ValueError("Huayan returned no samples")
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, audio.sample_rate, 0, "NONE", ""))
            wav.writeframes(pcm.tobytes())
        print(path, flush=True)


if __name__ == "__main__":
    serve(Path(sys.argv[1]), Path(sys.argv[2]))
