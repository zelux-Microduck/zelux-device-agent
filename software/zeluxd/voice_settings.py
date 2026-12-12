"""Persist the physical voice and text-chat choices together in the Agent's AI store."""
import json
from pathlib import Path

from .errors import ZeluxError


LOCAL_URL = "http://127.0.0.1:18080/v1"
VOICES = {
    "local-huayan": "本地花颜",
    "local-duck": "本地鸭子",
    "edge-xiaoxiao": "zh-CN-XiaoxiaoNeural",
    "edge-xiaoyi": "zh-CN-XiaoyiNeural",
    "edge-yunxi": "zh-CN-YunxiNeural",
    "edge-yunjian": "zh-CN-YunjianNeural",
    "edge-yunxia": "zh-CN-YunxiaNeural",
    "edge-xiaobei": "zh-CN-liaoning-XiaobeiNeural",
    "edge-xiaoni": "zh-CN-shaanxi-XiaoniNeural",
    "edge-xiaoyu": "zh-TW-HsiaoYuNeural",
    "edge-zhiling": "zh-TW-HsiaoChenNeural",
}
STYLES = {"normal": "用亲切自然的语气。", "roast": "可以善意调侃事情，避免人身攻击；对求助温和回应。"}


def _read(root, name):
    path = Path(root) / (name + ".json")
    try:
        value = json.loads(path.read_text("utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def import_reference(root, saved):
    """Existing Agent settings take precedence. Never copy a masked credential."""
    if saved.get("voice_import_version") == 1:
        return {}
    presets = _read(root, "api-models")
    mode = _read(root, "local-ai-model").get("model")
    voice = _read(root, "voice-settings").get("voice")
    style = _read(root, "voice-style").get("style")
    wake = _read(root, "wakeword").get("keyword")
    if not any((presets, mode, voice, style, wake)):
        return {}
    patch = {}
    if voice in VOICES:
        patch["voice_id"] = voice
    if style in STYLES:
        patch["voice_style"] = style
    if isinstance(wake, str) and 2 <= len(wake) <= 30:
        patch["wake_keyword"] = wake
    by_id = presets.get("presets")
    if isinstance(by_id, dict):
        clean = {}
        for key, item in by_id.items():
            if isinstance(item, dict) and isinstance(key, str):
                clean[key] = {k: v for k, v in item.items()
                              if k in ("base_url", "model", "api_key", "name")
                              and isinstance(v, str) and v != "sk-***"}
        patch["cloud_presets"] = {**clean, **(saved.get("cloud_presets") or {})}
        active = clean.get(presets.get("active"))
        # Keep the key attached to the endpoint it was saved for. A partial existing
        # Agent config (for example, just api_key) still uses the Agent's defaults.
        if active and not any(saved.get(k) for k in ("base_url", "model", "api_key")):
            patch.update({k: v for k, v in active.items() if k in ("base_url", "model", "api_key")})
            patch["cloud_preset"] = presets["active"]
    if mode:
        patch["model_mode"] = "cloud" if mode == "api" else "local"
    # Real cloud credentials in the Agent's own file predate the import.
    if saved.get("api_key") and "model_mode" not in saved:
        patch.pop("model_mode", None)
    return {**{k: v for k, v in patch.items() if k not in saved or k == "cloud_presets"}, "voice_import_version": 1}


def voice_patch(cfg, args):
    patch = {}
    for key, allowed in (("model_mode", ("local", "cloud")), ("voice_id", VOICES), ("voice_style", STYLES)):
        if key in args:
            if not isinstance(args[key], str) or args[key] not in allowed:
                raise ZeluxError(f"{key} 选项无效", "invalid")
            patch[key] = args[key]
    if "local_model" in args:
        model = args["local_model"]
        if not isinstance(model, str) or not 1 <= len(model.strip()) <= 160:
            raise ZeluxError("本地模型名称无效", "invalid")
        patch["local_model"] = model.strip()
    if "cloud_fallback_local" in args:
        if not isinstance(args["cloud_fallback_local"], bool):
            raise ZeluxError("本地回退开关无效", "invalid")
        patch["cloud_fallback_local"] = args["cloud_fallback_local"]
    if "wake_enabled" in args:
        if not isinstance(args["wake_enabled"], bool):
            raise ZeluxError("唤醒开关无效", "invalid")
        patch["wake_enabled"] = args["wake_enabled"]
    if "adaptive_speech_threshold" in args:
        if not isinstance(args["adaptive_speech_threshold"], bool):
            raise ZeluxError("自适应收音开关无效", "invalid")
        patch["adaptive_speech_threshold"] = args["adaptive_speech_threshold"]
    if "wake_keyword" in args:
        label = args["wake_keyword"]
        if not isinstance(label, str) or not 2 <= len(label.strip()) <= 30 or not label.strip().isalnum():
            raise ZeluxError("唤醒词应为 2–30 个汉字或字母", "invalid")
        patch["wake_keyword"] = label.strip()
    requested = args.get("cloud_preset")
    if requested:
        presets = cfg.get("cloud_presets", {})
        item = presets.get(requested) if isinstance(requested, str) else None
        if not isinstance(item, dict):
            raise ZeluxError("云端预设不存在", "invalid")
        patch.update({k: item.get(k, "") for k in ("base_url", "model", "api_key")})
        patch["cloud_preset"] = requested
    return patch


def public_options(cfg):
    return {
        "model_mode": cfg.get("model_mode", "cloud"), "local_model": cfg.get("local_model", "local"),
        "cloud_fallback_local": cfg.get("cloud_fallback_local") is True,
        "voices": [{"id": k, "name": v} for k, v in VOICES.items()],
        "voice_id": cfg.get("voice_id", "local-huayan"), "voice_styles": list(STYLES),
        "voice_style": cfg.get("voice_style", "normal"), "wake_keyword": cfg.get("wake_keyword", "小鸭小鸭"),
        "wake_enabled": bool(cfg.get("wake_enabled")),
        "adaptive_speech_threshold": cfg.get("adaptive_speech_threshold") is True,
        "cloud_preset": cfg.get("cloud_preset", ""),
        "cloud_presets": [{"id": k, "name": v.get("name") or k} for k, v in cfg.get("cloud_presets", {}).items()],
    }
