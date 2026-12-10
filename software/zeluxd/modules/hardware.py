"""Resolve HAT bindings from board profiles. The fan service owns PWM outputs."""
from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
import os
from pathlib import Path
import secrets
import tempfile
import time

from .base import BaseModule
from . import hat_speaker
from ..errors import ZeluxError
from ..hal.radxa_fan import FanUnavailable


def hardware_lock(ctx):
    owner = getattr(ctx, "hub", None) or ctx
    if not hasattr(owner, "hardware_config_lock"):
        owner.hardware_config_lock = asyncio.Lock()
    return owner.hardware_config_lock


async def playback_device(ctx) -> str | None:
    """Resolve media output from the applied topology. None selects system audio."""
    if getattr(ctx.config, "mode", None) == "sim":
        return None
    hardware = ctx.hub.modules.get("hardware")
    if hardware is None:
        raise ZeluxError("硬件模块不可用，无法确认当前播放设备", "unavailable")
    async with hardware_lock(ctx):
        return await hardware._speaker("playback_device", {})


async def audio_route(ctx, direction):
    hardware = ctx.hub.modules.get("hardware")
    if hardware is None:
        raise ZeluxError("硬件模块尚未就绪", "not_ready")
    async with hardware_lock(ctx):
        if direction == "playback":
            device = await hardware._speaker("playback_device", {})
            return {"device": device, "rate": 48000, "channels": 2} if device else None
        if direction == "capture":
            return await hardware._capture("open")
    raise ValueError(f"unknown audio direction {direction!r}")


def load_catalog(config):
    installed = Path("/usr/local/lib/zelux/hardware_catalog.py")
    development = Path(__file__).resolve().parents[4] / "zelux-device-image/overlay/usr/local/lib/zelux/hardware_catalog.py"
    path = Path(getattr(config, "hardware_catalog_lib", installed if installed.exists() else development))
    spec = importlib.util.spec_from_file_location("zelux_hardware_catalog", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def atomic_json(path, data):
    path = Path(path)
    if path.is_symlink() or any(p.is_symlink() for p in path.parents):
        raise ZeluxError("硬件配置路径不能是符号链接", "denied")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".hardware-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


async def check_pwm_switch(driver, board, pin_id, op):
    """Protect enabled fan inventory, including instances with no exported PWM."""
    if op not in ("preview", "apply", "rollback") or not board:
        return
    headers = (board.get("profile") or {}).get("headers", {})
    resources = {pin["pwm_pin_id"]: pin.get("pwm_channel_of", pin["pwm_pin_id"])
                 for header in headers.values() for pin in header.values() if pin.get("pwm_pin_id")}
    if pin_id not in resources:
        return
    peers = {pin for pin, channel in resources.items() if channel == resources[pin_id] and pin != pin_id}
    if not peers:
        return
    instances = (await driver.refresh()).get("inventory", {}).get("instances")
    if not isinstance(instances, list):
        raise ZeluxError("无法核验共享 PWM 通道的风扇清单", "unavailable")
    # A rollback removes the selected boot route. An apply replaces its peers.
    displaced = {pin_id} if op == "rollback" else peers
    legacy = []
    for item in instances:
        if not item.get("enabled"):
            continue
        if item.get("pwm_pin") in displaced:
            raise ZeluxError(f"风扇 {item['id']} 已启用并使用此共享 PWM 通道，请先禁用该实例", "resource_busy")
        if item.get("pwm_pin") not in resources:
            legacy.append(item)
    if legacy:
        pins = (await driver.pwm_setup("status")).get("pwm_setup", {}).get("mapped_pins", [])
        target = next((p for p in pins if p.get("id") == pin_id), {})
        for item in legacy:
            pwm = item.get("pwm") or {}
            if all(target.get(key) is None or pwm.get(key) is None or target[key] == pwm[key]
                   for key in ("chip", "channel")):
                raise ZeluxError(f"已启用的风扇 {item['id']} 可能使用此共享 PWM 通道，请先禁用该实例", "resource_busy")


class Module(BaseModule):
    name = "hardware"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.path = Path(getattr(self.config, "topology_path", self.config.state_dir / "hardware-topology.json"))
        self.root = Path(getattr(self.config, "hardware_root", "/"))
        source = Path(__file__).resolve().parents[4] / "zelux-device-image/profiles"
        self.boards = Path(getattr(self.config, "board_profiles", "/usr/share/zelux/boards" if Path("/usr/share/zelux/boards").exists() else source / "boards"))
        self.hats = Path(getattr(self.config, "hat_profiles", "/usr/share/zelux/hats" if Path("/usr/share/zelux/hats").exists() else source / "hats"))
        self.tokens = {}
        self.input_path = self.config.state_dir / "audio-input.json"
        self.speaker_notification_error = None
        self.cached = {"board": {"state": "identity_unavailable", "name": "正在检测主控", "id": None,
                                 "status": "unknown", "compatible": [], "fingerprint": ""}}

    async def start(self):
        try:
            self.cached = await self.status()
            if self.path.exists() and getattr(self.config, "mode", None) != "sim":
                self.speaker_notification_error = hat_speaker.notify_deployment(self.root)
        except Exception as exc:
            self.cached = {"board": {"state": "identity_unavailable", "name": "无法检测主控", "id": None,
                                     "status": "unknown", "compatible": [], "fingerprint": "", "reason": str(exc)}}

    def state(self):
        return {"hardware": self.cached}

    def _stored(self):
        if not self.path.exists():
            return {"schema": "zelux.hardware-topology/v1", "hats": [], "bindings": []}
        if self.path.is_symlink():
            raise ZeluxError("拓扑路径不能是符号链接", "denied")
        data = json.loads(self.path.read_text("utf-8"))
        if not isinstance(data, dict) or data.get("schema") != "zelux.hardware-topology/v1":
            raise ZeluxError("已保存的拓扑损坏；保留文件，不自动重置", "invalid_topology")
        return data

    def _logical(self, stored):
        return {key: copy.deepcopy(stored.get(key, [] if key != "schema" else "zelux.hardware-topology/v1"))
                for key in ("schema", "hats", "bindings")}

    def _driver(self):
        driver = getattr(self.hal, "fan", None)
        if driver is None:
            raise ZeluxError("风扇服务不可用", "unavailable")
        return driver

    def require_detected_board(self):
        catalog = load_catalog(self.config)
        try:
            board = catalog.detect_board(self.boards, self.root)
            catalog.require_board(board)
            return board
        except ValueError as exc:
            raise ZeluxError(str(exc), "not_ready") from None

    def is_bound(self, device_id):
        return any(binding["device_id"] == device_id for binding in self._stored().get("bindings", []))

    async def status(self, *, include_runtime=True):
        catalog = load_catalog(self.config)
        board = catalog.detect_board(self.boards, self.root)
        profiles = catalog.hat_catalog(self.hats)
        stored = self._stored()
        error, resolved = "", []
        try:
            resolved = catalog.resolve_topology(board, profiles, self._logical(stored))
            if stored.get("board_fingerprint") and stored["board_fingerprint"] != board["fingerprint"]:
                raise ValueError("主控身份或档案已变化，接口绑定需重新预检")
        except ValueError as exc:
            error = str(exc)
        if include_runtime and resolved and not error:
            try:
                setup = (await self._driver().pwm_setup("status")).get("pwm_setup", {})
                for route in resolved:
                    try:
                        route["runtime"] = catalog.runtime_route(route, setup.get("mapped_pins", []), self.root)
                        route["ready"] = True
                    except ValueError as exc:
                        route.update(ready=False, reason=str(exc))
            except Exception as exc:
                for route in resolved:
                    route.update(ready=False, reason=str(exc))
        draft_path = self.path.with_name("hardware-draft.json")
        draft = json.loads(draft_path.read_text("utf-8")) if draft_path.exists() else None
        return {"board": board, "catalog": profiles, "topology": self._logical(stored), "draft": draft,
                "revision": catalog.fingerprint(stored), "resolved": resolved,
                "binding_error": error, "pending_operation": self.path.with_name("hardware-operation.json").exists()}

    async def _plan(self, request):
        if not isinstance(request, dict) or set(request) - {"topology", "fan", "electrical_confirmed"}:
            raise ZeluxError("无效请求；主控身份是只读字段", "denied")
        catalog = load_catalog(self.config)
        status = await self.status(include_runtime=False)
        try:
            resolved = catalog.resolve_topology(status["board"], status["catalog"], request.get("topology"))
        except (ValueError, TypeError, KeyError) as exc:
            raise ZeluxError(str(exc), "invalid_topology") from None
        if status["pending_operation"]:
            raise ZeluxError("前次操作结果尚未确认，请先只读核对/协调", "outcome_unknown")
        # A display-name edit changes no wiring or outputs and requires no fan service.
        topology = request["topology"]
        old = status["topology"]
        if (not status["binding_error"] and topology["hats"] != old["hats"]
                and topology["bindings"] == old["bindings"]
                and [{k: v for k, v in h.items() if k != "name"} for h in topology["hats"]]
                == [{k: v for k, v in h.items() if k != "name"} for h in old["hats"]]):
            plan = {"board": status["board"], "revision": status["revision"], "topology": topology,
                    "resolved": resolved, "actions": [], "inventory": {}}
            return plan, catalog.fingerprint(plan)
        inventory, pins = {}, []
        if resolved or status["topology"]["bindings"]:
            driver = self._driver()
            inventory = (await driver.refresh()).get("inventory", {})
        if resolved:
            setup = (await driver.pwm_setup("status")).get("pwm_setup", {})
            pins = setup.get("mapped_pins", [])
        if (resolved or status["topology"]["bindings"]) and not isinstance(inventory.get("instances"), list):
            raise ZeluxError("风扇服务未返回实例清单，请刷新后重试", "unavailable")
        instances = inventory.get("instances", [])
        actions = []
        requested_ids = {r["device_id"] for r in resolved}
        if len(requested_ids - {item["id"] for item in instances}) > 1:
            raise ZeluxError("请逐个新增风扇，为每个实例确认电气参数", "denied")
        for old in status["topology"]["bindings"]:
            if old["device_id"] not in requested_ids:
                instance = next((i for i in instances if i["id"] == old["device_id"]), None)
                if instance and instance.get("enabled") is not False:
                    raise ZeluxError("先显式禁用风扇并确认散热保障，才能解绑或删除 HAT", "resource_busy")
        claimed_pins, claimed_channels, claimed_gpios = set(), set(), set()
        for route in resolved:
            try:
                runtime = catalog.runtime_route(route, pins, self.root)
            except ValueError as exc:
                raise ZeluxError(str(exc), "not_ready", pin_id=route["pwm_pin_id"]) from None
            mapping = {key: runtime["pwm"][key] for key in ("chip", "channel")}
            tach_gpio = runtime["tach_gpio"]
            pin = {"id": runtime["pwm_pin"], **mapping}
            existing = next((i for i in instances if i.get("id") == route["device_id"]), None)
            if existing:
                if (existing.get("pwm_pin") != pin["id"] or
                        any(existing.get("pwm", {}).get(k) != v for k, v in mapping.items() if k != "pin_id") or
                        existing.get("tach_gpio") != tach_gpio):
                    raise ZeluxError("旧实例接线不一致；禁止关联时修改硬件，请先保留旧配置并单独迁移", "mapping_mismatch")
                actions.append({"action": "associate", "instance": existing})
            else:
                params = request.get("fan")
                if not isinstance(params, dict) or set(params) - {"name", "active_low", "period_ns", "pulses_per_rev"}:
                    raise ZeluxError("新增风扇需要名称、明确极性、周期和每转脉冲", "denied")
                if (not isinstance(params.get("name"), str) or not 1 <= len(params["name"]) <= 64 or
                        type(params.get("active_low")) is not bool or type(params.get("period_ns")) is not int or
                        not 1000 <= params["period_ns"] <= 10000000 or type(params.get("pulses_per_rev")) is not int or
                        not 1 <= params["pulses_per_rev"] <= 16):
                    raise ZeluxError("风扇参数无效，不能猜测极性或周期", "denied")
                driver_id = (getattr(driver, "driver_id", None) or
                             getattr(self.hal, "driver_report", {}).get("fan", {}).get("loaded"))
                if not driver_id:
                    raise ZeluxError("风扇驱动没有提供实例标识，请检查设备驱动包", "unavailable")
                actions.append({"action": "create_disabled", "instance": {
                    "id": route["device_id"], "driver_id": driver_id, "enabled": False,
                    "pwm": mapping, "pwm_pin": pin["id"], "tach_gpio": tach_gpio, **params}})
            if route["tach"] and "tach_pwm_pin_ids" not in runtime:
                raise ZeluxError("请更新主控档案组件以核验测速引脚占用", "not_ready")
            tach_pin_ids = runtime.get("tach_pwm_pin_ids", [])
            tach_channels = {(p["chip"], p["channel"]) for p in pins
                             if p.get("id") in tach_pin_ids and p.get("chip") is not None and p.get("channel") is not None}
            resource_pins = {pin["id"], *tach_pin_ids}
            resource_channels = {(pin["chip"], pin["channel"]), *tach_channels}
            if (claimed_pins & resource_pins or claimed_channels & resource_channels
                    or tach_gpio is not None and tach_gpio in claimed_gpios):
                raise ZeluxError(f"{route['connector']} 与同一拓扑中的其他接口占用相同资源", "resource_busy")
            claimed_pins.update(resource_pins)
            claimed_channels.update(resource_channels)
            if tach_gpio is not None:
                claimed_gpios.add(tach_gpio)
            for other in instances:
                if other.get("id") == route["device_id"]:
                    continue
                other_pwm = other.get("pwm", {})
                if ((other_pwm.get("chip"), other_pwm.get("channel")) in resource_channels or
                        other.get("pwm_pin") in resource_pins or
                        (tach_gpio is not None and other.get("tach_gpio") == tach_gpio)):
                    raise ZeluxError(f"{route['connector']} 物理资源已被其他风扇占用（含已禁用实例）", "resource_busy")
        if resolved and request.get("electrical_confirmed") is not True:
            raise ZeluxError("请核对 HAT 实物和所选接口的电气连接", "denied")
        plan = {"board": status["board"], "revision": status["revision"], "topology": request["topology"],
                "resolved": resolved, "actions": actions, "inventory": inventory}
        return plan, catalog.fingerprint(plan)

    async def validate_instance(self, instance):
        """Called on every bound fan enable/update, not merely at creation."""
        status = await self.status()
        binding = next((b for b in status["topology"]["bindings"] if b["device_id"] == instance.get("id")), None)
        if not binding:
            return
        if status["binding_error"] or status["pending_operation"]:
            raise ZeluxError(status["binding_error"] or "拓扑操作结果尚未确认", "not_ready")
        route = next(r for r in status["resolved"] if r["device_id"] == instance["id"])
        if instance.get("pwm_pin") != route["pwm_pin_id"]:
            raise ZeluxError(f"已绑定 {route['connector']} 的实例不能改成其他引脚；先禁用并解绑", "mapping_mismatch")
        # Reuse complete read-only association checks for current kernel resources.
        await self._plan({"topology": status["topology"], "electrical_confirmed": True})
        current = next(i for i in (await self._driver().refresh())["inventory"]["instances"] if i["id"] == instance["id"])
        if any((instance.get("pwm") or {}).get(k) != (current.get("pwm") or {}).get(k) for k in ("chip", "channel")):
            raise ZeluxError("接口绑定期间不能修改 PWM 通道；先禁用并解绑", "mapping_mismatch")
        for key in ("pwm_pin", "tach_gpio", "active_low", "period_ns", "pulses_per_rev"):
            if instance.get(key) != current.get(key):
                raise ZeluxError("接口绑定期间不能修改硬件参数；先禁用并解绑", "mapping_mismatch")

    async def cmd(self, op, args):
        try:
            return await self._cmd(op, args)
        except FanUnavailable as exc:
            raise ZeluxError(exc.message, getattr(exc, "code", "unavailable")) from None

    async def _cmd(self, op, args):
        if op == "op":
            op = args.get("op", "status")
        fields = {"status": set(), "catalog": set(), "reconcile": set(), "save_draft": {"request"},
                  "preview": {"request"}, "apply": {"token", "confirm"},
                  "pwm_preview": {"topology", "device_id"},
                  "pwm_apply": {"topology", "device_id", "token", "confirm"},
                  "pwm_rollback": {"topology", "device_id", "confirm"},
                  "speaker_status": set(), "speaker_volume": {"volume"},
                  "speaker_mute": {"muted"}, "speaker_test": set(), "speaker_retry": set(),
                  "microphone_status": set(), "microphone_select": {"source"}}
        if op not in fields or set(args) - (fields[op] | {"op"}):
            raise ZeluxError("无效硬件请求；不接受客户端主控型号、路径或资源覆盖", "denied")
        if "token" in args and (not isinstance(args["token"], str) or len(args["token"]) > 128):
            raise ZeluxError("无效确认令牌", "denied")
        if op == "speaker_test":
            async with hardware_lock(self.ctx):
                state, wav = await self._speaker("test_signal", {})
            owner = getattr(self.ctx.hub, "audio", None)
            if owner is None:
                raise ZeluxError("主控音频服务未就绪", "not_ready")
            await owner.play_wav(wav, kind="test")
            return {"ok": True, "speaker": {**state, "test_played": True}}
        if op == "microphone_select":
            owner = getattr(self.ctx.hub, "audio", None)
            if owner is None:
                raise ZeluxError("主控音频服务未就绪", "not_ready")
            # Capture opening takes the audio gate before resolving hardware.
            async with owner.reconfigure_capture(force=True):
                async with hardware_lock(self.ctx):
                    return {"ok": True, "microphone": await self._capture("select", args.get("source"))}
        async with hardware_lock(self.ctx):
            if op == "microphone_status":
                return {"ok": True, "microphone": await self._capture("status")}
            if op.startswith("speaker_"):
                return {"ok": True, "speaker": await self._speaker(op, args)}
            if op == "catalog":
                return {"ok": True, "hardware": await self.status(include_runtime=False)}
            if op == "status":
                self.cached = await self.status()
                return {"ok": True, "hardware": self.cached}
            if op == "save_draft":
                draft = args.get("request")
                if len(json.dumps(draft)) > 32768:
                    raise ZeluxError("草稿过大", "denied")
                atomic_json(self.path.with_name("hardware-draft.json"), draft)
                return {"ok": True, "applied": False}
            if op == "preview":
                plan, signature = await self._plan(args.get("request"))
                self.tokens = {k: v for k, v in self.tokens.items() if v[0] > time.monotonic()}
                token = secrets.token_urlsafe(24)
                if len(self.tokens) >= 32:
                    self.tokens.clear()
                self.tokens[token] = (time.monotonic() + 120, copy.deepcopy(args["request"]), signature)
                return {"ok": True, "token": token, "plan": plan, "expires_in_s": 120}
            if op == "apply":
                entry = self.tokens.pop(args.get("token", ""), None)
                if args.get("confirm") is not True or not entry or entry[0] <= time.monotonic():
                    raise ZeluxError("确认令牌无效或过期，请重新预览", "stale_revision")
                plan, signature = await self._plan(entry[1])
                if signature != entry[2]:
                    raise ZeluxError("配置、主控或资源已变化，请重新预览", "stale_revision")
                await self._apply(plan)
                self.cached = await self.status(include_runtime=bool(plan["actions"]))
                return {"ok": True, "hardware": self.cached, "outputs_enabled": False}
            if op in ("pwm_preview", "pwm_apply", "pwm_rollback"):
                catalog = load_catalog(self.config)
                status = await self.status()
                if op != "pwm_preview" and status["pending_operation"]:
                    raise ZeluxError("前次操作结果未确认，先核对操作记录", "outcome_unknown")
                topology = args.get("topology", status["topology"])
                try:
                    routes = catalog.resolve_topology(status["board"], status["catalog"], topology)
                except ValueError as exc:
                    raise ZeluxError(str(exc), "denied") from None
                route = next((r for r in routes if r["device_id"] == args.get("device_id")), None)
                if not route:
                    raise ZeluxError("请先选择 PWM 风扇接口绑定", "denied")
                if op != "pwm_preview" and args.get("confirm") is not True:
                    raise ZeluxError("设备树修改需要明确确认", "denied")
                setup_op = op.removeprefix("pwm_")
                await check_pwm_switch(self._driver(), status["board"], route["pwm_pin_id"], setup_op)
                return await self._driver().pwm_setup(setup_op, pin_id=route["pwm_pin_id"],
                    token=args.get("token", ""), confirm=args.get("confirm") is True)
            if op == "reconcile":
                pending = self.path.with_name("hardware-operation.json")
                if pending.exists():
                    receipt = json.loads(pending.read_text("utf-8"))
                    # Only clear if compensation is confirmed or commit already completed.
                    committed = load_catalog(self.config).fingerprint(self._stored()) == receipt["after_revision"]
                    if not committed and receipt["created_ids"]:
                        instances = (await self._driver().refresh())["inventory"]["instances"]
                        if any(i.get("id") in receipt["created_ids"] for i in instances):
                            raise ZeluxError("残留禁用实例需先核对并删除，保留操作记录", "outcome_unknown")
                    pending.unlink()
                self.cached = await self.status()
                return {"ok": True, "hardware": self.cached}
            raise ZeluxError("不支持的硬件操作", "unsupported")

    def _speaker_selection(self):
        """Resolve only the applied HAT and profiles installed on this device."""
        if getattr(self.config, "mode", None) == "sim":
            return None, None
        stored = self._stored()
        if stored.get("hats") == []:
            return None, None
        catalog = load_catalog(self.config)
        board = catalog.detect_board(self.boards, self.root)
        profiles = catalog.hat_catalog(self.hats)
        try:
            if hasattr(catalog, "resolve_applied_speaker"):
                route = catalog.resolve_applied_speaker(board, profiles, stored)
            else:
                route = hat_speaker.legacy_route(catalog, board, profiles, stored)
        except (ValueError, TypeError, KeyError) as exc:
            raise ZeluxError(str(exc), "not_ready") from exc
        if route is None:
            return None, None
        state = hat_speaker.deployment_status(self.root, route, self.speaker_notification_error)
        return route["driver_id"], state

    async def _capture(self, action, target=None):
        driver_id, deployment = self._speaker_selection()
        if not driver_id:
            if action == "open":
                return None
            if action == "select":
                raise ZeluxError("当前音频设备不支持切换输入", "unsupported")
            return {"sources": [], "source": None, "available": False}
        if deployment:
            if action == "status":
                return {"sources": [], "source": None, "available": False, **deployment}
            raise ZeluxError(deployment["reason"], "not_ready")
        codec = await self.hal.get_speaker(driver_id)
        inputs = getattr(codec, "inputs", None)
        if inputs is None:
            raise ZeluxError("已应用的声卡驱动未提供录音路由", "unsupported")
        try:
            saved = json.loads(self.input_path.read_text("utf-8"))
        except FileNotFoundError:
            saved = {}
        except (ValueError, OSError) as exc:
            raise ZeluxError("无法读取录音输入配置", "unavailable") from exc
        if not isinstance(saved, dict):
            raise ZeluxError("录音输入配置无效", "unavailable")
        source = saved.get("source") if saved.get("driver") == driver_id else inputs.default
        try:
            if action == "open":
                return await inputs.apply(source)
            if action == "select":
                await inputs.apply(target)
                try:
                    atomic_json(self.input_path, {"driver": driver_id, "source": target})
                except (Exception, asyncio.CancelledError):
                    await inputs.apply(source)
                    raise
                source = target
            return {"available": True, "sources": inputs.options(), "source": source,
                    "format": inputs.describe(source)}
        except Exception as exc:
            raise ZeluxError(str(exc), getattr(exc, "code", "unavailable")) from exc

    async def _speaker(self, op, args):
        try:
            driver_id, state = self._speaker_selection()
            if driver_id is None:
                if op == "playback_device":
                    return None
                raise ZeluxError("请在真机上应用带板载扬声器档案的 HAT", "not_ready")
            if op == "speaker_retry":
                if not state or state["deployment"] != "error":
                    raise ZeluxError("当前没有需要重试的扬声器部署", "not_ready")
                self.speaker_notification_error = hat_speaker.notify_deployment(self.root)
                if self.speaker_notification_error:
                    raise ZeluxError(self.speaker_notification_error, "unavailable")
                return hat_speaker.unavailable_deployment("queued")
            if state:
                if op == "speaker_status":
                    return state
                raise ZeluxError(state["reason"], "not_ready")
            speaker = await self.hal.get_speaker(driver_id)
            if op == "speaker_volume":
                return await speaker.set_volume(args.get("volume"))
            if op == "speaker_mute":
                return await speaker.set_muted(args.get("muted"))
            if op == "test_signal":
                prepare = getattr(speaker, "test_signal", None)
                if prepare is None:
                    raise ZeluxError("请更新声卡驱动以使用统一试音", "unavailable")
                return await prepare()
            status = await speaker.status()
            if op == "speaker_status":
                return status
            if not status["available"]:
                raise ZeluxError(status["reason"], "unavailable")
            device = speaker.playback_device
            if not isinstance(device, str) or not device.strip():
                raise ZeluxError("扬声器驱动未提供播放设备", "unavailable")
            return device
        except Exception as exc:
            if op == "speaker_status":
                return {"available": False, "reason": str(exc)}
            if isinstance(exc, ZeluxError):
                raise
            raise ZeluxError(str(exc), getattr(exc, "code", "unavailable")) from exc

    async def _apply(self, plan):
        catalog = load_catalog(self.config)
        before = self._stored()
        after = {**plan["topology"], "board_id": plan["board"]["id"],
                 "board_fingerprint": plan["board"]["fingerprint"], "electrical_confirmed": bool(plan["resolved"])}
        # backup/ belongs to the root installer and contains privileged /etc backups.
        # Keep Agent-owned topology snapshots separate; never relax that directory.
        backup = self.path.parent / "hardware-backups" / ("hardware-" + str(time.time_ns()) + ".json")
        pending = self.path.with_name("hardware-operation.json")
        receipt = {"backup": str(backup), "created_ids": [a["instance"]["id"] for a in plan["actions"] if a["action"] == "create_disabled"],
                   "after_revision": catalog.fingerprint(after), "plan": plan}
        try:
            atomic_json(backup, before)
            atomic_json(pending, receipt)
        except OSError as exc:
            raise ZeluxError(
                "HAT 配置备份或操作记录无法写入；尚未修改风扇或拓扑。"
                "请检查 Agent 状态目录及 hardware-backups 的写入权限；不要放宽系统 backup 目录权限。"
                f" ({exc})", "storage_unavailable") from None
        created = []
        try:
            for action in plan["actions"]:
                if action["action"] == "create_disabled":
                    result = await self._driver().create_instance(action["instance"])
                    if result.get("ok") is not True:
                        raise ZeluxError("风扇服务未确认创建结果", "outcome_unknown")
                    created.append(action["instance"]["id"])
            atomic_json(self.path, after)
        except Exception:
            # Never replay an unacknowledged create. Keep the journal for read-only reconciliation.
            for identifier in reversed(created):
                try:
                    inventory = (await self._driver().refresh())["inventory"]["instances"]
                    actual = next((i for i in inventory if i.get("id") == identifier), None)
                    expected = next(a["instance"] for a in plan["actions"] if a["instance"]["id"] == identifier)
                    if actual and actual.get("enabled") is False and all(actual.get(k) == v for k, v in expected.items()):
                        await self._driver().delete_instance(identifier)
                except Exception:
                    pass
            raise
        pending.unlink()
        speaker_profile_changed = (
            [h["profile_id"] for h in before.get("hats", [])] != [h["profile_id"] for h in after["hats"]]
            or bool(after["hats"] and before.get("board_fingerprint") != after["board_fingerprint"]))
        if speaker_profile_changed and getattr(self.config, "mode", None) != "sim":
            self.speaker_notification_error = hat_speaker.notify_deployment(self.root)
