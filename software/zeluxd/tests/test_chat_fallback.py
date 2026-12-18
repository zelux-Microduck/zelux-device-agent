"""Exercise real chat requests on loopback and count effects at the audio/motion boundaries."""
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock, patch

from zeluxd.errors import ZeluxError
from zeluxd.modules import ai
from zeluxd.tests.test_skills import REAL_SKILLS, driving_fixture, make_module


def stream(text, *, done=True):
    chunk = {"choices": [{"delta": {"content": text}}]}
    return (200, "data: " + json.dumps(chunk) + "\n\n" + ("data: [DONE]\n\n" if done else ""))


class ChatFallbackTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mod, self.hal, self.hub = make_module(self.root, REAL_SKILLS)
        self.mod._loop = asyncio.get_running_loop()
        self.mod.registry.load_all()
        self.say = self.mod.pipeline.say = AsyncMock(return_value={"engine": "test"})
        self.addAsyncCleanup(self.mod.stop)
        self.cloud = (503, "")
        self.local = stream("本地回答。")
        self.models = ["local"]
        self.requests = []
        self.hold_cloud = None
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                fixture.requests.append((self.path, self.headers.get("Authorization"), None))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"data": [{"id": m} for m in fixture.models]}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fixture.requests.append((self.path, self.headers.get("Authorization"), body))
                status, data = fixture.cloud if self.path.startswith("/cloud/") else fixture.local
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if self.path.startswith("/cloud/") and fixture.hold_cloud is not None:
                    fixture.hold_cloud.wait(3)
                    return
                self.wfile.write(data.encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        self.enterContext(patch.object(ai.voice_settings, "LOCAL_URL", base + "/local"))
        self.mod._op_config({"api_key": "fixture", "base_url": base + "/cloud", "model": "remote"})

    def enable(self):
        self.mod._op_config({"cloud_fallback_local": True})

    def paths(self):
        return [path for path, _, _ in self.requests]

    def test_bailian_chat_limits_apply_only_to_supported_cloud_stream(self):
        self.mod._op_config({"base_url": "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
                             "model": "qwen3.8-flash"})
        cfg = self.mod.llm
        body = cfg._body([], True)
        self.assertIs(body["enable_thinking"], False)
        self.assertEqual(body["max_tokens"], 64)
        self.assertEqual(cfg._body([], True, max_tokens=15)["max_tokens"], 15)
        self.assertNotIn("enable_thinking", cfg._body([], False))
        self.assertNotIn("enable_thinking", cfg._body([], True, model="other"))
        self.assertNotIn("enable_thinking", self.mod._local_llm._body([], True))
        self.mod._op_config({"base_url": "https://example.com/v1"})
        self.assertNotIn("enable_thinking", cfg._body([], True))

    async def test_one_word_conclusion_is_spoken_before_next_sentence(self):
        self.cloud = stream("蓝色。阳光在大气中散射。")
        answer = await self.chat("晴天的天空是什么颜色？")
        self.assertEqual([c.args[0] for c in self.say.await_args_list], ["蓝色。", "阳光在大气中散射。"])
        self.assertEqual(answer["speech"], "蓝色。阳光在大气中散射。")

    async def chat(self, text="讲个故事", owner="alice"):
        return await self.mod.cmd("chat", {"text": text, "_client_session": owner})

    async def test_opt_in_and_per_turn_routing_on_both_transports(self):
        self.assertFalse(self.mod.public_cfg()["cloud_fallback_local"])
        with self.assertRaises(ZeluxError):
            self.mod._op_config({"cloud_fallback_local": "true"})
        with self.assertRaises(ZeluxError):
            await self.chat()
        self.assertEqual(self.paths(), ["/cloud/chat/completions"])
        self.enable()
        restarted, _, _ = make_module(self.root, REAL_SKILLS)
        self.assertTrue(restarted.public_cfg()["cloud_fallback_local"])
        for transport in dict.fromkeys((ai.httpx, None)):
            with self.subTest(transport=transport), patch.object(ai, "httpx", transport):
                self.requests.clear()
                self.mod.forget_conversation("bob")
                self.say.reset_mock()
                self.cloud = (503, "")
                answer = await self.chat()
                self.assertEqual((answer["model_route"], answer["model"]), ("local_fallback", "local"))
                self.assertEqual(self.paths(), ["/cloud/chat/completions", "/local/models", "/local/chat/completions"])
                primary, probe, secondary = self.requests
                self.assertEqual(primary[1], "Bearer fixture")
                self.assertIsNone(probe[1])
                self.assertIsNone(secondary[1])
                self.assertEqual(primary[2]["messages"], secondary[2]["messages"])
                self.assertEqual(secondary[2]["model"], "local")
                self.say.assert_awaited_once_with("本地回答。")
                self.assertFalse(self.mod._cloud_verified)
                self.assertEqual(self.mod.public_cfg()["model_mode"], "cloud")
                self.cloud = stream("云端恢复。")
                self.assertEqual((await self.chat())["model_route"], "cloud")
                self.assertTrue(self.mod._cloud_verified)
                self.assertEqual(self.paths()[-1], "/cloud/chat/completions")
                self.assertEqual(self.requests[-1][2]["messages"][-2]["content"], "本地回答。")
                await self.chat(owner="bob")
                self.assertEqual(len(self.requests[-1][2]["messages"]), 2)

    async def test_connection_refused_before_content(self):
        self.enable()
        with socket.socket() as unreachable:
            unreachable.bind(("127.0.0.1", 0))  # reserved but not listening
            self.mod._op_config({"base_url": f"http://127.0.0.1:{unreachable.getsockname()[1]}"})
            for transport in dict.fromkeys((ai.httpx, None)):
                with self.subTest(transport=transport), patch.object(ai, "httpx", transport):
                    self.requests.clear()
                    reply = await self.chat()
                    self.assertEqual(reply["model_route"], "local_fallback")
                    self.assertEqual(self.paths(), ["/local/models", "/local/chat/completions"])

    async def test_no_first_token_before_read_timeout(self):
        self.enable()
        self.cloud = stream("云端回答。")
        primary = self.mod.llm.stream
        async def timed(messages, on_delta):
            return await primary(messages, on_delta=on_delta, timeout=.1)
        for transport in dict.fromkeys((ai.httpx, None)):
            self.requests.clear()
            self.say.reset_mock()
            self.hold_cloud = threading.Event()
            try:
                with patch.object(ai, "httpx", transport), patch.object(self.mod.llm, "stream", timed):
                    self.assertEqual((await self.chat())["model_route"], "local_fallback")
            finally:
                self.hold_cloud.set()
            self.assertEqual(self.paths(), ["/cloud/chat/completions", "/local/models", "/local/chat/completions"])
            self.say.assert_awaited_once_with("本地回答。")

    async def test_ptt_and_wake_each_finish_one_fallback_turn(self):
        from zeluxd.tests.test_audio_playback import Audio
        self.enable()
        pipe = self.mod.pipeline
        self.hub.audio = Audio()
        pipe.runtime.probe.update(asr="sherpa")
        pipe.capabilities(force=True)
        pipe.runtime.recognize = AsyncMock(return_value="讲个故事")
        for owner in ("ptt", "@wake"):
            self.requests.clear()
            self.hub.events.clear()
            self.say.reset_mock()
            pipe.capture._utterance = AsyncMock(side_effect=[bytes(3200), b""])
            request = {"on": True, "request_id": "sample", "_client_session": owner}
            await self.mod.cmd("listen", request)
            task = pipe.capture.task
            if owner == "ptt":
                await self.mod.cmd("listen", {**request, "on": False})
            await asyncio.wait_for(task, 3)
            self.assertEqual(self.paths(), ["/cloud/chat/completions", "/local/models", "/local/chat/completions"])
            self.say.assert_awaited_once_with("本地回答。")
            self.assertEqual(self.hub.names().count("ai.asr_final"), 1)
            replies = [d["model_route"] for name, d in self.hub.events if name == "ai.reply"]
            self.assertEqual(replies, ["local_fallback"])

    async def test_after_visible_text_or_spoken_sentence_or_action_json(self):
        self.enable()
        for transport in dict.fromkeys((ai.httpx, None)):
            for partial, spoken in (("半句", []), ("已经说完。还有", ["已经说完。"]),
                                    ('{"skill":"robot_action","args":{}}', [])):
                with self.subTest(partial=partial, transport=transport), patch.object(ai, "httpx", transport):
                    self.requests.clear()
                    self.say.reset_mock()
                    self.cloud = stream(partial, done=False)
                    answer = await self.chat()
                    self.assertTrue(answer["interrupted"])
                    self.assertEqual(answer["speech"], partial)
                    self.assertEqual(self.paths(), ["/cloud/chat/completions"])
                    self.assertEqual([call.args[0] for call in self.say.await_args_list], spoken)
                    self.assertFalse(self.mod._pending_actions)
                    self.assertFalse(self.mod._history["alice"])
                    event = [data for name, data in self.hub.events if name == "ai.reply"][-1]
                    self.assertEqual((event["turn"], event["text"], event["interrupted"]),
                                     (answer["turn"], partial, True))

    async def test_bad_configuration_unavailable_local_and_local_failure(self):
        self.enable()
        for status in (400, 401, 403, 404, 429):
            self.cloud = (status, "")
            self.requests.clear()
            with self.assertRaises(ZeluxError):
                await self.chat()
            self.assertEqual(self.paths(), ["/cloud/chat/completions"])
        self.cloud = (503, "")
        self.requests.clear()
        with self.assertRaises(ZeluxError):
            await self.mod.cmd("test", {})
        self.assertEqual(self.paths(), ["/cloud/chat/completions"])
        self.cloud = (200, "data: {\"choices\":[]}\n\n")  # EOF before any content
        self.models = ["other"]
        self.requests.clear()
        with self.assertRaisesRegex(ZeluxError, "本地模型尚未就绪"):
            await self.chat()
        self.assertEqual(self.paths(), ["/cloud/chat/completions", "/local/models"])
        self.models = ["local"]
        self.local = (503, "")
        self.requests.clear()
        self.say.reset_mock()
        with self.assertRaisesRegex(ZeluxError, "本地模型也未能回答"):
            await self.chat()
        self.assertEqual(self.paths(), ["/cloud/chat/completions", "/local/models", "/local/chat/completions"])
        self.say.assert_awaited_once()

    async def test_local_interruption_and_downstream_skill_failure_never_retry(self):
        self.enable()
        self.local = stream("只说一遍。", done=False)
        partial = await self.chat()
        self.assertTrue(partial["interrupted"])
        self.assertEqual(partial["model_route"], "local_fallback")
        self.say.assert_awaited_once_with("只说一遍。")
        self.assertEqual(self.paths(), ["/cloud/chat/completions", "/local/models", "/local/chat/completions"])

        self.requests.clear()
        skill = self.mod.registry.get("datetime")
        self.cloud = stream('{"skill":"datetime","args":{}}')
        self.say.side_effect = ai.TemporaryModelError("测试播报失败", "failed")
        with self.assertRaisesRegex(ZeluxError, "测试播报失败"):
            await self.chat()
        self.assertEqual(skill.calls, 1)
        self.assertEqual(self.paths(), ["/cloud/chat/completions"])

    async def test_streaming_server_error_before_output_and_truncated_action(self):
        self.enable()
        self.cloud = (200, 'data: {"error":{"code":"server_error"}}\n\n')
        self.assertEqual((await self.chat())["model_route"], "local_fallback")
        self.requests.clear()
        self.say.reset_mock()
        chunk = {"choices": [{"delta": {"content": '{"skill":"robot_action","args":{}}'},
                              "finish_reason": "length"}]}
        self.cloud = (200, "data: " + json.dumps(chunk) + "\n\n")
        self.assertTrue((await self.chat())["interrupted"])
        self.assertFalse(self.mod._pending_actions)
        self.assertEqual(self.paths(), ["/cloud/chat/completions"])
        self.say.assert_not_awaited()

    async def test_model_routed_motion_needs_one_confirmation_and_runs_once(self):
        self.enable()
        self.local = stream('{"skill":"robot_action","args":{}}')
        action = self.mod.registry.get("robot_action")
        with patch.object(self.mod.registry, "match", return_value=None):
            proposal = await self.chat("请坐下")
        self.assertEqual((proposal["skill"], proposal["model_route"]), ("robot_action", "local_fallback"))
        self.assertFalse(self.hal.poses)
        self.assertEqual(action.calls, 0)
        await self.chat("确认执行", owner="bob")
        self.assertFalse(self.hal.poses)
        await self.chat("确认执行")
        await self.chat("确认执行")
        for _ in range(40):
            if self.hal.poses:
                break
            await asyncio.sleep(.025)
        self.assertEqual(action.calls, 1)
        self.assertEqual(self.hal.poses, ["sit"])
        self.assertEqual(self.paths(), ["/cloud/chat/completions", "/local/models", "/local/chat/completions"])
        self.assertEqual(sum(call.args[0] == "好，我坐下。" for call in self.say.await_args_list), 1)

    async def test_a_model_cannot_dispatch_motion_from_spoken_chat_or_negation(self):
        self.enable()
        driving_fixture(self.mod)
        self.local = stream('{"skill":"robot_action","args":{"action":"roulade"}}')
        self.hal.robot_skill = AsyncMock()
        for phrase in ("小鸭小鸭，不要往前走", "怎么翻个跟头？", "讲一个捡东西的故事"):
            reply = await self.mod.handle_text(phrase, source="voice")
            self.assertEqual(reply["model_route"], "local_fallback")
            self.assertEqual(reply["data"], {"status": "unmatched_command"})
            self.assertEqual(reply["source"], "motion_unmatched")
            self.assertFalse(self.mod._pending_actions)
            self.hal.robot_skill.assert_not_awaited()
            self.assertFalse(self.hal.moves)
            self.assertFalse(self.hal.goals)

    async def test_local_fallback_model_skill_is_sent_and_announced_once(self):
        self.enable()
        _, feedback = driving_fixture(self.mod)
        self.local = stream('{"skill":"robot_action","args":{"action":"roulade"}}')
        async def submit(name, *, before_send):
            before_send()
            feedback(name)
            asyncio.get_running_loop().call_later(.07, feedback, "stand")
            return {"accepted": True}
        self.hal.robot_skill = AsyncMock(side_effect=submit)
        proposal = await self.chat("做个向前翻身的动作")
        self.assertEqual(proposal["model_route"], "local_fallback")
        self.assertIn("「翻滚」", proposal["speech"])
        self.hal.robot_skill.assert_not_awaited()
        feedback("walk")
        self.say.reset_mock()
        result = await self.chat("确认执行")
        self.say.assert_awaited_once_with("翻滚动作已结束。")
        self.assertEqual(result["data"]["status"], "completed")
        await self.chat("确认执行")
        self.assertEqual(self.hal.robot_skill.await_count, 1)
        self.assertEqual(self.paths(), ["/cloud/chat/completions", "/local/models", "/local/chat/completions"])

    async def test_stopping_while_checking_readiness_never_starts_local(self):
        self.enable()
        entered, release = threading.Event(), threading.Event()
        def probe():
            entered.set()
            release.wait(3)
            return ["local"]
        with patch.object(ai, "_probe_local_models", probe):
            task = asyncio.create_task(self.chat())
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                await self.mod.disconnect_session("alice")
                with self.assertRaisesRegex(ZeluxError, "打断"):
                    await task
            finally:
                release.set()
        self.assertEqual(self.paths(), ["/cloud/chat/completions"])
        self.say.assert_not_awaited()
        self.assertNotIn("alice", self.mod._history)
