import json
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from zeluxd.errors import ZeluxError
from zeluxd.modules.sysmod import Module


def reply(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def schedule(action=""):
    return reply(json.dumps({"type": "(st)", "data": [action, 2**64 - 1]}))


class HostPowerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.mod = Module(SimpleNamespace(
            hal=None, config=SimpleNamespace(mode="linux"), hub=Mock(),
        ))
        self.run = self.enterContext(patch("zeluxd.modules.sysmod.subprocess.run"))

    async def test_acknowledges_each_action_only_after_logind_accepts(self):
        for mode, action in (("radxa", "reboot"), ("linux", "poweroff")):
            with self.subTest(mode=mode, action=action):
                self.mod.config.mode = mode
                self.run.reset_mock()
                self.run.side_effect = [schedule(), reply()]
                with patch("zeluxd.modules.sysmod.time.time_ns", return_value=123456789000):
                    result = await self.mod.cmd(action, {"confirm": True})
                self.assertEqual(result, {"ok": True, "accepted": True, "action": action})
                preflight, request = [call.args[0] for call in self.run.call_args_list]
                self.assertEqual(preflight[-1], "ScheduledShutdown")
                self.assertIn("--allow-interactive-authorization=no", request)
                self.assertIn("org.freedesktop.login1.Manager", request)
                self.assertEqual(request[-4:], ["ScheduleShutdown", "st", action, "126456789"])

    async def test_requires_confirmation_and_real_hardware_mode(self):
        for mode, args in (("linux", {}), ("linux", {"confirm": "true"}),
                           ("linux", {"confirm": 1}), ("sim", {"confirm": True})):
            self.mod.config.mode = mode
            for action in ("reboot", "poweroff"):
                with self.assertRaises(ZeluxError):
                    await self.mod.cmd(action, args)
        self.run.assert_not_called()

    async def test_pending_or_unreadable_schedule_is_preserved(self):
        for status in (schedule("halt"), reply("{}"), reply("unexpected")):
            with self.subTest(status=status.stdout):
                self.run.reset_mock()
                self.run.return_value = status
                with self.assertRaises(ZeluxError):
                    await self.mod.cmd("reboot", {"confirm": True})
                self.run.assert_called_once()

    async def test_returns_system_failure_instead_of_success(self):
        for error, code in ((reply(stderr="Access denied", returncode=1), "unavailable"),
                            (FileNotFoundError("busctl"), "unavailable"),
                            (subprocess.TimeoutExpired("busctl", 5), "timeout")):
            self.run.side_effect = [schedule(), error]
            with self.assertRaises(ZeluxError) as caught:
                await self.mod.cmd("poweroff", {"confirm": True})
            self.assertEqual(caught.exception.code, code)
            if isinstance(error, subprocess.CompletedProcess):
                self.assertIn("Access denied", caught.exception.message)
            self.mod.ctx.hub.log_line.assert_not_called()
