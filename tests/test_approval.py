"""Human-in-the-loop approval gate: strict, fail-closed, audited."""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.approval import (
    ApprovalGate, ApprovalStatus, format_request_message,
)

REQ = dict(symbol="MNQ", side="LONG", price=21300.25, soft_sl=20.0, hard_sl=27.0,
           tp_r=1.5, confidence=74.2, reason="플랜 S1 트리거", source="AI_TIER2")


def _notifier(seen, delivered=True):
    async def notify(request):
        seen.append(request)
        return delivered
    return notify


class GateTests(unittest.TestCase):
    def test_gate_is_required_by_default(self):
        os.environ.pop("HITL_APPROVAL_REQUIRED", None)
        self.assertTrue(ApprovalGate().enabled)

    def test_no_channel_means_no_trade(self):
        res = asyncio.run(ApprovalGate(enabled=True).request(**REQ))
        self.assertFalse(res.approved)
        self.assertIs(res.status, ApprovalStatus.NO_CHANNEL)

    def test_undelivered_request_means_no_trade(self):
        seen = []
        gate = ApprovalGate(notifier=_notifier(seen, delivered=False), enabled=True)
        res = asyncio.run(gate.request(**REQ))
        self.assertIs(res.status, ApprovalStatus.NO_CHANNEL)
        self.assertEqual(len(seen), 1)

    def test_failing_notifier_means_no_trade(self):
        async def boom(request):
            raise RuntimeError("telegram down")
        res = asyncio.run(ApprovalGate(notifier=boom, enabled=True).request(**REQ))
        self.assertIs(res.status, ApprovalStatus.NO_CHANNEL)
        self.assertFalse(res.approved)

    def test_silence_means_no_trade(self):
        seen = []
        gate = ApprovalGate(notifier=_notifier(seen), enabled=True, timeout_sec=0.05)
        res = asyncio.run(gate.request(**REQ))
        self.assertIs(res.status, ApprovalStatus.TIMEOUT)
        self.assertFalse(res.approved)
        self.assertEqual(gate.pending(), [])

    def _answer(self, gate, seen, command):
        async def scenario():
            task = asyncio.create_task(gate.request(**REQ))
            for _ in range(100):
                if seen:
                    break
                await asyncio.sleep(0.005)
            reply = gate.handle_command(command.format(id=seen[0].request_id),
                                        actor="operator-1")
            return await task, reply
        return asyncio.run(scenario())

    def test_explicit_approval_opens_the_gate(self):
        seen = []
        gate = ApprovalGate(notifier=_notifier(seen), enabled=True, timeout_sec=5)
        res, reply = self._answer(gate, seen, "/approve {id}")
        self.assertTrue(res.approved)
        self.assertIs(res.status, ApprovalStatus.APPROVED)
        self.assertEqual(res.decided_by, "operator-1")
        self.assertEqual(res.request_id, seen[0].request_id)
        self.assertIn("승인 완료", reply)

    def test_explicit_rejection_blocks(self):
        seen = []
        gate = ApprovalGate(notifier=_notifier(seen), enabled=True, timeout_sec=5)
        res, reply = self._answer(gate, seen, "/reject {id}")
        self.assertFalse(res.approved)
        self.assertIs(res.status, ApprovalStatus.REJECTED)
        self.assertIn("거부 완료", reply)

    def test_bare_approve_resolves_the_only_pending_request(self):
        seen = []
        gate = ApprovalGate(notifier=_notifier(seen), enabled=True, timeout_sec=5)
        res, _ = self._answer(gate, seen, "/approve")
        self.assertTrue(res.approved)

    def test_declined_entry_is_not_asked_again_during_cooldown(self):
        seen = []
        gate = ApprovalGate(notifier=_notifier(seen), enabled=True,
                            timeout_sec=0.02, cooldown_sec=60)
        first = asyncio.run(gate.request(**REQ))
        second = asyncio.run(gate.request(**REQ))
        other_side = asyncio.run(gate.request(**{**REQ, "side": "SHORT"}))
        self.assertIs(first.status, ApprovalStatus.TIMEOUT)
        self.assertIs(second.status, ApprovalStatus.COOLDOWN)
        self.assertFalse(second.approved)
        self.assertIs(other_side.status, ApprovalStatus.TIMEOUT)   # asked: different side
        self.assertEqual(len(seen), 2)

    def test_disabled_gate_passes_but_is_audited(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "approvals.jsonl")
            gate = ApprovalGate(enabled=False, audit_path=path)
            res = asyncio.run(gate.request(**REQ))
            self.assertTrue(res.approved)
            self.assertIs(res.status, ApprovalStatus.DISABLED)
            with open(path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
        self.assertEqual(rows[0]["status"], "DISABLED")
        self.assertEqual(rows[0]["symbol"], "MNQ")
        self.assertEqual(rows[0]["source"], "AI_TIER2")

    def test_audit_records_every_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a", "approvals.jsonl")
            gate = ApprovalGate(enabled=True, audit_path=path)
            asyncio.run(gate.request(**REQ))
            with open(path, encoding="utf-8") as f:
                row = json.loads(f.readline())
        self.assertEqual(row["status"], "NO_CHANNEL")
        self.assertEqual(row["side"], "LONG")
        self.assertIn("request_id", row)

    def test_commands(self):
        gate = ApprovalGate(enabled=True)
        self.assertIsNone(gate.handle_command("/status"))
        self.assertIsNone(gate.handle_command(""))
        self.assertIn("없음", gate.handle_command("/pending"))
        self.assertIn("없음", gate.handle_command("/approve zzzzzz"))
        self.assertIn("사용법", gate.handle_command("/reject"))

    def test_request_message_names_the_fail_closed_rule(self):
        seen = []
        gate = ApprovalGate(notifier=_notifier(seen), enabled=True, timeout_sec=0.01)
        asyncio.run(gate.request(**{**REQ, "reason": "<b>x</b>"}))
        text = format_request_message(seen[0])
        self.assertIn(seen[0].request_id, text)
        self.assertIn("진입하지 않습니다", text)
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", text)      # operator text is escaped


class TelegramChannelTests(unittest.TestCase):
    def _alert(self, bot):
        from engine.alerts.telegram import TelegramAlert
        alert = TelegramAlert.__new__(TelegramAlert)
        alert.bot = bot
        alert.chat_id = "42"
        return alert

    def test_no_bot_reports_undelivered(self):
        seen = []
        gate = ApprovalGate(notifier=_notifier(seen), enabled=True, timeout_sec=0.01)
        asyncio.run(gate.request(**REQ))
        self.assertFalse(asyncio.run(self._alert(None).send_approval_request(seen[0])))

    def test_request_is_sent_with_approve_and_reject_buttons(self):
        sent = {}

        class Bot:
            async def send_message(self, **kw):
                sent.update(kw)

        seen = []
        gate = ApprovalGate(notifier=_notifier(seen), enabled=True, timeout_sec=0.01)
        asyncio.run(gate.request(**REQ))
        ok = asyncio.run(self._alert(Bot()).send_approval_request(seen[0]))
        self.assertTrue(ok)
        self.assertEqual(sent["chat_id"], "42")
        buttons = sent["reply_markup"].inline_keyboard[0]
        self.assertEqual([b.callback_data for b in buttons],
                         [f"/approve {seen[0].request_id}", f"/reject {seen[0].request_id}"])

    def test_button_press_from_authorised_chat_resolves_the_request(self):
        """poll_commands: callback_query -> dispatch -> gate.resolve."""
        seen, replies = [], []
        gate = ApprovalGate(notifier=_notifier(seen), enabled=True, timeout_sec=5)

        class Stop(Exception):
            pass

        class Bot:
            def __init__(self):
                self.polls = 0

            async def get_updates(self, offset=None, timeout=0):
                self.polls += 1
                if self.polls == 1:
                    return []                      # backlog
                if self.polls == 2:
                    while not seen:
                        await asyncio.sleep(0.005)
                    rid = seen[0].request_id

                    async def answer():
                        return None
                    mk = lambda chat_id, uid: SimpleNamespace(
                        update_id=uid, message=None,
                        callback_query=SimpleNamespace(
                            data=f"/approve {rid}", answer=answer,
                            message=SimpleNamespace(chat=SimpleNamespace(id=chat_id))))
                    return [mk(999, 1), mk(42, 2)]   # stranger first, then the owner
                raise Stop()

            async def send_message(self, **kw):
                replies.append(kw.get("text", ""))

        alert = self._alert(Bot())

        async def scenario():
            req_task = asyncio.create_task(gate.request(**REQ))
            poll_task = asyncio.create_task(alert.poll_commands(gate.handle_command))
            result = await req_task
            poll_task.cancel()
            return result

        res = asyncio.run(scenario())
        self.assertTrue(res.approved)
        self.assertEqual(len([r for r in replies if "승인 완료" in r]), 1)


class EngineIntegrationTests(unittest.TestCase):
    def _engine(self):
        from engine.core import TradingEngine
        return TradingEngine.__new__(TradingEngine)

    def test_engine_without_a_channel_refuses_entries(self):
        @dataclass
        class Asset:
            symbol: str = "MNQ"
        eng = self._engine()
        res = asyncio.run(eng._approve_entry(
            Asset(), "LONG", 21300.0, 20.0, 27.0, 1.5, 74.0, "r", "AI_TIER2"))
        self.assertFalse(res.approved)
        self.assertIs(res.status, ApprovalStatus.NO_CHANNEL)

    def test_engine_routes_telegram_commands_to_the_gate(self):
        eng = self._engine()
        self.assertIn("없음", eng.handle_command("/pending"))
        self.assertIn("없음", eng.handle_command("/approve abc123"))

    def test_every_entry_path_goes_through_the_gate(self):
        """Structural guard: each open_position / reversal-open site is gated."""
        import inspect
        from engine import core
        src = inspect.getsource(core.TradingEngine)
        self.assertEqual(src.count("await self._approve_entry("), 3)
        analyze = inspect.getsource(core.TradingEngine.analyze)
        self.assertEqual(analyze.count("self.positions.open_position("), 2)
        for chunk in analyze.split("self.positions.open_position(")[:-1]:
            tail = chunk[-1500:]
            self.assertIn("_approve_entry(", tail)
            self.assertIn("if not approval.approved:", tail)
        rev = inspect.getsource(core.TradingEngine.reversal_check_entry)
        self.assertLess(rev.index("_approve_entry("), rev.index('rpos.state = "IN_LONG"'))


if __name__ == "__main__":
    unittest.main()
