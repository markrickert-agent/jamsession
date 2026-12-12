"""Event writer and untrusted/unclassified line behavior, with fake providers."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("jamsession_events", ROOT / "adapters" / "_jamsession_events.py")
events_module = importlib.util.module_from_spec(SPEC)
sys.modules["jamsession_events"] = events_module
SPEC.loader.exec_module(events_module)

EventWriter = events_module.EventWriter


class EventWriterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="jamsession-events-test-")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def read(self, path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    def test_every_event_has_type_and_utc_timestamp_and_no_run_identifiers(self):
        path = self.root / "events.jsonl"
        writer = EventWriter(path)
        writer.session("s1", "model-1")
        writer.message("hello", parent_id="p1")
        writer.thinking("why", parent_id="p1")
        writer.tool_call("c1", "Bash", {"cmd": "ls"})
        writer.tool_result("c1", True, "failed")
        writer.usage(input_tokens=1, output_tokens=2, cache_read_tokens=3,
                     cache_write_tokens=4, cost_usd=0.5)
        writer.status("trying another provider")
        writer.error("denied")
        writer.raw("stderr", "warning: partial")
        writer.close()
        records = self.read(path)
        self.assertEqual([record["type"] for record in records],
                         ["session", "message", "thinking", "tool_call", "tool_result",
                          "usage", "status", "error", "raw"])
        for record in records:
            self.assertIn("ts", record)
            self.assertTrue(record["ts"].endswith("Z"))
            for forbidden in ("seq", "runId", "taskId"):
                self.assertNotIn(forbidden, record)
        self.assertEqual(records[3]["input"], {"cmd": "ls"})
        self.assertTrue(records[4]["isError"])
        self.assertEqual(records[5]["costUSD"], 0.5)
        self.assertEqual(records[8]["stream"], "stderr")

    def test_open_truncates_and_zero_events_still_creates_the_file(self):
        path = self.root / "empty.jsonl"
        path.write_text("stale\n", encoding="utf-8")
        writer = EventWriter(path)
        writer.open(truncate=True)
        writer.close()
        self.assertEqual(path.read_text(encoding="utf-8"), "")

    def test_unwritable_destination_warns_once_and_stays_disabled(self):
        warnings = []

        class Sink:
            def write(self, text):
                warnings.append(text)

            def flush(self):
                pass

        blocker = self.root / "not-a-directory"
        blocker.write_text("x", encoding="utf-8")
        writer = EventWriter(blocker / "child" / "events.jsonl", stream=Sink())
        writer.open()
        writer.message("still runs")
        self.assertTrue(writer.failed)
        self.assertEqual(len(warnings), 1)
        self.assertIn("warning: cannot write events", warnings[0])

    def test_command_line_emitter_never_fails_the_run(self):
        path = self.root / "cli.jsonl"
        result = subprocess.run(
            [sys.executable, str(ROOT / "adapters" / "_jamsession_events.py"), "emit", str(path),
             "message", "hello", "parentId=p1"],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        record = self.read(path)[0]
        self.assertEqual((record["type"], record["text"], record["parentId"]), ("message", "hello", "p1"))


class EventAdapterTests(unittest.TestCase):
    """Claude is the reference structured adapter: IDs, parents and usage."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="jamsession-events-adapter-")
        self.root = Path(self.temp.name)
        self.config = self.root / "jamsession.conf"
        self.config.write_text("", encoding="utf-8")
        self.log = self.root / "args"
        self.bin = self.root / "claude"
        self.bin.write_text("""#!/usr/bin/env bash
printf '%s\\n' "$*" >"$FAKE_LOG"
[ -z "${JAMSESSION_EVENTS+x}${JAMSESSION_EVENTS_PATH+x}${JAMSESSION_EVENTS_ACTIVE+x}" ] || exit 1
if [ -n "${FAKE_EARLY_GATE:-}" ]; then
  printf '%s\\n' 'live provider diagnostic' >&2
  while [ ! -e "$FAKE_EARLY_GATE" ]; do sleep 0.02; done
fi
if [ "${FAKE_EXIT_75:-0}" = 1 ]; then
  printf '%s\\n' 'temporarily unavailable' >&2
  exit 75
fi
if [ "${FAKE_REFUSAL:-0}" = 1 ]; then
  case " $* " in
    *" --output-format text "*) printf '%s\\n' 'usage limit exceeded' >&2; exit 1 ;;
  esac
  printf '%s\\n' '{"type":"system","subtype":"init","session_id":"refused-session"}' \\
    '{"type":"result","is_error":true,"errors":["usage limit exceeded"]}'
  exit 1
fi
case " $* " in
  *" --output-format text "*)
    [ "${FAKE_EMPTY_FINAL:-0}" = 1 ] || printf '%s\\n' 'Done.'
    exit 0 ;;
esac
printf '%s\\n' \\
'{"type":"system","subtype":"init","session_id":"claude-session","model":"claude-opus"}' \\
'{"type":"assistant","parent_tool_use_id":"parent-1","message":{"id":"m1","content":[{"type":"thinking","thinking":"THINKING"},{"type":"text","text":"Looking."},{"type":"tool_use","id":"call-1","name":"Bash","input":{"cmd":"ls"}}]}}' \\
'{"type":"user","parent_tool_use_id":"parent-1","message":{"content":[{"type":"tool_result","tool_use_id":"call-1","content":[{"type":"text","text":"FILES"}],"is_error":false}]}}'
if [ "${FAKE_EMPTY_FINAL:-0}" = 1 ]; then
  printf '%s\\n' '{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"call-1","content":"Checking quota"}]}}' \\
    '{"type":"result","subtype":"success","result":""}'
  exit 0
fi
if [ "${FAKE_NESTED:-0}" = 1 ]; then
  FAKE_NESTED=0 "$JAMSESSION_CLI" run claude new default high read inner || exit $?
fi
if [ -n "${FAKE_GATE:-}" ]; then
  printf '%s\\n' 'live provider diagnostic' >&2
  while [ ! -e "$FAKE_GATE" ]; do sleep 0.02; done
fi
printf '%s\\n' \\
'{"type":"assistant","message":{"id":"m2","content":[{"type":"text","text":"Done."}]}}' \\
'{"type":"result","subtype":"success","result":"Done.","total_cost_usd":0.25,"usage":{"input_tokens":11,"output_tokens":5,"cache_read_input_tokens":7,"cache_creation_input_tokens":3}}'
""", encoding="utf-8")
        self.bin.chmod(0o755)
        self.events = self.root / "events.jsonl"
        self.base = dict(os.environ)
        for key in ("JAMSESSION_HOME", "JAMSESSION_ADAPTER_DIR", "JAMSESSION_CLI",
                    "JAMSESSION_EVENTS", "JAMSESSION_EVENTS_PATH", "JAMSESSION_PROVIDER_CHILD"):
            self.base.pop(key, None)
        self.base.update(JAMSESSION_CONFIG=str(self.config), JAMSESSION_CLAUDE_BIN=str(self.bin),
                         FAKE_LOG=str(self.log), JAMSESSION_USAGE_REFRESH="0", JAMSESSION_USAGE_LINE="0",
                         JAMSESSION_ACCOUNTS=str(self.root / "no-accounts.toml"))

    def tearDown(self):
        self.temp.cleanup()

    def run_cli(self, *args):
        return subprocess.run([str(ROOT / "jamsession"), *args], env=self.base,
                              capture_output=True, text=True, timeout=60)

    def records(self):
        return [json.loads(line) for line in self.events.read_text(encoding="utf-8").splitlines()]

    def test_buffered_stdout_and_exit_code_are_identical_with_and_without_events(self):
        without = self.run_cli("run", "claude", "new", "default", "high", "read", "hi")
        with_events = self.run_cli("run", "--events", str(self.events),
                                  "claude", "new", "default", "high", "read", "hi")
        self.assertEqual(without.returncode, with_events.returncode)
        self.assertEqual(without.stdout, with_events.stdout)
        self.assertEqual("Done.\n", with_events.stdout)

    def test_stream_mode_stdout_and_exit_code_are_identical_with_and_without_events(self):
        without = self.run_cli("run", "--stream", "claude", "new", "default", "high", "read", "hi")
        with_events = self.run_cli("run", "--stream", "--events", str(self.events),
                                   "claude", "new", "default", "high", "read", "hi")
        self.assertEqual(without.returncode, with_events.returncode)
        self.assertEqual(without.stdout, with_events.stdout)

    def test_session_message_thinking_tool_pair_parent_and_usage(self):
        result = self.run_cli("run", "--events", str(self.events),
                             "claude", "new", "default", "high", "read", "hi")
        self.assertEqual(result.returncode, 0, result.stderr)
        records = [json.loads(line) for line in self.events.read_text(encoding="utf-8").splitlines()]
        types = [record["type"] for record in records]
        self.assertIn("session", types)
        self.assertIn("message", types)
        self.assertIn("thinking", types)
        self.assertIn("tool_call", types)
        self.assertIn("tool_result", types)
        self.assertIn("usage", types)
        session = next(record for record in records if record["type"] == "session")
        self.assertTrue(session["sessionId"])
        message = next(record for record in records if record["type"] == "message")
        self.assertEqual(message["parentId"], "parent-1")
        call = next(record for record in records if record["type"] == "tool_call")
        answer = next(record for record in records if record["type"] == "tool_result")
        self.assertEqual(call["callId"], answer["callId"])
        self.assertEqual(call["input"], {"cmd": "ls"})
        self.assertFalse(answer["isError"])
        self.assertEqual(answer["text"], "FILES")
        usage = next(record for record in records if record["type"] == "usage")
        self.assertEqual((usage["inputTokens"], usage["outputTokens"],
                          usage["cacheReadTokens"], usage["cacheWriteTokens"], usage["costUSD"]),
                         (11, 5, 7, 3, 0.25))

    def test_unwritable_destination_warns_and_run_succeeds(self):
        blocker = self.root / "also-not-a-directory"
        blocker.write_text("x", encoding="utf-8")
        result = self.run_cli("run", "--events", str(blocker / "child" / "e.jsonl"),
                             "claude", "new", "default", "high", "read", "hi")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "Done.\n")
        self.assertIn("warning: cannot write events", result.stderr)
        self.assertIn("session:", result.stderr)

    def test_flag_wins_over_environment(self):
        env = dict(self.base, JAMSESSION_EVENTS=str(self.root / "env.jsonl"))
        flag = self.root / "flag.jsonl"
        result = subprocess.run([str(ROOT / "jamsession"), "run", "--events", str(flag),
                                 "claude", "new", "default", "high", "read", "hi"],
                                env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(flag.exists())
        self.assertFalse((self.root / "env.jsonl").exists())

    def test_completed_blocks_and_provider_stderr_are_visible_before_the_reply(self):
        for gate_variable in ("FAKE_GATE", "FAKE_EARLY_GATE"):
            with self.subTest(gate_variable=gate_variable):
                gate = self.root / gate_variable
                self.events.unlink(missing_ok=True)
                command = [str(ROOT / "jamsession"), "run", "--events", str(self.events),
                           "claude", "new", "default", "high", "read", "hi"]
                with subprocess.Popen(command, env=dict(self.base, **{gate_variable: str(gate)}),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
                    try:
                        deadline = time.monotonic() + 5
                        live = []
                        seen_diagnostic = False
                        seen_message = False
                        while time.monotonic() < deadline and process.poll() is None:
                            if self.events.exists():
                                live = self.records()
                                seen_diagnostic = any(r.get("stream") == "stderr" and
                                                      r.get("line") == "live provider diagnostic" for r in live)
                                seen_message = any(r.get("text") == "Looking." for r in live)
                                if seen_diagnostic and (seen_message or gate_variable == "FAKE_EARLY_GATE"):
                                    break
                            time.sleep(0.02)
                        self.assertIsNone(process.poll())
                        self.assertTrue(seen_diagnostic, live)
                        self.assertEqual(seen_message, gate_variable == "FAKE_GATE", live)
                        self.assertEqual(live[0]["type"], "session", live)
                        self.assertFalse(any(r.get("text") == "Done." for r in live), live)
                    finally:
                        gate.touch()
                        stdout, stderr = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 0, stderr)
                self.assertEqual(stdout, b"Done.\n")
                self.assertEqual(sum(r["type"] == "session" for r in self.records()), 1)

    def test_empty_final_reply_never_returns_tool_output(self):
        self.base["FAKE_EMPTY_FINAL"] = "1"
        result = self.run_cli("run", "--events", str(self.events), "claude", "new", "default", "high", "read", "hi")
        self.assertEqual((result.returncode, result.stdout), (0, ""), result.stderr)
        self.assertTrue(any(r["type"] == "tool_result" and r["text"] == "Checking quota" for r in self.records()))

    def test_explicit_refusal_has_a_final_error_event(self):
        self.base["FAKE_EXIT_75"] = "1"
        result = self.run_cli("run", "--events", str(self.events), "claude", "new", "default", "high", "read", "hi")
        self.assertEqual(result.returncode, 75, result.stderr)
        final = self.records()[-1]
        self.assertEqual(final["type"], "error")
        self.assertIn("temporarily unavailable", final["text"])

    def test_file_truncates_even_when_no_provider_starts(self):
        self.events.write_text("old contents\n", encoding="utf-8")
        result = self.run_cli("run", "--events", str(self.events), "missing-provider", "new", "default",
                              "default", "read", "hi")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.events.read_bytes(), b"")

    def test_nested_run_does_not_reuse_the_configured_parents_file(self):
        self.config.write_text(f'JAMSESSION_EVENTS="{self.events}"\n', encoding="utf-8")
        self.base["FAKE_NESTED"] = "1"
        result = self.run_cli("run", "claude", "new", "default", "high", "read", "outer")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Done.\n")
        records = self.records()
        self.assertEqual(sum(r["type"] == "session" for r in records), 1)
        self.assertEqual(sum(r.get("text") == "Looking." for r in records), 1)

    def test_failover_preserves_both_attempts_and_refusal(self):
        routes = self.root / "routes.toml"
        routes.write_text('''[route.events-test]
rungs = [
    {provider = "claude", model = "fixture-claude", effort = "default"},
    {provider = "copilot", model = "fixture-copilot", effort = "default"},
]
''', encoding="utf-8")
        copilot = self.root / "copilot"
        copilot.write_text('''#!/bin/sh
printf '%s\\n' \\
'{"type":"session.start","data":{"sessionId":"next-session"}}' \\
'{"type":"assistant.message","data":{"content":"Final answer."}}'
''', encoding="utf-8")
        copilot.chmod(0o755)
        self.base.update(JAMSESSION_ROUTES=str(routes), JAMSESSION_COPILOT_BIN=str(copilot), FAKE_REFUSAL="1")
        self.events.write_text("old contents\n", encoding="utf-8")
        result = self.run_cli("run", "--events", str(self.events), "--min-usage", "0",
                              "--route", "events-test", "new", "read", "hi")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Final answer.\n")
        records = self.records()
        self.assertEqual([r["sessionId"] for r in records if r["type"] == "session"],
                         ["refused-session", "next-session"])
        self.assertEqual(records[0]["type"], "session")
        transition = next(i for i, r in enumerate(records) if r["type"] == "status")
        self.assertEqual(records[transition - 1]["type"], "error")
        self.assertIn("usage limit exceeded", records[transition - 1]["text"])
        self.assertEqual(records[transition + 1]["type"], "session")


if __name__ == "__main__":
    unittest.main()
