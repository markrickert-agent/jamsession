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


class AntigravityEventAdapterTests(unittest.TestCase):
    """agy step_update normalization: native tool steps pair up and raw is last resort."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="jamsession-events-agy-")
        self.root = Path(self.temp.name)
        self.config = self.root / "jamsession.conf"
        self.config.write_text("", encoding="utf-8")
        self.log = self.root / "args"
        self.bin = self.root / "agy"
        self.bin.write_text("""#!/usr/bin/env bash
if [ "${1:-}" = models ]; then
  printf '%s\\n' 'gemini-4-neon-medium Gemini 4 Neon (Medium)' 'gemini-4-neon-high Gemini 4 Neon (High)'
  exit 0
fi
printf '%s\\n' "$*" >"$FAKE_LOG"
if [ "${FAKE_AGY_MODE:-default}" = stream ]; then
  printf '%s\\n' \\
'{"event":"init","conversation_id":"agy-stream-2","init":{}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-stream-2","step_index":1,"state":"ACTIVE","step_type":"agent_response","text_delta":"First "}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-stream-2","step_index":11,"state":"DONE","step_type":"system_message"}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-stream-2","step_index":1,"state":"ACTIVE","step_type":"agent_response","text_delta":"Second"}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-stream-2","step_index":12,"state":"DONE"}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-stream-2","step_index":1,"state":"ACTIVE","step_type":"agent_response","text_delta":" tail"}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-stream-2","step_index":1,"state":"DONE","step_type":"agent_response","text_delta":"\\n"}}' \\
'{"event":"result","result":{"conversation_id":"agy-stream-2","status":"SUCCESS","response":"First \\n\\nSecond tail\\n","usage":{"total_tokens":9}}}'
  exit "${FAKE_EXIT:-0}"
fi
printf '%s\\n' \\
'{"event":"init","conversation_id":"agy-events-1","init":{}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":53,"state":"DONE","step_type":"system_message","duration_seconds":0.000220835}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":55,"state":"ACTIVE","step_type":"tool","tool_name":"read_file","tool_info":{"name":"read_file","parameters":{"Path":"/skills/grill-me/SKILL.md"}}}}'
if [ -n "${FAKE_AGY_GATE:-}" ]; then
  while [ ! -e "$FAKE_AGY_GATE" ]; do sleep 0.02; done
fi
printf '%s\\n' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":55,"state":"DONE","step_type":"tool","tool_name":"read_file","duration_seconds":0.553880588,"tool_info":{"name":"read_file","parameters":{"Path":"/skills/grill-me/SKILL.md"},"output":"30 lines, 2048 bytes"}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":3,"state":"ACTIVE","step_type":"tool","tool_name":"read_file","tool_info":{"name":"read_file","parameters":{"Path":"/workspace/nonexistent.txt"}}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":3,"state":"ERROR","step_type":"tool","tool_name":"read_file","duration_seconds":0.736278315,"tool_info":{"name":"read_file","parameters":{"Path":"/workspace/nonexistent.txt"},"error":{"type":"TOOL_ERROR","message":"file does not exist"}}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":9,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"ls -1 adapters"}}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":9,"state":"DONE","step_type":"tool","tool_name":"run_command","duration_seconds":0.625286454,"tool_info":{"name":"run_command","parameters":{"CommandLine":"ls -1 adapters"},"output":"Command exited with code 0.\\n\\nCommand output:\\nfile1\\n"}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":60,"state":"DONE","step_type":"tool","tool_name":"write_file","tool_info":{"name":"write_file","parameters":{"Path":"out.txt"},"output":"wrote 3 bytes"}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":70,"state":"DONE","step_type":"mystery_event"}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":71,"state":"WAITING","step_type":"tool","tool_name":"read_file","tool_info":{"name":"read_file","parameters":{"Path":"slow.txt"}}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":80,"state":"DONE","step_type":"tool","tool_info":{"parameters":{"Path":"nameless.txt"},"output":"ignored"}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":81,"state":"ERROR","step_type":"tool","tool_info":{"parameters":{"Path":"nameless.txt"},"error":{"type":"TOOL_ERROR","message":"boom"}}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":82,"state":"ERROR","step_type":"tool","tool_name":"delete_file","tool_info":{"name":"delete_file","parameters":{"Path":"locked.txt"},"error":{"type":"TOOL_ERROR","message":"permission denied"}}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":[],"state":"ACTIVE","step_type":"tool","tool_name":"list_dir","tool_info":{"name":"list_dir","parameters":{"Path":"."}}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":84,"state":"ERROR","step_type":"tool","tool_name":"fetch_url","tool_info":{"name":"fetch_url","parameters":{"url":"http://x"},"error":{"type":"TOOL_ERROR","error":{"message":"nested boom"}}}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":85,"state":"ACTIVE","step_type":"tool","tool_name":"duplicate_tool","tool_info":{"name":"duplicate_tool","parameters":{"n":1}}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":85,"state":"DONE","step_type":"tool","tool_name":"duplicate_tool","tool_info":{"name":"duplicate_tool","parameters":{"n":1},"output":"one"}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":85,"state":"DONE","step_type":"tool","tool_name":"duplicate_tool","tool_info":{"name":"duplicate_tool","parameters":{"n":1},"output":"two"}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":86,"state":"ACTIVE","step_type":"tool","tool_name":true,"tool_info":{"parameters":{"Path":"bool.txt"}}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":87,"state":"FAILED","step_type":"tool","tool_name":"fail_tool","tool_info":{"name":"fail_tool","parameters":{"n":1},"error":"failed hard"}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":88,"state":"CANCELLED","step_type":"tool","tool_name":"cancel_tool","tool_info":{"name":"cancel_tool","parameters":{"n":2}}}}' \\
'{"event":"step_update","step_update":{"conversation_id":"agy-events-1","step_index":89,"state":"CANCELED","step_type":"tool","tool_name":"canceled_tool","tool_info":{"name":"canceled_tool","parameters":{"n":3}}}}' \\
'{"event":"step_update","step_update":null}' \\
'{"event":"result","result":{"conversation_id":"agy-events-1","status":"SUCCESS","response":"Done.","usage":{"input_tokens":11,"output_tokens":5,"cache_read_tokens":7,"cache_write_tokens":3,"cost_usd":0.25,"total_tokens":4321}}}'
exit "${FAKE_EXIT:-0}"
""", encoding="utf-8")
        self.bin.chmod(0o755)
        self.events = self.root / "events.jsonl"
        self.base = dict(os.environ)
        for key in ("JAMSESSION_HOME", "JAMSESSION_ADAPTER_DIR", "JAMSESSION_CLI",
                    "JAMSESSION_EVENTS", "JAMSESSION_EVENTS_PATH", "JAMSESSION_PROVIDER_CHILD",
                    "JAMSESSION_ANTIGRAVITY_BIN", "JAMSESSION_STREAM", "JAMSESSION_STREAM_CLI"):
            self.base.pop(key, None)
        self.base.update(JAMSESSION_CONFIG=str(self.config),
                         JAMSESSION_ANTIGRAVITY_BIN=str(self.bin), FAKE_LOG=str(self.log),
                         JAMSESSION_USAGE_REFRESH="0", JAMSESSION_USAGE_LINE="0",
                         JAMSESSION_ACCOUNTS=str(self.root / "no-accounts.toml"))

    def tearDown(self):
        self.temp.cleanup()

    def run_cli(self, *args):
        return subprocess.run([str(ROOT / "jamsession"), *args], env=self.base,
                              capture_output=True, text=True, timeout=60)

    def records(self):
        return [json.loads(line) for line in self.events.read_text(encoding="utf-8").splitlines()]

    def events_for(self, call_id):
        return [r for r in self.records() if r.get("callId") == call_id]

    def test_step_updates_map_to_paired_tools_and_unknown_lines_stay_raw(self):
        result = self.run_cli("run", "--events", str(self.events),
                              "antigravity", "new", "default", "default", "read", "hi")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Done.")
        records = self.records()
        self.assertEqual(records[0]["type"], "session")
        self.assertIn("message", [r["type"] for r in records])
        self.assertIn("usage", [r["type"] for r in records])

        def call(name):
            return next(r for r in records if r["type"] == "tool_call" and r["name"] == name)

        def answer(call_id):
            return next(r for r in records if r["type"] == "tool_result" and r["callId"] == call_id)

        read_call = call("read_file")
        self.assertEqual(read_call["callId"], "agy-events-1:55")
        self.assertEqual(read_call["input"], {"Path": "/skills/grill-me/SKILL.md"})
        read_answer = answer("agy-events-1:55")
        self.assertFalse(read_answer["isError"])
        self.assertEqual(read_answer["text"], "30 lines, 2048 bytes")

        self.assertTrue(any(r["type"] == "tool_call" and r["callId"] == "agy-events-1:3"
                            for r in records))
        failed_call = answer("agy-events-1:3")
        self.assertTrue(failed_call["isError"])
        self.assertEqual(failed_call["text"], "file does not exist")

        shell_call = call("run_command")
        self.assertEqual(shell_call["callId"], "agy-events-1:9")
        self.assertEqual(shell_call["input"], {"CommandLine": "ls -1 adapters"})
        shell_answer = answer("agy-events-1:9")
        self.assertFalse(shell_answer["isError"])
        self.assertIn("file1", shell_answer["text"])

        orphan_call = call("write_file")
        orphan_index = records.index(orphan_call)
        self.assertEqual(orphan_call["callId"], "agy-events-1:60")
        self.assertEqual(records[orphan_index + 1]["type"], "tool_result")
        self.assertEqual(records[orphan_index + 1]["callId"], orphan_call["callId"])
        self.assertFalse(records[orphan_index + 1]["isError"])

        # An ERROR without an earlier ACTIVE line still emits an adjacent pair.
        retry_call = call("delete_file")
        retry_index = records.index(retry_call)
        self.assertEqual(retry_call["callId"], "agy-events-1:82")
        self.assertEqual(records[retry_index + 1]["type"], "tool_result")
        self.assertEqual(records[retry_index + 1]["callId"], "agy-events-1:82")
        self.assertTrue(records[retry_index + 1]["isError"])
        self.assertEqual(records[retry_index + 1]["text"], "permission denied")

        # A nested error object is still stringified into text.
        nested = answer("agy-events-1:84")
        self.assertTrue(nested["isError"])
        self.assertIsInstance(nested["text"], str)
        self.assertIn("nested boom", nested["text"])

        # A repeated DONE for the same step keeps a single result.
        duplicate = self.events_for("agy-events-1:85")
        self.assertEqual(sum(r["type"] == "tool_call" for r in duplicate), 1, duplicate)
        self.assertEqual(sum(r["type"] == "tool_result" for r in duplicate), 1, duplicate)
        self.assertEqual(duplicate[-1]["text"], "one")

        # Alternate terminal states still pair with their call.
        for call_id, text in (("agy-events-1:87", "failed hard"),
                              ("agy-events-1:88", "CANCELLED"),
                              ("agy-events-1:89", "CANCELED")):
            with self.subTest(call_id=call_id):
                terminal = self.events_for(call_id)
                self.assertEqual([r["type"] for r in terminal],
                                 ["tool_call", "tool_result"], terminal)
                self.assertTrue(terminal[1]["isError"], terminal)
                self.assertEqual(terminal[1]["text"], text)

        # Every expected pair is exactly one call and one result.
        expected = ("agy-events-1:55", "agy-events-1:3", "agy-events-1:9",
                    "agy-events-1:60", "agy-events-1:82", "agy-events-1:84",
                    "agy-events-1:85", "agy-events-1:87", "agy-events-1:88",
                    "agy-events-1:89")
        for call_id in expected:
            with self.subTest(call_id=call_id):
                paired = self.events_for(call_id)
                self.assertEqual(sum(r["type"] == "tool_call" for r in paired), 1, paired)
                self.assertEqual(sum(r["type"] == "tool_result" for r in paired), 1, paired)
        self.assertEqual(sum(r["type"] == "tool_call" for r in records), len(expected))
        self.assertEqual(sum(r["type"] == "tool_result" for r in records), len(expected))

        # Nameless and non-string-named steps stay raw and never orphan a result.
        for call_id in ("agy-events-1:80", "agy-events-1:81", "agy-events-1:86"):
            self.assertEqual(self.events_for(call_id), [])

        raw = [r for r in records if r["type"] == "raw"]
        self.assertEqual(len(raw), 7, raw)
        self.assertTrue(all(r["stream"] == "stdout" for r in raw), raw)
        self.assertTrue(any("mystery_event" in r["line"] for r in raw), raw)
        self.assertTrue(any('"state":"WAITING"' in r["line"] for r in raw), raw)
        self.assertTrue(any('"step_index":80' in r["line"] for r in raw), raw)
        self.assertTrue(any('"step_index":81' in r["line"] for r in raw), raw)
        self.assertTrue(any('"step_index":86' in r["line"] for r in raw), raw)
        self.assertTrue(any('"step_index":[]' in r["line"] for r in raw), raw)
        self.assertTrue(any('"step_update":null' in r["line"] for r in raw), raw)
        self.assertFalse(any("system_message" in r["line"] for r in raw), raw)

    def test_streamed_stdout_keeps_boundaries_for_system_message_and_skips_missing_step_type(self):
        self.base["FAKE_AGY_MODE"] = "stream"
        result = self.run_cli("run", "--stream", "--events", str(self.events),
                              "antigravity", "new", "default", "default", "read", "hi")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "First \n\nSecond tail\n")
        raw = [r for r in self.records() if r["type"] == "raw"]
        self.assertEqual(len(raw), 1, raw)
        self.assertEqual(raw[0]["stream"], "stdout")
        self.assertNotIn("step_type", raw[0]["line"])

    def test_active_tool_call_is_flushed_while_provider_still_streams(self):
        gate = self.root / "gate"
        command = [str(ROOT / "jamsession"), "run", "--events", str(self.events),
                   "antigravity", "new", "default", "default", "read", "hi"]
        with subprocess.Popen(command, env=dict(self.base, FAKE_AGY_GATE=str(gate)),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                deadline = time.monotonic() + 5
                live = []
                while time.monotonic() < deadline and process.poll() is None:
                    if self.events.exists():
                        live = self.records()
                        if any(r["type"] == "tool_call" and r["callId"] == "agy-events-1:55"
                               for r in live):
                            break
                    time.sleep(0.02)
                self.assertIsNone(process.poll())
                call = next(r for r in live if r["type"] == "tool_call")
                self.assertEqual(call["name"], "read_file")
                self.assertEqual(call["input"], {"Path": "/skills/grill-me/SKILL.md"})
                self.assertFalse(any(r["type"] == "tool_result" for r in live), live)
            finally:
                gate.touch()
                stdout, stderr = process.communicate(timeout=10)
        self.assertEqual(process.returncode, 0, stderr)
        self.assertEqual(stdout, b"Done.")
        self.assertTrue(any(r["type"] == "tool_result" and r["callId"] == "agy-events-1:55"
                            for r in self.records()))


if __name__ == "__main__":
    unittest.main()
