"""Event writer and untrusted/unclassified line behavior, with fake providers."""

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "adapters"))
SPEC = importlib.util.spec_from_file_location("jamsession_events", ROOT / "adapters" / "_jamsession_events.py")
events_module = importlib.util.module_from_spec(SPEC)
sys.modules["jamsession_events"] = events_module
SPEC.loader.exec_module(events_module)
AGY_SPEC = importlib.util.spec_from_file_location(
    "jamsession_antigravity_events", ROOT / "adapters" / "_jamsession_antigravity_events.py")
agy_events_module = importlib.util.module_from_spec(AGY_SPEC)
sys.modules["jamsession_antigravity_events"] = agy_events_module
AGY_SPEC.loader.exec_module(agy_events_module)

EventWriter = events_module.EventWriter


class CountingOpen:
    """Stands in for `open` in the antigravity module and counts bytes read."""

    def __init__(self):
        self.bytes = 0
        self.opens = 0

    def __call__(self, *args, **kwargs):
        self.opens += 1
        handle = open(*args, **kwargs)
        counter = self

        class Handle:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                handle.close()

            def fileno(self):
                return handle.fileno()

            def seek(self, *seek_args):
                return handle.seek(*seek_args)

            def read(self, *read_args):
                data = handle.read(*read_args)
                counter.bytes += len(data)
                return data

        return Handle()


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

    def test_short_write_rolls_back_the_incomplete_record(self):
        path = self.root / "short.jsonl"
        writer = EventWriter(path)
        self.assertTrue(writer.session("fixture"))
        real_write = os.write

        def short_write(fd, line):
            return real_write(fd, line[:10])

        with mock.patch.object(events_module.os, "write", side_effect=short_write):
            self.assertFalse(writer.message("partial record"))
        self.assertTrue(writer.failed)
        followup = EventWriter(path)
        self.assertTrue(followup.message("complete record"))
        followup.close()
        records = self.read(path)
        self.assertEqual([record["type"] for record in records], ["session", "message"])
        self.assertEqual(records[1]["text"], "complete record")

    def test_fifo_destination_is_rejected_without_hanging(self):
        warnings = []

        class Sink:
            def write(self, text):
                warnings.append(text)

            def flush(self):
                pass

        fifo = self.root / "events.fifo"
        os.mkfifo(fifo)
        writer = EventWriter(fifo, stream=Sink())
        self.assertFalse(writer.open())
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
        self.assertEqual(result.stderr.count("warning: cannot write events"), 1)
        self.assertIn("session:", result.stderr)

    def test_readerless_fifo_warns_and_run_succeeds(self):
        fifo = self.root / "events.fifo"
        os.mkfifo(fifo)
        result = subprocess.run([str(ROOT / "jamsession"), "run", "--events", str(fifo),
                                 "claude", "new", "default", "high", "read", "hi"],
                                env=self.base, capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Done.\n")
        self.assertIn("warning: cannot write events", result.stderr)
        self.assertTrue(stat.S_ISFIFO(os.stat(fifo).st_mode))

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
        self.home = self.root / "home"
        self.home.mkdir()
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
if [ -n "${FAKE_AGY_STREAM_FILE:-}" ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      "@sleep "*) sleep "${line#@sleep }" ;;
      "@row "*) printf '%s\\n' "${line#@row }" >>"$FAKE_AGY_TRANSCRIPT" ;;
      *) printf '%s\\n' "$line" ;;
    esac
  done <"$FAKE_AGY_STREAM_FILE"
  exit "${FAKE_EXIT:-0}"
fi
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
        self.base.update(HOME=str(self.home), JAMSESSION_CONFIG=str(self.config),
                         JAMSESSION_ANTIGRAVITY_BIN=str(self.bin), FAKE_LOG=str(self.log),
                         JAMSESSION_USAGE_REFRESH="0", JAMSESSION_USAGE_LINE="0",
                         JAMSESSION_ACCOUNTS=str(self.root / "no-accounts.toml"))

    def tearDown(self):
        self.temp.cleanup()

    def run_cli(self, *args, env=None):
        result = subprocess.run([str(ROOT / "jamsession"), *args], env=env or self.base,
                                capture_output=True, text=True, timeout=60)
        self.assertNotIn("Traceback", result.stderr)
        return result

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

    # --- transcript enrichment fixtures -------------------------------------

    def write_transcript(self, rows, home=None, conversation="agy-events-1"):
        path = (Path(home or self.home) / ".gemini" / "antigravity-cli" / "brain" / conversation /
                ".system_generated" / "logs" / "transcript_full.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    @staticmethod
    def transcript_rows():
        return [
            {"step_index": 0, "source": "USER", "type": "USER_INPUT", "status": "DONE",
             "content": "Read the note."},
            {"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
             "thinking": "Check both files.",
             "tool_calls": [{"name": "read_file", "args": {"Path": "/tmp/note.txt"}},
                            {"name": "read_file", "args": {"Path": "/tmp/missing.txt"}}]},
            {"step_index": 2, "source": "MODEL", "type": "GENERIC", "status": "DONE",
             "content": "Created At: A\nCompleted At: B\nShowing lines 1-2 of 2\n1: line one\n2: line two"},
            {"step_index": 3, "source": "MODEL", "type": "GENERIC", "status": "ERROR",
             "error": "file does not exist",
             "content": "Created At: A\nCompleted At: B\nEncountered error in step execution: file does not exist"},
            {"step_index": 4, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
             "content": "Done."},
        ]

    @staticmethod
    def shared_stream(state="DONE"):
        updates = [
            {"event": "init", "conversation_id": "agy-events-1", "init": {}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 2, "state": "ACTIVE",
                "step_type": "tool", "tool_name": "read_file",
                "tool_info": {"name": "read_file", "parameters": {"Path": "/tmp/note.txt"}}}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 2, "state": "DONE",
                "step_type": "tool", "tool_name": "read_file", "duration_seconds": 0.5,
                "tool_info": {"name": "read_file", "parameters": {"Path": "/tmp/note.txt"},
                              "output": "2 lines, 28 bytes"}}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 3, "state": "ERROR",
                "step_type": "tool", "tool_name": "read_file", "duration_seconds": 0.1,
                "tool_info": {"name": "read_file", "parameters": {"Path": "/tmp/missing.txt"},
                              "error": {"type": "TOOL_ERROR", "message": "file does not exist"}}}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 4, "state": "DONE",
                "step_type": "agent_response", "text_delta": "Done."}},
            {"event": "result", "result": {
                "conversation_id": "agy-events-1", "status": "SUCCESS", "response": "Done.",
                "usage": {"input_tokens": 11, "output_tokens": 5, "total_tokens": 4321}}},
        ]
        if state == "FAILED":
            updates[-1] = {"event": "result", "result": {
                "conversation_id": "agy-events-1", "status": "FAILED", "response": "Done.",
                "error": "provider failed", "usage": {"total_tokens": 4321}}}
        return "".join(json.dumps(update) + "\n" for update in updates)

    def use_stream(self, text):
        self.stream_file = self.root / "stream.jsonl"
        self.stream_file.write_text(text, encoding="utf-8")
        self.base["FAKE_AGY_STREAM_FILE"] = str(self.stream_file)

    def write_fixture(self):
        self.write_transcript(self.transcript_rows())
        self.use_stream(self.shared_stream())

    def semantic(self):
        return [(r["type"], r.get("callId") or r.get("text")) for r in self.records()
                if r["type"] != "raw"]

    def run_events(self, *extra, env=None):
        return self.run_cli("run", "--events", str(self.events), *extra,
                            "antigravity", "new", "default", "default", "read", "hi", env=env)

    def test_transcript_enriches_read_and_orders_planner_thinking(self):
        self.write_fixture()
        result = self.run_events()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Done.")
        records = self.records()
        self.assertEqual(self.semantic(), [
            ("session", None), ("thinking", "Check both files."),
            ("tool_call", "agy-events-1:2"), ("tool_result", "agy-events-1:2"),
            ("tool_call", "agy-events-1:3"), ("tool_result", "agy-events-1:3"),
            ("message", "Done."), ("usage", None)])
        thinking = [r for r in records if r["type"] == "thinking"]
        self.assertEqual([r["text"] for r in thinking], ["Check both files."])
        read = self.events_for("agy-events-1:2")
        self.assertEqual(read[-1]["text"], "Showing lines 1-2 of 2\n1: line one\n2: line two")
        self.assertFalse(read[-1]["isError"])
        failed = self.events_for("agy-events-1:3")
        self.assertEqual(failed[-1]["text"], "file does not exist")
        self.assertTrue(failed[-1]["isError"])

    def test_transcript_thinking_without_tools_precedes_message(self):
        rows = self.transcript_rows()
        rows[4] = {"step_index": 4, "source": "MODEL", "type": "PLANNER_RESPONSE",
                   "status": "DONE", "thinking": "Prepare answer.", "content": "Done."}
        self.write_transcript(rows)
        updates = [
            {"event": "init", "conversation_id": "agy-events-1", "init": {}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 4, "state": "DONE",
                "step_type": "agent_response", "text_delta": "Done."}},
            {"event": "result", "result": {"conversation_id": "agy-events-1", "status": "SUCCESS",
                                           "response": "Done.", "usage": {"total_tokens": 4321}}},
        ]
        self.use_stream("".join(json.dumps(u) + "\n" for u in updates))
        result = self.run_events()
        self.assertEqual(result.returncode, 0, result.stderr)
        types = [r["type"] for r in self.records()]
        self.assertNotIn("tool_call", types)
        self.assertNotIn("tool_result", types)
        thinking = [i for i, r in enumerate(self.records()) if r["type"] == "thinking"]
        self.assertEqual(len(thinking), 1)
        self.assertEqual(self.records()[thinking[0]]["text"], "Prepare answer.")
        self.assertLess(thinking[0], next(i for i, r in enumerate(self.records()) if r["type"] == "message"))

    def test_transcript_thinking_is_not_replayed_for_resume(self):
        rows = [
            {"step_index": 0, "source": "USER", "type": "USER_INPUT", "status": "DONE",
             "content": "Earlier request."},
            {"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
             "thinking": "Old reasoning.",
             "tool_calls": [{"name": "read_file", "args": {"Path": "/tmp/old.txt"}}]},
            {"step_index": 2, "source": "MODEL", "type": "GENERIC", "status": "DONE",
             "content": "Created At: A\nCompleted At: B\nold file contents"},
            {"step_index": 3, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
             "thinking": "New reasoning."},
        ]
        self.write_transcript(rows)
        updates = [
            {"event": "init", "conversation_id": "agy-events-1", "init": {}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 3, "state": "DONE",
                "step_type": "agent_response", "text_delta": "Done."}},
            {"event": "result", "result": {"conversation_id": "agy-events-1", "status": "SUCCESS",
                                           "response": "Done.", "usage": {"total_tokens": 4321}}},
        ]
        self.use_stream("".join(json.dumps(u) + "\n" for u in updates))
        result = self.run_events()
        self.assertEqual(result.returncode, 0, result.stderr)
        records = self.records()
        self.assertEqual([r["text"] for r in records if r["type"] == "thinking"], ["New reasoning."])
        self.assertNotIn("Old reasoning.", self.events.read_text(encoding="utf-8"))
        self.assertNotIn("old file contents", self.events.read_text(encoding="utf-8"))
        self.assertFalse(any(r["type"] in ("tool_call", "tool_result") for r in records))

    def test_native_and_transcript_thinking_are_deduplicated(self):
        self.write_transcript(self.transcript_rows())
        updates = [
            {"event": "init", "conversation_id": "agy-events-1", "init": {}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 1, "state": "ACTIVE",
                "step_type": "thought", "thinking_delta": "Check "}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 1, "state": "ACTIVE",
                "step_type": "thought", "thinking_delta": "both files."}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 1, "state": "DONE",
                "step_type": "thought"}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 2, "state": "ACTIVE",
                "step_type": "tool", "tool_name": "read_file",
                "tool_info": {"name": "read_file", "parameters": {"Path": "/tmp/note.txt"}}}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 2, "state": "DONE",
                "step_type": "tool", "tool_name": "read_file",
                "tool_info": {"name": "read_file", "parameters": {"Path": "/tmp/note.txt"},
                              "output": "2 lines, 28 bytes"}}},
            {"event": "result", "result": {"conversation_id": "agy-events-1", "status": "SUCCESS",
                                           "response": "Done.", "usage": {"total_tokens": 4321}}},
        ]
        self.use_stream("".join(json.dumps(u) + "\n" for u in updates))
        result = self.run_events()
        self.assertEqual(result.returncode, 0, result.stderr)
        thinking = [r for r in self.records() if r["type"] == "thinking"]
        self.assertEqual(len(thinking), 1, thinking)
        self.assertEqual(thinking[0]["text"], "Check both files.")

    def test_terminal_only_tool_and_duplicate_done_keep_one_pair(self):
        self.write_transcript(self.transcript_rows())
        updates = [
            {"event": "init", "conversation_id": "agy-events-1", "init": {}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 2, "state": "DONE",
                "step_type": "tool", "tool_name": "read_file",
                "tool_info": {"name": "read_file", "parameters": {"Path": "/tmp/note.txt"},
                              "output": "2 lines, 28 bytes"}}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 2, "state": "DONE",
                "step_type": "tool", "tool_name": "read_file",
                "tool_info": {"name": "read_file", "parameters": {"Path": "/tmp/note.txt"},
                              "output": "2 lines, 28 bytes"}}},
            {"event": "result", "result": {"conversation_id": "agy-events-1", "status": "SUCCESS",
                                           "response": "Done.", "usage": {"total_tokens": 4321}}},
        ]
        self.use_stream("".join(json.dumps(u) + "\n" for u in updates))
        result = self.run_events()
        self.assertEqual(result.returncode, 0, result.stderr)
        records = self.records()
        self.assertEqual([r["text"] for r in records if r["type"] == "thinking"],
                         ["Check both files."])
        pair = self.events_for("agy-events-1:2")
        self.assertEqual([r["type"] for r in pair], ["tool_call", "tool_result"])
        self.assertEqual(pair[1]["text"], "Showing lines 1-2 of 2\n1: line one\n2: line two")

    def test_transcript_misses_preserve_stream_fallbacks(self):
        base_rows = self.transcript_rows()
        cases = {
            "absent": None,
            "missing index": [row for row in base_rows if row["step_index"] != 2],
            "malformed json": "not json\n{\"broken\":\n",
            "incomplete final line": "".join(json.dumps(row) + "\n" for row in base_rows if row["step_index"] != 2)
                                     + json.dumps(base_rows[2])[:20],
            "running row": [dict(base_rows[2], status="RUNNING")],
            "wrong step type": [dict(base_rows[2], type="PLANNER_RESPONSE")],
            "mismatched status": [dict(base_rows[2], status="ERROR")],
        }
        # These cases keep the planner row, so only its thinking is added.
        with_planner = {"missing index", "incomplete final line"}
        for name, rows in cases.items():
            with self.subTest(name=name):
                self.events.unlink(missing_ok=True)
                if rows is None:
                    transcript = self.home / ".gemini" / "antigravity-cli" / "brain" / "agy-events-1" / \
                        ".system_generated" / "logs" / "transcript_full.jsonl"
                    transcript.unlink(missing_ok=True)
                elif isinstance(rows, str):
                    path = self.write_transcript([])
                    path.write_text(rows, encoding="utf-8")
                else:
                    self.write_transcript(rows)
                self.use_stream(self.shared_stream())
                result = self.run_events()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, "Done.")
                expected = [("session", None, None)]
                if name in with_planner:
                    expected.append(("thinking", "Check both files.", None))
                expected += [
                    ("tool_call", "agy-events-1:2", None),
                    ("tool_result", "agy-events-1:2", "2 lines, 28 bytes", False),
                    ("tool_call", "agy-events-1:3", None),
                    ("tool_result", "agy-events-1:3", "file does not exist", True),
                    ("message", "Done.", None),
                    ("usage", None, None),
                ]
                actual = []
                for r in self.records():
                    if r["type"] == "tool_result":
                        actual.append((r["type"], r["callId"], r["text"], r["isError"]))
                    else:
                        actual.append((r["type"], r.get("callId") or r.get("text"), None))
                self.assertEqual(actual, expected)

    def test_streamed_response_thinking_survives_late_planner_row(self):
        path = self.write_transcript([
            {"step_index": 0, "source": "USER", "type": "USER_INPUT", "status": "DONE",
             "content": "Say hello."}])
        self.base["FAKE_AGY_TRANSCRIPT"] = str(path)
        planner = {"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
                   "thinking": "Greet briefly.", "content": "Hello"}

        def delta(state, text):
            return json.dumps({"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 1, "state": state,
                "step_type": "agent_response", "text_delta": text}})

        # The row lands well after the first delta's lookup window would close.
        lines = [
            json.dumps({"event": "init", "conversation_id": "agy-events-1", "init": {}}),
            delta("ACTIVE", "Hel"),
            "@sleep 0.4",
            "@row " + json.dumps(planner),
            delta("ACTIVE", "l"),
            delta("DONE", "o"),
            json.dumps({"event": "result", "result": {
                "conversation_id": "agy-events-1", "status": "SUCCESS", "response": "Hello",
                "usage": {"total_tokens": 4321}}}),
        ]
        self.use_stream("".join(line + "\n" for line in lines))
        result = self.run_cli("run", "--stream", "--events", str(self.events),
                              "antigravity", "new", "default", "default", "read", "hi")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Hello\n")
        self.assertEqual(self.semantic(), [
            ("session", None), ("thinking", "Greet briefly."), ("message", "Hello"), ("usage", None)])

    def test_transcript_enrichment_preserves_streamed_stdout(self):
        self.write_fixture()
        with_events = self.run_cli("run", "--stream", "--events", str(self.events),
                                   "antigravity", "new", "default", "default", "read", "hi")
        without = self.run_cli("run", "--stream", "antigravity", "new", "default", "default",
                               "read", "hi")
        self.assertEqual(with_events.returncode, 0, with_events.stderr)
        self.assertEqual(without.returncode, 0, without.stderr)
        self.assertEqual(with_events.stdout, "Done.\n")
        self.assertEqual(without.stdout, "Done.\n")
        self.assertIn("thinking", [r["type"] for r in self.records()])

    def test_transcript_lookup_uses_effective_home(self):
        alt_home = self.root / "alt-home"
        alt_home.mkdir()
        self.write_transcript(self.transcript_rows(), home=alt_home)
        self.use_stream(self.shared_stream())
        result = self.run_events(env=dict(self.base, HOME=str(alt_home)))
        self.assertEqual(result.returncode, 0, result.stderr)
        read = self.events_for("agy-events-1:2")
        self.assertEqual(read[-1]["text"], "Showing lines 1-2 of 2\n1: line one\n2: line two")

    def test_transcript_large_command_output_is_preserved(self):
        body = "x" * 70000 + "\nEND\n"
        rows = [
            {"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
             "thinking": "Run it.",
             "tool_calls": [{"name": "run_command", "args": {"CommandLine": "big"}}]},
            {"step_index": 2, "source": "MODEL", "type": "GENERIC", "status": "DONE",
             "content": "Created At: A\nCompleted At: B\n" + body},
        ]
        self.write_transcript(rows)
        updates = [
            {"event": "init", "conversation_id": "agy-events-1", "init": {}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 2, "state": "ACTIVE",
                "step_type": "tool", "tool_name": "run_command",
                "tool_info": {"name": "run_command", "parameters": {"CommandLine": "big"}}}},
            {"event": "step_update", "step_update": {
                "conversation_id": "agy-events-1", "step_index": 2, "state": "DONE",
                "step_type": "tool", "tool_name": "run_command",
                "tool_info": {"name": "run_command", "parameters": {"CommandLine": "big"},
                              "output": "summary"}}},
            {"event": "result", "result": {"conversation_id": "agy-events-1", "status": "SUCCESS",
                                           "response": "Done.", "usage": {"total_tokens": 4321}}},
        ]
        self.use_stream("".join(json.dumps(u) + "\n" for u in updates))
        result = self.run_events()
        self.assertEqual(result.returncode, 0, result.stderr)
        answers = [r for r in self.records() if r["type"] == "tool_result"]
        self.assertEqual(len(answers), 1)
        self.assertEqual(answers[0]["text"], body)
        self.assertIn("END\n", answers[0]["text"])

    def test_transcript_unrelated_fields_are_not_exported(self):
        rows = self.transcript_rows()
        rows[0]["content"] = "SENTINEL-USER-INPUT"
        rows[1]["content"] = "SENTINEL-UNRELATED-PLANNER"
        rows[1]["extra"] = "SENTINEL-UNUSED-FIELD"
        self.write_transcript(rows)
        self.use_stream(self.shared_stream())
        result = self.run_events()
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.events.read_text(encoding="utf-8")
        for sentinel in ("SENTINEL-USER-INPUT", "SENTINEL-UNRELATED-PLANNER", "SENTINEL-UNUSED-FIELD"):
            with self.subTest(sentinel=sentinel):
                self.assertNotIn(sentinel, output)
                self.assertNotIn(sentinel, result.stdout)
                self.assertNotIn(sentinel, result.stderr)


class AntigravityTranscriptTests(unittest.TestCase):
    """Bounded retry and transcript parsing without launching a provider."""

    Conversation = "agy-events-1"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="jamsession-transcript-")
        self.root = Path(self.temp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.original_home = os.environ.get("HOME")
        os.environ["HOME"] = str(self.home)

    def tearDown(self):
        if self.original_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = self.original_home
        self.temp.cleanup()

    def write(self, rows):
        path = (self.home / ".gemini" / "antigravity-cli" / "brain" / self.Conversation /
                ".system_generated" / "logs" / "transcript_full.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def append(self, data):
        path = (self.home / ".gemini" / "antigravity-cli" / "brain" / self.Conversation /
                ".system_generated" / "logs" / "transcript_full.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab") as handle:
            handle.write(data)
        return path

    @staticmethod
    def line(row):
        return (json.dumps(row) + "\n").encode("utf-8")

    @staticmethod
    def generic(index, body, status="DONE"):
        return {"step_index": index, "type": "GENERIC", "status": status,
                "content": "Created At: A\nCompleted At: B\n" + body}

    def tool_update(self, state="DONE", index=2, output="fallback"):
        return {"conversation_id": self.Conversation, "step_index": index, "state": state,
                "step_type": "tool", "tool_name": "read_file",
                "tool_info": {"name": "read_file", "parameters": {"Path": "/tmp/note.txt"},
                              "output": output}}

    def messages(self, path):
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    def test_strip_tool_headers_removes_repeated_pairs_only(self):
        content = "Created At: A\nCompleted At: B\nCreated At: A\nCompleted At: B\n  first\nCreated At: inside\n\n"
        self.assertEqual(agy_events_module.strip_tool_headers(content),
                         "  first\nCreated At: inside\n\n")
        self.assertEqual(agy_events_module.strip_tool_headers("Created At: A\nbody"), "Created At: A\nbody")
        self.assertEqual(agy_events_module.strip_tool_headers("plain"), "plain")

    def test_transcript_retry_reads_late_row(self):
        path = self.root / "events.jsonl"
        planner = {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE",
                   "tool_calls": [{"name": "read_file", "args": {"Path": "/tmp/note.txt"}}]}
        self.write([planner])
        clock = [0.0]
        sleep_calls = []

        def advance(seconds):
            sleep_calls.append(seconds)
            clock[0] += seconds
            if len(sleep_calls) == 1:
                self.write([planner, {"step_index": 2, "type": "GENERIC", "status": "RUNNING",
                                      "content": "Created At: A\nCompleted At: B\npartial"}])
            elif len(sleep_calls) == 2:
                self.write([planner, {"step_index": 2, "type": "GENERIC", "status": "DONE",
                                      "content": "Created At: A\nCompleted At: B\nlate body"}])

        with mock.patch.object(agy_events_module, "monotonic", lambda: clock[0]), \
                mock.patch.object(agy_events_module, "sleep", advance):
            events = agy_events_module.AntigravityEvents(path, self.Conversation, "model")
            events.handle(self.tool_update("ACTIVE"), "line", self.Conversation)
            events.handle(self.tool_update("DONE"), "line", self.Conversation)
            events.finish()
        events._writer.close()
        self.assertEqual(len(sleep_calls), 2)
        for actual, expected in zip(sleep_calls, [0.025, 0.05]):
            self.assertAlmostEqual(actual, expected)
        records = self.messages(path)
        self.assertEqual([r["type"] for r in records], ["session", "tool_call", "tool_result"])
        self.assertEqual(records[-1]["text"], "late body")
        self.assertFalse(records[-1]["isError"])

    def test_planner_without_thinking_does_not_wait(self):
        path = self.root / "events.jsonl"
        self.write([
            {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE",
             "tool_calls": [{"name": "read_file", "args": {"Path": "/tmp/note.txt"}}]},
            {"step_index": 2, "type": "GENERIC", "status": "DONE",
             "content": "Created At: A\nCompleted At: B\nbody"},
            {"step_index": 3, "type": "PLANNER_RESPONSE", "status": "DONE", "content": "Done."},
        ])
        sleeps = []
        with mock.patch.object(agy_events_module, "monotonic", lambda: 0.0), \
                mock.patch.object(agy_events_module, "sleep", sleeps.append):
            events = agy_events_module.AntigravityEvents(path, self.Conversation, "model")
            events.handle(self.tool_update("ACTIVE"), "line", self.Conversation)
            events.handle(self.tool_update("DONE"), "line", self.Conversation)
            events.handle({"conversation_id": self.Conversation, "step_index": 3, "state": "DONE",
                           "step_type": "agent_response", "text_delta": "Done."},
                          "line", self.Conversation, message_text="Done.")
            events.finish()
        events._writer.close()
        self.assertEqual(sleeps, [])
        records = self.messages(path)
        self.assertEqual([r["type"] for r in records],
                         ["session", "tool_call", "tool_result", "message"])
        self.assertEqual(records[2]["text"], "body")

    def test_lookup_exception_falls_back_to_stream(self):
        path = self.root / "events.jsonl"
        self.write([
            {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "thinking": "Think.",
             "tool_calls": [{"name": "read_file", "args": {}}, {"name": "read_file", "args": {}}]},
            {"step_index": 2, "type": "GENERIC", "status": "DONE",
             "content": "Created At: A\nCompleted At: B\nbody"},
            {"step_index": 3, "type": "GENERIC", "status": "ERROR", "error": "transcript error"},
        ])
        failed = self.tool_update("ERROR", index=3, output=None)
        failed["tool_info"]["error"] = {"type": "TOOL_ERROR", "message": "stream error"}
        boom = mock.Mock(side_effect=RuntimeError("lookup failed"))
        with mock.patch.object(agy_events_module.Transcript, "refresh", boom):
            events = agy_events_module.AntigravityEvents(path, self.Conversation, "model")
            events.handle(self.tool_update("ACTIVE", output=None), "line", self.Conversation)
            events.handle(self.tool_update("DONE"), "line", self.Conversation)
            events.handle(failed, "line", self.Conversation)
            events.finish()
        events._writer.close()
        self.assertTrue(boom.called)
        records = self.messages(path)
        self.assertEqual([(r["type"], r.get("callId")) for r in records], [
            ("session", None),
            ("tool_call", "agy-events-1:2"), ("tool_result", "agy-events-1:2"),
            ("tool_call", "agy-events-1:3"), ("tool_result", "agy-events-1:3")])
        self.assertEqual((records[2]["text"], records[2]["isError"]), ("fallback", False))
        self.assertEqual((records[4]["text"], records[4]["isError"]), ("stream error", True))

    def test_deeply_nested_transcript_row_is_skipped(self):
        path = self.write([])
        nested = '{"step_index":9,"x":' + "[" * 200000 + "]" * 200000 + "}\n"
        good = json.dumps({"step_index": 2, "type": "GENERIC", "status": "DONE",
                           "content": "Created At: A\nCompleted At: B\nbody"}) + "\n"
        path.write_text(nested + good, encoding="utf-8")
        transcript = agy_events_module.Transcript(self.Conversation)
        self.assertTrue(transcript.refresh())
        self.assertEqual(transcript.tool_text(2, "DONE"), "body")

    def test_planner_for_tool_stops_at_nearest_planner(self):
        self.write([
            {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "thinking": "Old.",
             "tool_calls": [{"name": "read_file"}] * 5},
            {"step_index": 4, "type": "PLANNER_RESPONSE", "status": "DONE", "thinking": "New.",
             "tool_calls": [{"name": "run_command"}]},
        ])
        transcript = agy_events_module.Transcript(self.Conversation)
        self.assertTrue(transcript.refresh())
        self.assertEqual(transcript.planner_for_tool(5, "run_command"), 4)
        self.assertIsNone(transcript.planner_for_tool(6, "read_file"))
        self.assertEqual(transcript.planner_for_tool(3, "read_file"), 1)

    def test_transcript_retry_expires_at_original_deadline(self):
        path = self.root / "events.jsonl"
        clock = [0.0]
        sleeps = []

        def advance(seconds):
            sleeps.append(seconds)
            clock[0] += seconds

        agy_events_module.monotonic = lambda: clock[0]
        agy_events_module.sleep = advance
        events = agy_events_module.AntigravityEvents(path, self.Conversation, "model")
        try:
            events.handle(self.tool_update(), "line", self.Conversation)
            events.finish()
        finally:
            agy_events_module.monotonic = time.monotonic
            agy_events_module.sleep = time.sleep
        self.assertEqual(len(sleeps), 3)
        for actual, expected in zip(sleeps, [0.025, 0.05, 0.075]):
            self.assertAlmostEqual(actual, expected)
        events._writer.close()
        records = self.messages(path)
        self.assertEqual([r["type"] for r in records],
                         ["session", "tool_call", "tool_result"])
        self.assertEqual(records[-1]["text"], "fallback")

        # A queued update whose deadline has already passed falls back at once.
        sleeps.clear()
        expired = []

        def expired_probe():
            expired.append(True)
            return None

        count_before = len(self.messages(path))
        events = agy_events_module.AntigravityEvents(path, self.Conversation, "model")
        try:
            self.assertIsNone(events._wait(-1.0, expired_probe))
        finally:
            events.finish()
            agy_events_module.monotonic = time.monotonic
            agy_events_module.sleep = time.sleep
        self.assertEqual(len(expired), 1)
        self.assertEqual(sleeps, [])
        events._writer.close()
        self.assertEqual(len(self.messages(path)), count_before)

    def test_transcript_refresh_replaces_running_row(self):
        self.write([{"step_index": 2, "type": "GENERIC", "status": "RUNNING",
                     "content": "Created At: A\nCompleted At: B\npartial"}])
        transcript = agy_events_module.Transcript(self.Conversation)
        self.assertTrue(transcript.refresh())
        self.assertIsNone(transcript.tool_text(2, "DONE"))
        time.sleep(0.01)
        path = self.write([{"step_index": 2, "type": "GENERIC", "status": "DONE",
                            "content": "Created At: A\nCompleted At: B\ncomplete body"}])
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
        transcript.refresh()
        self.assertEqual(transcript.tool_text(2, "DONE"), "complete body")

    def test_transcript_rejects_unsafe_conversation_ids(self):
        brain = self.home / ".gemini" / "antigravity-cli" / "brain"
        brain.mkdir(parents=True)
        leaked = [
            {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE",
             "thinking": "LEAKED THINKING", "tool_calls": [{"name": "read_file"}]},
            {"step_index": 2, "type": "GENERIC", "status": "DONE", "content": "LEAKED CONTENT"},
        ]
        absolute = self.root / "absolute"
        for unsafe in ("../other", str(absolute), ".", ".."):
            with self.subTest(conversation=unsafe):
                target = brain / unsafe / ".system_generated" / "logs" / "transcript_full.jsonl"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("".join(json.dumps(row) + "\n" for row in leaked),
                                  encoding="utf-8")
                path = self.root / ("events-%d.jsonl" % abs(hash(unsafe)))
                events = agy_events_module.AntigravityEvents(path, unsafe, "model")
                update = {"conversation_id": unsafe, "step_index": 2, "state": "DONE",
                          "step_type": "tool", "tool_name": "read_file",
                          "tool_info": {"name": "read_file", "parameters": {"Path": "/x"},
                                        "output": "safe fallback"}}
                events.session(unsafe)
                events.handle(update, "line", unsafe)
                events.finish()
                events._writer.close()
                self.assertEqual(events._transcripts, {})
                records = self.messages(path)
                self.assertEqual([r["type"] for r in records],
                                 ["session", "tool_call", "tool_result"])
                self.assertEqual(records[-1]["text"], "safe fallback")
                self.assertIs(records[-1]["isError"], False)
                self.assertNotIn("LEAKED", path.read_text(encoding="utf-8"))

    def test_transcript_refresh_reads_only_appended_bytes(self):
        transcript = agy_events_module.Transcript(self.Conversation)
        first = self.line(self.generic(2, "first body"))
        self.append(first)
        counter = CountingOpen()
        with mock.patch.object(agy_events_module, "open", counter, create=True):
            self.assertTrue(transcript.refresh())
            self.assertEqual(counter.bytes, len(first))
            self.assertEqual(transcript._offset, len(first))
            counter.bytes = 0
            second = self.line(self.generic(3, "second body"))
            self.append(second)
            self.assertTrue(transcript.refresh())
            self.assertEqual(counter.bytes,
                             len(second) + min(len(first), agy_events_module.ANCHOR_BYTES))
            self.assertEqual(transcript._offset, len(first) + len(second))
            counter.bytes = 0
            counter.opens = 0
            self.assertTrue(transcript.refresh())
            self.assertEqual(counter.opens, 0)
            self.assertEqual(counter.bytes, 0)
        self.assertEqual(transcript.tool_text(2, "DONE"), "first body")
        self.assertEqual(transcript.tool_text(3, "DONE"), "second body")

    def test_transcript_incomplete_line_is_parsed_once_completed(self):
        transcript = agy_events_module.Transcript(self.Conversation)
        line = (json.dumps(self.generic(2, "bödy"), ensure_ascii=False) + "\n").encode("utf-8")
        cut = line.index("ö".encode("utf-8")) + 1
        with mock.patch.object(transcript, "_store", wraps=transcript._store) as store:
            self.append(line[:cut])
            self.assertTrue(transcript.refresh())
            self.assertIsNone(transcript.tool_text(2, "DONE"))
            self.assertEqual(transcript._offset, 0)
            self.append(line[cut:-1])
            self.assertTrue(transcript.refresh())
            self.assertIsNone(transcript.tool_text(2, "DONE"))
            self.assertEqual(transcript._offset, 0)
            self.append(b"\n")
            self.assertTrue(transcript.refresh())
            self.assertEqual(transcript.tool_text(2, "DONE"), "bödy")
            self.assertEqual(transcript._offset, len(line))
            self.append(self.line(self.generic(3, "next")))
            self.assertTrue(transcript.refresh())
        self.assertEqual([c.args[0] for c in store.call_args_list], [2, 3])

    def test_transcript_resets_when_file_is_replaced_truncated_or_rewritten(self):
        planner_1 = {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE",
                     "tool_calls": [{"name": "read_file"}]}
        with self.subTest(case="replaced"):
            transcript = agy_events_module.Transcript(self.Conversation)
            path = self.write([planner_1, self.generic(2, "old")])
            self.assertTrue(transcript.refresh())
            old_ino = path.stat().st_ino
            old_size = path.stat().st_size
            rows = [self.generic(2, "new" * 50), self.generic(3, "extra")]
            tmp = path.with_name("replacement.jsonl")
            tmp.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            os.replace(tmp, path)
            self.assertNotEqual(path.stat().st_ino, old_ino)
            self.assertGreater(path.stat().st_size, old_size)
            counter = CountingOpen()
            with mock.patch.object(agy_events_module, "open", counter, create=True):
                self.assertTrue(transcript.refresh())
                self.assertEqual(counter.bytes, path.stat().st_size)
            self.assertEqual(set(transcript._rows), {2, 3})
            self.assertEqual(transcript.tool_text(2, "DONE"), "new" * 50)
            self.assertEqual(transcript._planners, [])
            self.assertIsNone(transcript.planner_for_tool(2, "read_file"))
        with self.subTest(case="truncated"):
            transcript = agy_events_module.Transcript(self.Conversation)
            path = self.write([planner_1, self.generic(2, "old"), self.generic(3, "x")])
            self.assertTrue(transcript.refresh())
            self.write([self.generic(5, "short")])
            self.assertTrue(transcript.refresh())
            self.assertEqual(set(transcript._rows), {5})
            self.assertEqual(transcript._planners, [])
            self.assertEqual(transcript._offset, path.stat().st_size)
        with self.subTest(case="rewritten_in_place_larger"):
            transcript = agy_events_module.Transcript(self.Conversation)
            path = self.write([planner_1, self.generic(2, "partial", "RUNNING")])
            self.assertTrue(transcript.refresh())
            inode = path.stat().st_ino
            size = path.stat().st_size
            self.write([planner_1, self.generic(2, "complete body")])
            self.assertEqual(path.stat().st_ino, inode)
            self.assertGreater(path.stat().st_size, size)
            counter = CountingOpen()
            with mock.patch.object(agy_events_module, "open", counter, create=True):
                self.assertTrue(transcript.refresh())
                # The mismatched anchor is read once, then the whole file again.
                self.assertGreaterEqual(counter.bytes, path.stat().st_size)
            self.assertEqual(transcript.tool_text(2, "DONE"), "complete body")
            self.assertEqual(transcript.planner_for_tool(2, "read_file"), 1)

    def test_transcript_same_size_rewrite_rereads(self):
        transcript = agy_events_module.Transcript(self.Conversation)
        # The trailing row keeps the change outside the anchor window.
        tail = self.generic(3, "z" * 100)
        self.assertGreater(len(self.line(tail)), agy_events_module.ANCHOR_BYTES)
        self.write([self.generic(2, "aaaa"), tail])
        self.assertTrue(transcript.refresh())
        path = self.write([self.generic(2, "bbbb"), tail])
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
        self.assertTrue(transcript.refresh())
        self.assertEqual(transcript.tool_text(2, "DONE"), "bbbb")

    def test_transcript_rewrite_inside_anchor_window_rereads(self):
        transcript = agy_events_module.Transcript(self.Conversation)
        old = self.line(self.generic(2, "aaaa"))
        self.append(old)
        self.assertTrue(transcript.refresh())
        new = self.line(self.generic(2, "bbbb"))
        changed = len(old) - old.index(b"aaaa")
        # The byte just before the old offset still matches; the change does not.
        self.assertEqual(new[-1:], old[-1:])
        self.assertTrue(2 <= changed <= agy_events_module.ANCHOR_BYTES - 1)
        path = self.write([self.generic(2, "bbbb"), self.generic(3, "next")])
        self.assertTrue(path.read_bytes().startswith(new))
        self.assertTrue(transcript.refresh())
        self.assertEqual(transcript.tool_text(2, "DONE"), "bbbb")
        self.assertEqual(transcript.tool_text(3, "DONE"), "next")

    def test_transcript_duplicate_index_updates_planner_lookup(self):
        transcript = agy_events_module.Transcript(self.Conversation)
        planner = {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE",
                   "tool_calls": [{"name": "read_file"}, {"name": "read_file"}]}
        self.append(self.line(planner) + self.line(self.generic(2, "x")))
        self.assertTrue(transcript.refresh())
        self.assertEqual(transcript.planner_for_tool(2, "read_file"), 1)
        self.append(self.line({"step_index": 1, "type": "GENERIC", "status": "DONE",
                               "content": "c"}))
        self.assertTrue(transcript.refresh())
        self.assertIsNone(transcript.planner_for_tool(2, "read_file"))
        self.assertEqual(transcript._planners, [])
        self.append(self.line(planner))
        self.assertTrue(transcript.refresh())
        self.assertEqual(transcript.planner_for_tool(2, "read_file"), 1)
        self.assertEqual(transcript._planners, [1])

    def test_transcript_incremental_skips_bad_lines_like_full_read(self):
        transcript = agy_events_module.Transcript(self.Conversation)
        self.append(b"\xff\xfe\n"
                    + json.dumps(self.generic(2, "crlf")).encode("utf-8") + b"\r\n"
                    + b"[1, 2]\n"
                    + b"\n"
                    + b"{not json\n"
                    + self.line(self.generic(3, "good")))
        self.assertTrue(transcript.refresh())
        self.append(self.line(self.generic(4, "later")))
        self.assertTrue(transcript.refresh())
        self.assertEqual(set(transcript._rows), {2, 3, 4})
        self.assertEqual(transcript.tool_text(2, "DONE"), "crlf")
        fresh = agy_events_module.Transcript(self.Conversation)
        self.assertTrue(fresh.refresh())
        self.assertEqual(fresh._rows, transcript._rows)
        self.assertEqual(fresh._planners, transcript._planners)

    def test_transcript_refresh_cost_is_linear(self):
        transcript = agy_events_module.Transcript(self.Conversation)
        counter = CountingOpen()
        total = 0
        with mock.patch.object(agy_events_module, "open", counter, create=True):
            for index in range(5000):
                if index % 10 == 0:
                    row = {"step_index": index, "type": "PLANNER_RESPONSE", "status": "DONE",
                           "tool_calls": [{"name": "read_file"}]}
                else:
                    row = self.generic(index, "x" * 100)
                data = self.line(row)
                self.append(data)
                total += len(data)
                self.assertTrue(transcript.refresh())
        self.assertEqual(len(transcript._rows), 5000)
        self.assertEqual(transcript._offset, total)
        self.assertEqual(len(transcript._planners), 500)
        self.assertEqual(transcript.planner_for_tool(4991, "read_file"), 4990)
        self.assertGreaterEqual(counter.bytes, total)
        self.assertLessEqual(counter.bytes, 2 * total)


if __name__ == "__main__":
    unittest.main()
