"""Antigravity transcript enrichment for `--events` output.

The provider stream is authoritative for event identity, tool lifecycle,
errors, and assistant output. The conversation transcript on disk fills in
the tool output and thinking text the stream omits, within a bounded window.
"""

import bisect
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from _jamsession_events import AttemptEvents

monotonic = time.monotonic
sleep = time.sleep

RETRY_OFFSETS = (0.025, 0.075, 0.150)
RETRY_SECONDS = RETRY_OFFSETS[-1]
ANCHOR_BYTES = 64
TERMINAL_STATES = ("DONE", "ERROR", "FAILED", "CANCELLED", "CANCELED")
_ID_CHARACTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


def safe_conversation_id(value):
    """Only a single, plain path component may be used for a disk lookup."""
    if not isinstance(value, str) or not value:
        return False
    if value in (".", ".."):
        return False
    return set(value) <= _ID_CHARACTERS


def strip_tool_headers(content):
    """Remove leading Created/Completed timestamp pairs, preserving the body."""
    if not isinstance(content, str):
        return content
    while content.startswith("Created At:"):
        _, separator, rest = content.partition("\n")
        if not separator or not rest.startswith("Completed At:"):
            break
        _, separator, body = rest.partition("\n")
        if not separator:
            break
        content = body
    return content


class Transcript:
    """One conversation's parsed `transcript_full.jsonl`, indexed by step."""

    def __init__(self, conversation_id):
        self.conversation_id = conversation_id
        self.path = None
        if safe_conversation_id(conversation_id):
            try:
                home = Path.home()
            except (RuntimeError, OSError):
                home = None
            if home is not None:
                self.path = (home / ".gemini" / "antigravity-cli" / "brain" /
                             conversation_id / ".system_generated" / "logs" /
                             "transcript_full.jsonl")
        self._reset()

    def _reset(self):
        self._signature = None
        self._rows = {}
        self._planners = []
        self._offset = 0
        self._anchor = b""

    def refresh(self):
        if self.path is None:
            return False
        try:
            status = self.path.stat()
        except OSError:
            self._reset()
            return False
        if (status.st_ino, status.st_size, status.st_mtime_ns) == self._signature:
            return True
        try:
            with open(self.path, "rb") as handle:
                status = os.fstat(handle.fileno())
                size = status.st_size
                data = None
                previous = self._signature
                # Only a grown file with the same inode can be an append.
                if previous is not None and status.st_ino == previous[0] and size > previous[1]:
                    start = self._offset - len(self._anchor)
                    handle.seek(start)
                    data = handle.read(size - start)
                    if data.startswith(self._anchor):
                        data = data[len(self._anchor):]
                    else:
                        data = None
                if data is None:
                    self._reset()
                    handle.seek(0)
                    data = handle.read(size)
        except OSError:
            self._reset()
            return False
        self._consume(data)
        self._signature = (status.st_ino, size, status.st_mtime_ns)
        return True

    def _consume(self, data):
        # Anything after the final newline is an incomplete trailing line.
        end = data.rfind(b"\n") + 1
        if not end:
            return
        complete = data[:end]
        for raw in complete.split(b"\n")[:-1]:
            try:
                row = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError, RecursionError):
                continue
            if not isinstance(row, dict):
                continue
            index = row.get("step_index")
            if isinstance(index, int) and not isinstance(index, bool):
                self._store(index, row)
        self._offset += end
        self._anchor = (self._anchor + complete[-ANCHOR_BYTES:])[-ANCHOR_BYTES:]

    def _store(self, index, row):
        self._rows[index] = row
        position = bisect.bisect_left(self._planners, index)
        listed = position < len(self._planners) and self._planners[position] == index
        if row.get("type") == "PLANNER_RESPONSE":
            if not listed:
                self._planners.insert(position, index)
        elif listed:
            del self._planners[position]

    def _completed_generic(self, index, status):
        row = self._rows.get(index)
        if not isinstance(row, dict):
            return None
        if row.get("type") != "GENERIC" or row.get("status") != status:
            return None
        return row

    def tool_text(self, index, state):
        row = self._completed_generic(index, "DONE" if state == "DONE" else "ERROR")
        if row is None:
            return None
        content = row.get("content")
        if not isinstance(content, str):
            return None
        text = strip_tool_headers(content)
        return text or None

    def tool_error_message(self, index):
        row = self._completed_generic(index, "ERROR")
        if row is None:
            return None
        error = row.get("error")
        if isinstance(error, str) and error:
            return error
        return None

    def tool_error_content(self, index):
        row = self._completed_generic(index, "ERROR")
        if row is None:
            return None
        content = row.get("content")
        if not isinstance(content, str):
            return None
        text = strip_tool_headers(content)
        return text or None

    def planner_for_tool(self, index, name):
        position = bisect.bisect_left(self._planners, index)
        if position == 0:
            return None
        planner_index = self._planners[position - 1]
        row = self._rows[planner_index]
        # Only the nearest preceding planner can own this tool step.
        if row.get("status") != "DONE":
            return None
        calls = row.get("tool_calls")
        if not isinstance(calls, list):
            return None
        offset = index - planner_index
        if 1 <= offset <= len(calls):
            call = calls[offset - 1]
            if isinstance(call, dict) and call.get("name") == name:
                return planner_index
        return None

    def planner_thinking(self, index):
        """Thinking text of a completed planner, "" when it has none, None if absent."""
        row = self._rows.get(index)
        if not isinstance(row, dict):
            return None
        if row.get("type") != "PLANNER_RESPONSE" or row.get("status") != "DONE":
            return None
        text = row.get("thinking")
        return text if isinstance(text, str) else ""

    def planner_tool_indexes(self, index):
        row = self._rows.get(index)
        if not isinstance(row, dict) or row.get("type") != "PLANNER_RESPONSE":
            return ()
        calls = row.get("tool_calls")
        if not isinstance(calls, list):
            return ()
        return tuple(index + offset for offset in range(1, len(calls) + 1))


class AntigravityEvents:
    """Ordered, event-only processing of provider updates."""

    def __init__(self, path, session_id=None, model=None, executor=None):
        self._writer = AttemptEvents(path, session_id, model)
        self._pool = executor or ThreadPoolExecutor(max_workers=1)
        self._transcripts = {}
        self._emitted = set()
        self._suppressed = set()
        self._calls = set()
        self._results = set()
        self._thoughts = {}
        self._closed = False

    def session(self, session_id=None, model=None):
        self._submit(lambda start: self._writer.session(session_id, model))

    def raw(self, line, parent_id=None):
        self._submit(lambda start: self._writer.raw("stdout", line, parent_id))

    def result(self, record):
        self._submit(lambda start: self._result(start, record))

    def handle(self, update, line, session_id="", parent_id=None, message_text=None):
        self._submit(lambda start: self._step(start, update, line, session_id,
                                              parent_id, message_text))

    def finish(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._pool.shutdown(wait=True)
        except Exception:
            pass

    def _submit(self, function):
        if self._closed:
            return
        start = monotonic()
        try:
            self._pool.submit(self._run, function, start)
        except Exception:
            pass

    @staticmethod
    def _run(function, start):
        try:
            function(start)
        except Exception:
            pass

    @staticmethod
    def _wait(start, probe):
        """Probe until the update's deadline. A failing lookup is a miss."""
        try:
            result = probe()
            if result is not None:
                return result
            if monotonic() >= start + RETRY_SECONDS:
                return None
            for offset in RETRY_OFFSETS:
                target = start + offset
                now = monotonic()
                if now < target:
                    sleep(target - now)
                result = probe()
                if result is not None:
                    return result
        except Exception:
            return None
        return None

    def _transcript(self, conversation_id):
        if not safe_conversation_id(conversation_id):
            return None
        transcript = self._transcripts.get(conversation_id)
        if transcript is None:
            transcript = Transcript(conversation_id)
            self._transcripts[conversation_id] = transcript
        return transcript if transcript.path is not None else None

    def _probe_call_thinking(self, conversation_id, index, name):
        transcript = self._transcript(conversation_id)
        if transcript is None or not transcript.refresh():
            return None
        planner_index = transcript.planner_for_tool(index, name)
        if planner_index is None:
            return None
        identity = (conversation_id, planner_index)
        if identity in self._emitted:
            return planner_index, None
        if any((conversation_id, tool_index) in self._suppressed
               for tool_index in transcript.planner_tool_indexes(planner_index)):
            self._emitted.add(identity)
            return planner_index, None
        return planner_index, transcript.planner_thinking(planner_index)

    def _emit_call(self, start, call_id, name, tool_input, parent_id,
                   conversation_id, index, line):
        if call_id in self._calls:
            return
        if (isinstance(index, int) and not isinstance(index, bool)
                and (conversation_id, index) not in self._suppressed):
            found = self._wait(start, lambda: self._probe_call_thinking(
                conversation_id, index, name))
            if found is None:
                self._suppressed.add((conversation_id, index))
            else:
                planner_index, text = found
                identity = (conversation_id, planner_index)
                if text and identity not in self._emitted:
                    self._writer.thinking(text, parent_id)
                self._emitted.add(identity)
        if self._writer.tool_call(call_id, name, tool_input, parent_id):
            self._calls.add(call_id)
        else:
            self._writer.raw("stdout", line, parent_id)

    def _probe_planner_thinking(self, conversation_id, index):
        transcript = self._transcript(conversation_id)
        if transcript is None or not transcript.refresh():
            return None
        if (conversation_id, index) in self._emitted:
            return ("handled", None)
        if any((conversation_id, tool_index) in self._suppressed
               for tool_index in transcript.planner_tool_indexes(index)):
            self._emitted.add((conversation_id, index))
            return ("handled", None)
        text = transcript.planner_thinking(index)
        if text is None:
            return None
        return ("thinking", text)

    def _response(self, start, conversation_id, index, message_text, parent_id, done):
        # The planner row is written when the step completes, so streamed
        # deltas must not consume the lookup or suppress its thinking.
        if done and isinstance(index, int) and not isinstance(index, bool):
            found = self._wait(start, lambda: self._probe_planner_thinking(
                conversation_id, index))
            if found is not None and found[0] == "thinking" and found[1]:
                self._writer.thinking(found[1], parent_id)
            self._emitted.add((conversation_id, index))
        if message_text:
            self._writer.message(message_text, parent_id)

    def _done_text(self, start, conversation_id, index, tool_info):
        text = None
        transcript = self._transcript(conversation_id)
        if transcript is not None and isinstance(index, int) and not isinstance(index, bool):
            def probe():
                if not transcript.refresh():
                    return None
                return transcript.tool_text(index, "DONE")
            text = self._wait(start, probe)
        if text is None:
            text = tool_info.get("output", "")
            if text is None:
                text = ""
            elif not isinstance(text, str):
                text = json.dumps(text)
        return text

    def _stream_error(self, update, tool_info):
        error = tool_info.get("error") or update.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            detail = error.get("error")
            if isinstance(message, str) and message:
                return message
            if isinstance(detail, str) and detail:
                return detail
            return json.dumps(error)
        if isinstance(error, str) and error:
            return error
        if error is not None:
            return json.dumps(error)
        return None

    def _error_text(self, start, update, tool_info, state, conversation_id, index):
        found = None
        transcript = self._transcript(conversation_id)
        if transcript is not None and isinstance(index, int) and not isinstance(index, bool):
            def probe():
                if not transcript.refresh():
                    return None
                message = transcript.tool_error_message(index)
                if message:
                    return ("error", message)
                content = transcript.tool_error_content(index)
                if content:
                    return ("content", content)
                return None
            found = self._wait(start, probe)
        if found is not None and found[0] == "error":
            return found[1]
        stream_error = self._stream_error(update, tool_info)
        if stream_error is not None:
            return stream_error
        if found is not None and found[0] == "content":
            return found[1]
        if isinstance(tool_info.get("output"), str) and tool_info.get("output"):
            return tool_info["output"]
        return str(state)

    def _native_tool(self, start, update, line, session_id, parent_id):
        conversation_id = update.get("conversation_id") or session_id
        index = update.get("step_index")
        if (isinstance(conversation_id, str) and conversation_id
                and isinstance(index, int) and not isinstance(index, bool)):
            call_id = f"{conversation_id}:{index}"
        else:
            call_id = None
        tool_info = update.get("tool_info") if isinstance(update.get("tool_info"), dict) else {}
        raw_name = update.get("tool_name")
        if not (isinstance(raw_name, str) and raw_name):
            raw_name = tool_info.get("name")
        tool_name = raw_name if isinstance(raw_name, str) and raw_name else None
        if "parameters" in tool_info:
            tool_input = tool_info.get("parameters")
        else:
            tool_input = tool_info.get("input", tool_info.get("arguments"))
        state = update.get("state")
        if not isinstance(conversation_id, str):
            conversation_id = None
        if state == "ACTIVE":
            self._emit_call(start, call_id, tool_name, tool_input, parent_id,
                            conversation_id, index, line)
        elif state in TERMINAL_STATES:
            if call_id is None:
                self._writer.raw("stdout", line, parent_id)
            elif call_id in self._results:
                return
            else:
                # A terminal step without its ACTIVE line still needs a call.
                if call_id not in self._calls:
                    self._emit_call(start, call_id, tool_name, tool_input, parent_id,
                                    conversation_id, index, line)
                if call_id in self._calls:
                    if state == "DONE":
                        text = self._done_text(start, conversation_id, index, tool_info)
                        self._writer.tool_result(call_id, False, text, parent_id)
                    else:
                        text = self._error_text(start, update, tool_info, state,
                                                conversation_id, index)
                        self._writer.tool_result(call_id, True, text, parent_id)
                    self._results.add(call_id)
        else:
            self._writer.raw("stdout", line, parent_id)

    def _step(self, start, update, line, session_id, parent_id, message_text):
        if not isinstance(update, dict):
            self._writer.raw("stdout", line, parent_id)
            return
        step_type = update.get("step_type")
        conversation_id = update.get("conversation_id") or session_id
        if not isinstance(conversation_id, str):
            conversation_id = None
        index = update.get("step_index")
        if step_type == "agent_response":
            self._response(start, conversation_id, index, message_text, parent_id,
                           update.get("state") == "DONE")
        elif step_type in ("thought", "thinking", "reasoning"):
            delta = update.get("thinking_delta")
            if isinstance(delta, str):
                self._thoughts[index] = self._thoughts.get(index, "") + delta
            if update.get("state") == "DONE":
                accumulated = self._thoughts.pop(index, "")
                text = update.get("thinking") or update.get("text") or accumulated
                if isinstance(text, str) and text:
                    self._writer.thinking(text, parent_id)
                    if isinstance(index, int) and not isinstance(index, bool):
                        self._emitted.add((conversation_id, index))
        elif step_type in ("tool_call", "tool_use", "function_call"):
            call = update.get("tool_call") if isinstance(update.get("tool_call"), dict) else update
            call_id = call.get("tool_call_id") or call.get("id")
            if call_id not in self._calls:
                if self._writer.tool_call(call_id, call.get("tool_name") or call.get("name"),
                                          call.get("input", call.get("arguments")), parent_id):
                    self._calls.add(call_id)
                else:
                    self._writer.raw("stdout", line, parent_id)
        elif step_type in ("tool_result", "tool_output"):
            result = update.get("tool_result") if isinstance(update.get("tool_result"), dict) else update
            text = result.get("text", result.get("output", ""))
            if not isinstance(text, str):
                text = json.dumps(text)
            if not self._writer.tool_result(result.get("tool_call_id") or result.get("call_id"),
                                            result.get("is_error"), text, parent_id):
                self._writer.raw("stdout", line, parent_id)
        elif step_type == "tool":
            self._native_tool(start, update, line, session_id, parent_id)
        elif step_type == "system_message" or step_type == "user_input":
            pass
        elif step_type:
            self._writer.raw("stdout", line, parent_id)
        else:
            self._writer.raw("stdout", line, parent_id)

    def _result(self, start, record):
        if not isinstance(record, dict):
            return
        usage = record.get("usage") if isinstance(record.get("usage"), dict) else {}
        if usage:
            self._writer.usage(input_tokens=usage.get("input_tokens"),
                               output_tokens=usage.get("output_tokens"),
                               cache_read_tokens=usage.get("cache_read_tokens",
                                                           usage.get("cached_tokens")),
                               cache_write_tokens=usage.get("cache_write_tokens"),
                               cost_usd=usage.get("cost_usd"))
        if record.get("status") == "SUCCESS":
            reply = record.get("response")
            if not self._writer.messages and isinstance(reply, str) and reply:
                self._writer.message(reply)
        else:
            error = record.get("error")
            if isinstance(error, dict):
                error = json.dumps(error)
            if isinstance(error, str) and error:
                self._writer.error(error)
