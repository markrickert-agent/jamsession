"""Write complete, append-only JSON Lines records for a run transcript."""

import fcntl
import json
import os
import selectors
import stat
import subprocess
import sys
from datetime import datetime, timezone


class EventWriter:
    def __init__(self, path, stream=None, session_marker=None):
        self.path = path
        self.stream = stream or sys.stderr
        self.fd = None
        self.failed = not path
        self.session_marker = session_marker or os.environ.get("JAMSESSION_EVENT_SESSION_MARKER")

    def open(self, truncate=False):
        if self.failed or self.fd is not None:
            return self.fd is not None
        try:
            self.fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NONBLOCK, 0o666)
            if not stat.S_ISREG(os.fstat(self.fd).st_mode):
                raise OSError("destination is not a regular file")
            if truncate:
                fcntl.flock(self.fd, fcntl.LOCK_EX)
                os.ftruncate(self.fd, 0)
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            return True
        except (OSError, ValueError) as error:
            self._fail(error)
            return False

    def _fail(self, error):
        self.failed = True
        try:
            self.stream.write(f"warning: cannot write events to {self.path}: {error}\n")
            self.stream.flush()
        except (OSError, ValueError):
            pass
        self.close()

    def close(self):
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None

    def emit(self, event_type, **fields):
        if not self.open():
            return False
        try:
            ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            record = {"type": event_type, "ts": ts, **fields}
            line = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            encoded = line.encode("utf-8", errors="backslashreplace")
            fcntl.flock(self.fd, fcntl.LOCK_EX)
            try:
                start = os.fstat(self.fd).st_size
                if os.write(self.fd, encoded) != len(encoded):
                    os.ftruncate(self.fd, start)
                    raise OSError("incomplete write")
            finally:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            return True
        except (OSError, ValueError, TypeError, RecursionError) as error:
            self._fail(error)
            return False

    def session(self, session_id=None, model=None):
        fields = {}
        if session_id and session_id != "new":
            fields["sessionId"] = session_id
        if model and model != "default":
            fields["model"] = model
        if not self.session_marker:
            return self.emit("session", **fields)
        # Stdout and stderr can both reach the first record. Publish the
        # session under the lock before either reader writes provider output.
        try:
            with open(self.session_marker, "a+b") as marker:
                fcntl.flock(marker, fcntl.LOCK_EX)
                if marker.seek(0, os.SEEK_END):
                    return True
                written = self.emit("session", **fields)
                marker.write(b"1")
                return written
        except OSError as error:
            self._fail(error)
            return False

    def message(self, text, parent_id=None):
        return self._with_parent("message", parent_id, text=text)

    def thinking(self, text, parent_id=None):
        return self._with_parent("thinking", parent_id, text=text)

    def tool_call(self, call_id, name, tool_input=None, parent_id=None):
        if not call_id or not name:
            return False
        return self._with_parent("tool_call", parent_id, callId=call_id, name=name, input=tool_input)

    def tool_result(self, call_id, is_error=False, text="", parent_id=None):
        if not call_id:
            return False
        return self._with_parent("tool_result", parent_id, callId=call_id, isError=bool(is_error), text=text)

    def usage(self, input_tokens=None, output_tokens=None, cache_read_tokens=None,
              cache_write_tokens=None, cost_usd=None, parent_id=None):
        fields = {"inputTokens": input_tokens, "outputTokens": output_tokens,
                  "cacheReadTokens": cache_read_tokens, "cacheWriteTokens": cache_write_tokens,
                  "costUSD": cost_usd}
        return self._with_parent("usage", parent_id, **{key: value for key, value in fields.items() if value is not None})

    def status(self, text):
        return self.emit("status", text=text)

    def error(self, text, parent_id=None):
        return self._with_parent("error", parent_id, text=text)

    def raw(self, stream, line, parent_id=None):
        return self._with_parent("raw", parent_id, stream=stream, line=line)

    def _with_parent(self, event_type, parent_id, **fields):
        if isinstance(parent_id, str) and parent_id:
            fields["parentId"] = parent_id
        return self.emit(event_type, **fields)


class AttemptEvents(EventWriter):
    """Write the session first, even if the provider sends diagnostics before init."""

    def __init__(self, path, session_id=None, model=None):
        super().__init__(path)
        self._session_id = session_id
        self._model = model
        self._started = False
        self.messages = 0

    def session(self, session_id=None, model=None):
        if self._started:
            return
        self._started = True
        super().session(session_id or self._session_id, model or self._model)

    def emit(self, event_type, **fields):
        self.session()
        return super().emit(event_type, **fields)

    def message(self, text, parent_id=None):
        self.messages += 1
        return super().message(text, parent_id)


def emit(path, event_type, text, *args):
    writer = EventWriter(path)
    if event_type == "raw":
        writer.raw(text, args[0])
    elif event_type == "session":
        fields = dict(pair.split("=", 1) for pair in args)
        writer.session(fields.get("sessionId"), fields.get("model"))
    else:
        fields = dict(pair.split("=", 1) for pair in args)
        writer._with_parent(event_type, fields.get("parentId"), text=text)


def capture(path, stderr_path, marker, stdout_mode, session_id, model, *command):
    """Copy provider bytes as usual and send raw lines to the event writer."""
    writer = EventWriter(path, session_marker=marker)
    started = False
    raw_stdout = stdout_mode == "raw"
    with open(stderr_path, "wb") as stderr, selectors.DefaultSelector() as selector:
        try:
            provider = subprocess.Popen(command, stdout=subprocess.PIPE if raw_stdout else None,
                                        stderr=subprocess.PIPE)
        except OSError as error:
            stderr.write((str(error) + "\n").encode())
            return 127 if isinstance(error, FileNotFoundError) else 126
        buffers = {"stdout": b"", "stderr": b""}
        selector.register(provider.stderr, selectors.EVENT_READ, ("stderr", stderr))
        if raw_stdout:
            selector.register(provider.stdout, selectors.EVENT_READ, ("stdout", sys.stdout.buffer))
        while selector.get_map():
            for key, _ in selector.select():
                stream, mirror = key.data
                chunk = os.read(key.fd, 65536)
                if chunk:
                    mirror.write(chunk)
                    mirror.flush()
                    *lines, buffers[stream] = (buffers[stream] + chunk).split(b"\n")
                else:
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
                    lines = [buffers[stream]] if buffers[stream] else []
                if lines and not started:
                    writer.session(session_id, model)
                    started = True
                for line in lines:
                    writer.raw(stream, line.decode("utf-8", errors="replace").removesuffix("\r"))
        status = provider.wait()
    return status if status >= 0 else 128 - status


def emit_reply(path):
    writer = EventWriter(path)
    writer.message(sys.stdin.buffer.read().decode("utf-8", errors="replace"))


def initialize(path):
    writer = EventWriter(path)
    ok = writer.open(truncate=True)
    writer.close()
    return 0 if ok else 1


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    sys.exit({"emit": emit, "capture": capture, "reply": emit_reply,
              "initialize": initialize}[action](*args))
