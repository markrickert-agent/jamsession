"""Plain-text output shared by structured provider streams."""

import sys


class StreamEmitter:
    def __init__(self, mirror=None, events=None, visible=True):
        self._mirror = mirror
        self._events = events
        self._visible = visible
        self.emitted = False
        self._boundary = False
        self._trailing_newlines = 0

    def emit(self, text):
        if not text:
            return
        if self._boundary:
            leading = len(text) - len(text.lstrip("\n"))
            text = "\n" * max(0, 2 - self._trailing_newlines - leading) + text
            self._boundary = False
        if self._visible:
            sys.stdout.write(text)
            sys.stdout.flush()
        if self._mirror is not None:
            self._mirror.write(text)
            self._mirror.flush()
        trailing = len(text) - len(text.rstrip("\n"))
        if trailing == len(text):
            trailing += self._trailing_newlines
        self._trailing_newlines = min(2, trailing)
        self.emitted = True

    def message(self, text, parent_id=None):
        """A complete assistant text block; stdout keeps its own layout."""
        if not text:
            return
        if self._events is not None:
            self._events.message(text, parent_id=parent_id)

    def thinking(self, text, parent_id=None):
        if not text:
            return
        if self._events is not None:
            self._events.thinking(text, parent_id=parent_id)

    def boundary(self):
        self._boundary = self.emitted

    def finish(self):
        self._boundary = False
        if self.emitted and not self._trailing_newlines:
            self.emit("\n")


def open_events(path, session_id=None, model=None):
    if not path:
        return None
    from _jamsession_events import AttemptEvents

    return AttemptEvents(path, session_id, model)
