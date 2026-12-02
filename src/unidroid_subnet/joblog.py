# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The full log of one job: what the validator did and what the containers printed.

It is posted to the platform with the result, scored or not, and only platform admins can read it. A miner or
the public sees at most the short ``error`` (see ``errors``). The log may therefore hold more than the error:
container output, stages with timings, versions and pins. It still never carries a token, a signed URL or a host
path: everything goes through ``errors.sanitize_log`` when the text is read.

The text is bounded so a chatty brain cannot flood the platform: each section keeps its head and its tail, and
the whole log stays under ``LOG_LIMIT`` characters (the platform accepts 250 000).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from unidroid_subnet.errors import sanitize_log

LOG_LIMIT = 190_000
SECTION_LIMIT = 60_000
HEAD_SHARE = 0.25  # of a clipped section: the start explains how it began, the end how it ended


def clip(text: str, limit: int) -> str:
    """At most ``limit`` characters: the head and the tail, with a marker for what was cut between them."""
    if len(text) <= limit:
        return text
    head = int(limit * HEAD_SHARE)
    tail = limit - head
    cut = len(text) - head - tail
    return f"{text[:head]}\n[... {cut} characters cut ...]\n{text[-tail:]}"


class _ThreadHandler(logging.Handler):
    """Collects the warnings and errors the job's own thread logs; other threads are not part of a job.

    The narrative (stages, outcome) is written with ``JobLog.note`` so the log is the same whatever level the
    process logs at; only what a deeper module reports as a problem is picked up here.
    """

    def __init__(self, sink: Callable[[str], None]) -> None:
        super().__init__(level=logging.WARNING)
        self.thread = threading.get_ident()
        self.sink = sink
        self.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self.thread:
            return
        try:
            self.sink(self.format(record))
        except Exception:  # a log line must never break the job
            self.handleError(record)


class JobLog:
    def __init__(
        self,
        *,
        secrets: Iterable[str] = (),
        paths: Iterable[str] = (),
        limit: int = LOG_LIMIT,
        clock: Callable[[], float] = time.time,
        echo_to: Callable[[str], None] | None = None,
    ) -> None:
        self._echo_to = echo_to
        self._secrets: set[str] = {s for s in secrets if s}
        self._paths: set[str] = {p for p in paths if p}
        self._limit = limit
        self._clock = clock
        self._start = clock()
        self._parts: list[str] = []

    def add_secrets(self, secrets: Iterable[str]) -> None:
        """Values learned later (the miner's read token arrives with the download grant)."""
        self._secrets.update(s for s in secrets if s)

    def _stamp(self) -> str:
        now = self._clock()
        return f"{datetime.fromtimestamp(now, UTC):%H:%M:%S} +{now - self._start:6.1f}s"

    def note(self, text: str, *, echo: bool = True) -> None:
        """One timestamped line (a stage, a decision). It is also passed, sanitized, to ``echo_to`` so the
        validator's own log shows what the job is doing; ``echo=False`` keeps a line out of it."""
        self._parts.append(f"[{self._stamp()}] {text}")
        if echo and self._echo_to is not None:
            try:
                self._echo_to(sanitize_log(text, secrets=self._secrets, paths=self._paths))
            except Exception:  # a log line must never break the job
                pass

    def section(self, title: str, text: str, *, limit: int = SECTION_LIMIT) -> None:
        """A block of raw output, such as a container's logs. Empty output is still recorded as empty."""
        body = text.strip("\n")
        shown = clip(body, limit) if body else "(no output)"
        self._parts.append(f"[{self._stamp()}] --- {title} ---\n{shown}\n--- end {title} ---")

    @contextmanager
    def capture(self) -> Iterator[JobLog]:
        """Record the warnings and errors this thread logs, as lines, for as long as the block runs."""
        handler = _ThreadHandler(lambda line: self.note(line, echo=False))  # already in the process log
        root = logging.getLogger()
        root.addHandler(handler)
        try:
            yield self
        finally:
            root.removeHandler(handler)

    def text(self) -> str:
        """The whole log, sanitized and bounded. Safe to call more than once."""
        out = sanitize_log("\n".join(self._parts), secrets=self._secrets, paths=self._paths)
        return clip(out, self._limit)
