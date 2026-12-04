# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The files a sandbox leaves in its output directory, gathered to post to the platform.

Every evaluation (scored, failed or unavailable) posts these next to its result. The platform shows ``summary.txt``
to everyone and every other file to admins only. The sandbox is untrusted, so only plain files directly in ``out/`` or
``out/eval/`` are read, never a link, and every text goes through ``sanitize_log`` first.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable, Iterable
from pathlib import Path

from unidroid_subnet.errors import sanitize_log

SUMMARY_NAME = "summary.txt"
SUBDIRS = ("", "eval")  # `out/` first: its file wins over a file of the same name in `out/eval/`
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")  # the platform accepts exactly this
MAX_SUMMARY_BYTES = 64 * 1024
MAX_FILE_BYTES = 8 * 1024 * 1024  # as large as an evaluation_result.json may be
MAX_TOTAL_BYTES = 16 * 1024 * 1024
MAX_FILES = 32
_TRUNCATED = "\n[truncated]\n"


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def _clip(text: str, limit: int) -> str:
    """At most ``limit`` UTF-8 bytes, cut on a character boundary."""
    data = text.encode("utf-8")
    if len(data) <= limit:
        return text
    marker = _TRUNCATED.encode("utf-8")
    return data[: limit - len(marker)].decode("utf-8", errors="ignore") + _TRUNCATED


def _plain_files(out_dir: Path) -> Iterable[tuple[str, Path]]:
    """``(name, path)`` of each regular file in ``out_dir`` and ``out_dir/eval``, never through a symlink."""
    try:
        root = out_dir.resolve(strict=True)
    except OSError:
        return
    seen: set[str] = set()
    for sub in SUBDIRS:
        directory = out_dir / sub if sub else out_dir
        try:
            if sub and (directory.is_symlink() or not directory.is_dir()):
                continue
            if not directory.resolve(strict=True).is_relative_to(root):
                continue
            entries = sorted(directory.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for path in entries:
            if path.name in seen or not NAME.match(path.name):
                continue
            try:
                mode = os.lstat(path).st_mode
            except OSError:
                continue
            if stat.S_ISREG(mode):  # not a link, a socket, a pipe or a directory
                seen.add(path.name)
                yield path.name, path


def collect(
    out_dir: Path,
    *,
    secrets: Iterable[str] = (),
    paths: Iterable[str] = (),
    note: Callable[[str], None] | None = None,
) -> dict[str, str] | None:
    """The sanitized text of each plain file the sandbox left, by name, or None when there is none.

    Never raises: collecting must not change how the job ends. A file that is not UTF-8 or larger than
    ``MAX_FILE_BYTES`` is skipped. ``summary.txt`` is cut at ``MAX_SUMMARY_BYTES``. Past ``MAX_FILES`` files or
    ``MAX_TOTAL_BYTES`` in all, the largest files other than the summary are dropped first. What is skipped or
    dropped is named through ``note`` (the job log).
    """
    say = note or (lambda _text: None)
    try:
        secrets, paths = list(secrets), list(paths)
        files: dict[str, str] = {}
        for name, path in _plain_files(out_dir):
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    say(f"artifact {name} skipped: larger than {MAX_FILE_BYTES} bytes")
                    continue
                raw = path.read_bytes()
                if len(raw) > MAX_FILE_BYTES:
                    say(f"artifact {name} skipped: larger than {MAX_FILE_BYTES} bytes")
                    continue
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                say(f"artifact {name} skipped: not UTF-8 text")
                continue
            except OSError as exc:
                say(f"artifact {name} skipped: unreadable ({type(exc).__name__})")
                continue
            text = sanitize_log(text, secrets=secrets, paths=paths)
            if name == SUMMARY_NAME:
                text = _clip(text, MAX_SUMMARY_BYTES)
            files[name] = text
        sizes = {name: _size(text) for name, text in files.items()}
        for name in sorted(files, key=lambda n: (-sizes[n], n)):  # largest first
            if name == SUMMARY_NAME:
                continue
            if len(files) <= MAX_FILES and sum(sizes.values()) <= MAX_TOTAL_BYTES:
                break
            say(f"artifact {name} dropped: the output files together are too large to send")
            del files[name]
            del sizes[name]
        if not files:
            return None
        say("artifacts: " + ", ".join(f"{n} ({sizes[n]} bytes)" for n in sorted(files)))
        return dict(sorted(files.items()))
    except Exception as exc:  # never hide how the job really ended
        say(f"could not collect the output files: {type(exc).__name__}")
        return None
