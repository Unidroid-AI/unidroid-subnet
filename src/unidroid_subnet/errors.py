# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What can happen to a job, and how a reason is made safe to show a miner.

A job ends in one of four ways:

* ``scored``      the evaluation produced a score. Posted.
* ``failed``      the submission is wrong (invalid signature, hash mismatch, ``brain-comm check`` refusal, no
                  socket, no result). Posted with a short reason the miner can act on.
* ``unavailable`` the model could not be downloaded at the pinned commit. Posted.
* deferred        the problem is on this validator or the challenge's platform pins/allowlist (``PinError``,
                  Docker down, disk full, a pinned commit that cannot be fetched). Nothing is posted, so no
                  miner is blamed; the job is tried again later.

``error`` text is stored by the platform and shown to the miner who submitted. It never carries the miner's
read token, a host path, or anything from the private benchmark.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

ERROR_LIMIT = 900  # the platform keeps the first 1000 characters
REDACTED = "[redacted]"

_HF_TOKEN = re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")
# "Authorization: Bearer <token>", "Authorization <token>" and "Bearer <token>": the whole credential goes.
_BEARER = re.compile(r"(?i)\b(?:authorization:?\s+(?:bearer\s+)?|bearer\s+)\S+")
_URL_QUERY = re.compile(r"(https?://[^\s?'\"]+)\?[^\s'\"]+")
# The benchmark download path carries a one-time token: /v1/_envhub/<token>
_ENVHUB_TOKEN = re.compile(r"(/v1/_envhub/)[^\s/?'\"]+")


class JobFailure(Exception):
    """A result to post: the job ended without a score."""

    status = "failed"

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class Failed(JobFailure):
    status = "failed"


class Unavailable(JobFailure):
    status = "unavailable"


class Deferred(Exception):
    """This validator cannot judge the job now. Nothing is posted and the job is retried later."""

    def __init__(self, reason: str, *, retry_after_s: float | None = None):
        super().__init__(reason)
        self.reason = reason
        self.retry_after_s = retry_after_s


class PinError(Deferred):
    """The challenge's pins are missing, malformed, or name a repo/image outside this validator's allowlist.

    Never posted as ``failed`` against the miner: this validator defers the job locally until the challenge pins
    or local validator configuration are updated.
    """

    def __init__(self, reason: str, *, retry_after_s: float | None = 1800):
        super().__init__(reason, retry_after_s=retry_after_s)


class TransientFetch(Deferred):
    """A network error reaching Hugging Face. Repeated often enough, it becomes ``unavailable``."""


def sanitize(text: object, *, secrets: Iterable[str] = (), paths: Iterable[str] = (), limit: int = ERROR_LIMIT) -> str:
    """One line, at most ``limit`` characters, without tokens, signed URLs or the validator's directories."""
    out = str(text)
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        out = out.replace(secret, REDACTED)
    out = _HF_TOKEN.sub(REDACTED, out)
    out = _BEARER.sub(REDACTED, out)
    out = _URL_QUERY.sub(r"\1", out)  # presigned links carry credentials in the query
    out = _ENVHUB_TOKEN.sub(r"\1" + REDACTED, out)
    for path in sorted({p for p in paths if p}, key=len, reverse=True):
        out = out.replace(path, "<work>").replace(path.replace("\\", "/"), "<work>")
    out = " ".join(out.split())
    return out[:limit]


_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def sanitize_log(text: object, *, secrets: Iterable[str] = (), paths: Iterable[str] = ()) -> str:
    """Like ``sanitize`` but keeps the lines: for the full log an admin reads. No cap; the caller bounds it."""
    out = str(text).replace("\r\n", "\n").replace("\r", "\n")
    out = _ANSI.sub("", out)
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        out = out.replace(secret, REDACTED)
    out = _HF_TOKEN.sub(REDACTED, out)
    out = _BEARER.sub(REDACTED, out)
    out = _URL_QUERY.sub(r"\1", out)
    out = _ENVHUB_TOKEN.sub(r"\1" + REDACTED, out)
    for path in sorted({p for p in paths if p}, key=len, reverse=True):
        out = out.replace(path, "<work>").replace(path.replace("\\", "/"), "<work>")
    return _CONTROL.sub("", out)
