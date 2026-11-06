# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validator side of the Unidroid wire protocol (unidroid-backend/PROTOCOL.md).

Implemented independently of the backend. ``tests/protocol_vectors.json`` is the shared reference: every
function here must reproduce it byte for byte.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any

RESULT_TYPE = "unidroid.result"


def canonical_json(obj: Any) -> bytes:
    """Sorted keys, no whitespace, UTF-8 without ASCII escaping (PROTOCOL.md section 1)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_hash(entries: Iterable[tuple[str, str]]) -> str:
    """sha256 over ``path:digest\\n`` lines sorted by path (PROTOCOL.md section 3)."""
    lines = "".join(f"{path}:{digest}\n" for path, digest in sorted(entries))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def weights_digest(weights: Mapping[str, str]) -> str:
    """``manifest_hash`` over agent.yaml's ``weights`` map (path under weights/ to sha256)."""
    return manifest_hash((path, str(digest).lower()) for path, digest in weights.items())


def request_message(method: str, path_with_query: str, timestamp: int, nonce: str, body: bytes) -> bytes:
    """The bytes a validator hotkey signs for one request (PROTOCOL.md section 5).

    ``path_with_query`` is the path plus ``?`` and the query string exactly as sent, when there is one.
    """
    return f"{method.upper()}\n{path_with_query}\n{timestamp}\n{nonce}\n{sha256_hex(body)}".encode()


def results_sha256(results: Mapping[str, Any]) -> str:
    """The digest ``payload.results_sha256`` must hold: sha256 of the canonical JSON of ``results``."""
    return sha256_hex(canonical_json(results))


def result_payload(
    *,
    submission_id: int,
    challenge_id: str,
    phase: str,
    validator_hotkey: str,
    status: str,
    score: float | None,
    results_sha256: str | None,
    timestamp: int,
) -> dict[str, Any]:
    """The signed part of ``POST /v1/validator/results`` (PROTOCOL.md section 6)."""
    return {
        "type": RESULT_TYPE,
        "submission_id": submission_id,
        "challenge_id": challenge_id,
        "phase": phase,
        "validator_hotkey": validator_hotkey,
        "status": status,
        "score": score,
        "results_sha256": results_sha256,
        "timestamp": timestamp,
    }
