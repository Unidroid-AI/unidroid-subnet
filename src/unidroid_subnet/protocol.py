# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validator side of the Unidroid wire protocol (unidroid-backend/PROTOCOL.md).

Implemented independently of the backend and CLI. ``tests/protocol_vectors.json`` is the shared reference:
every function here must reproduce it byte for byte.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Iterable, Mapping
from typing import Any

SUBMISSION_TYPE = "unidroid.submission"
BUNDLE_SUBMISSION_TYPE = "unidroid.submission"
RESULT_TYPE = "unidroid.result"
PUBLICATION_TERMS = "unidroid.publish-winners"

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_SS58_PREFIX = b"SS58PRE"
BUNDLE_DATE_TIME = (1980, 1, 1, 0, 0, 0)
BUNDLE_FILE_MODE = 0o100644


def canonical_json(obj: Any) -> bytes:
    """Sorted keys, no whitespace, UTF-8 without ASCII escaping (PROTOCOL.md section 1)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _b58encode(data: bytes) -> str:
    n = int.from_bytes(data, "big")
    out = ""
    while n:
        n, r = divmod(n, 58)
        out = _B58[r] + out
    pad = len(data) - len(data.lstrip(b"\0"))
    return "1" * pad + out


def _b58decode(text: str) -> bytes:
    n = 0
    for ch in text:
        n = n * 58 + _B58.index(ch)
    body = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    pad = len(text) - len(text.lstrip("1"))
    return b"\0" * pad + body


def ss58_encode(public_key: bytes, ss58_format: int = 42) -> str:
    if len(public_key) != 32 or not 0 <= ss58_format < 64:
        raise ValueError("expected a 32-byte public key and a simple ss58 format")
    data = bytes([ss58_format]) + public_key
    checksum = hashlib.blake2b(_SS58_PREFIX + data, digest_size=64).digest()[:2]
    return _b58encode(data + checksum)


def ss58_decode(address: str) -> bytes:
    raw = _b58decode(address)
    if len(raw) != 35 or raw[0] >= 64:
        raise ValueError("unsupported ss58 address")
    data, checksum = raw[:33], raw[33:]
    if hashlib.blake2b(_SS58_PREFIX + data, digest_size=64).digest()[:2] != checksum:
        raise ValueError("bad ss58 checksum")
    return data[1:]


def is_ss58(address: str) -> bool:
    if not isinstance(address, str):
        return False
    try:
        ss58_decode(address)
        return True
    except ValueError:
        return False


def verify_signature(ss58_address: str, message: bytes, signature_hex: str) -> bool:
    """sr25519 verification; accepts raw and ``<Bytes>``-wrapped messages (PROTOCOL.md section 2)."""
    import sr25519

    if not isinstance(ss58_address, str) or not isinstance(signature_hex, str):
        return False
    try:
        public_key = ss58_decode(ss58_address)
        signature = bytes.fromhex(signature_hex.removeprefix("0x"))
    except ValueError:
        return False
    if len(signature) != 64:
        return False
    for candidate in (message, b"<Bytes>" + message + b"</Bytes>"):
        try:
            if sr25519.verify(signature, candidate, public_key):
                return True
        except Exception:
            continue
    return False


def manifest_hash(entries: Iterable[tuple[str, str]]) -> str:
    """sha256 over ``path:digest\\n`` lines sorted by path (PROTOCOL.md section 3)."""
    lines = "".join(f"{path}:{digest}\n" for path, digest in sorted(entries))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def weights_digest(weights: Mapping[str, str]) -> str:
    """``manifest_hash`` over agent.yaml's ``weights`` map (path under weights/ to sha256)."""
    return manifest_hash((path, str(digest).lower()) for path, digest in weights.items())


def bundle_zip(files: Mapping[str, bytes]) -> bytes:
    """Deterministic stored ZIP sorted by path, fixed 1980-01-01 timestamp and 0o100644 mode."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for path in sorted(files):
            info = zipfile.ZipInfo(path, date_time=BUNDLE_DATE_TIME)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = BUNDLE_FILE_MODE << 16
            zf.writestr(info, files[path])
    return buf.getvalue()


def request_message(method: str, path_with_query: str, timestamp: int, nonce: str, body: bytes) -> bytes:
    """The bytes a validator hotkey signs for one request (PROTOCOL.md section 5)."""
    return f"{method.upper()}\n{path_with_query}\n{timestamp}\n{nonce}\n{sha256_hex(body)}".encode()


def submission_payload(
    *,
    challenge_id: str,
    hotkey: str,
    hf_repo: str,
    commit_sha: str,
    manifest_hash: str,
    nonce: str,
    timestamp: int,
) -> dict[str, Any]:
    return {
        "type": SUBMISSION_TYPE,
        "challenge_id": challenge_id,
        "hotkey": hotkey,
        "hf_repo": hf_repo,
        "commit_sha": commit_sha,
        "manifest_hash": manifest_hash,
        "terms": PUBLICATION_TERMS,
        "nonce": nonce,
        "timestamp": timestamp,
    }


def bundle_submission_payload(
    *,
    challenge_id: str,
    hotkey: str,
    hf_repo: str,
    commit_sha: str,
    manifest_hash: str,
    bundle_sha256: str,
    bundle_size: int,
    agent_yaml_sha256: str,
    weights_digest: str,
    nonce: str,
    timestamp: int,
) -> dict[str, Any]:
    return {
        "type": BUNDLE_SUBMISSION_TYPE,
        "challenge_id": challenge_id,
        "hotkey": hotkey,
        "hf_repo": hf_repo,
        "commit_sha": commit_sha,
        "manifest_hash": manifest_hash,
        "bundle_sha256": bundle_sha256,
        "bundle_size": bundle_size,
        "agent_yaml_sha256": agent_yaml_sha256,
        "weights_digest": weights_digest,
        "terms": PUBLICATION_TERMS,
        "nonce": nonce,
        "timestamp": timestamp,
    }


def results_sha256(results: Mapping[str, Any]) -> str:
    """The digest ``payload.results_sha256`` must hold: sha256 of the canonical JSON of ``results``."""
    return sha256_hex(canonical_json(results))


def artifacts_sha256(artifacts: Mapping[str, str]) -> str:
    """The digest ``payload.artifacts_sha256`` must hold: sha256 of the canonical JSON of ``artifacts``."""
    return sha256_hex(canonical_json(artifacts))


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
    artifacts_sha256: str | None = None,
) -> dict[str, Any]:
    """The signed part of ``POST /v1/validator/results`` (PROTOCOL.md section 6).

    ``artifacts_sha256`` (the digest of the posted ``artifacts``) is part of the payload only when files are posted.
    """
    payload: dict[str, Any] = {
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
    if artifacts_sha256 is not None:
        payload["artifacts_sha256"] = artifacts_sha256
    return payload
