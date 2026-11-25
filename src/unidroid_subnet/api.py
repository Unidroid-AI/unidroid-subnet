# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The platform and the job it hands out (PROTOCOL.md sections 4, 5 and 7).

How each request is authenticated:

* ``queue``: the Unidroid API key plus the validator hotkey's address. It lists what to evaluate and carries no secret.
* ``fetch`` and ``benchmark_download``: signed with the validator hotkey. They release a miner's token and
  bundle link, and a benchmark link.
* ``post_result``: not signed as a request. The result's own payload is signed (``sign_result``).
* ``platform`` and ``weight_targets``: public.

Downloads from presigned links go through ``download_to`` on a client that sends none of the validator's
headers.

A queue entry becomes a ``Job``; ``fetch`` then adds the miner's Hugging Face read token and a short-lived
bundle link. Both are secrets: they have ``repr=False`` so a log line or a traceback cannot print them, and
they live in memory only.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, unquote, urlencode

import httpx

from . import __version__, protocol
from .errors import Deferred


class Signer(Protocol):
    ss58: str

    def sign(self, message: bytes) -> str:
        """Hex signature (sr25519) over ``message``."""


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


def _detail(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return (resp.text or resp.reason_phrase or "")[:500]
    detail = body.get("detail", body) if isinstance(body, dict) else body
    if isinstance(detail, list):  # pydantic validation errors
        return "; ".join(f"{'.'.join(str(x) for x in d.get('loc', []))}: {d.get('msg')}" for d in detail)[:500]
    return str(detail)[:500]


class Api:
    def __init__(self, base_url: str, signer: Signer, *, timeout: float = 60.0,
                 transport: httpx.BaseTransport | None = None, api_key: str | None = None):
        self.base = base_url.rstrip("/")
        self.signer = signer
        self._api_key = api_key
        self._sign_lock = threading.Lock()
        # The API key is sent only where it is used (the queue), never as a default header.
        self.client = httpx.Client(base_url=self.base, timeout=timeout, transport=transport,
                                   headers={"User-Agent": f"unidroid-subnet/{__version__}"})
        # Presigned links are credentials of their own: no Unidroid headers, redirects allowed.
        self.raw = httpx.Client(timeout=httpx.Timeout(timeout, read=600.0), transport=transport,
                                follow_redirects=True, headers={"User-Agent": f"unidroid-subnet/{__version__}"})

    def close(self) -> None:
        self.client.close()
        self.raw.close()

    # ---------------------------------------------------------------- transport

    def request(self, method: str, path: str, *, params: dict[str, Any] | None = None,
                body: Any = None, signed: bool = False, api_key: bool = False) -> Any:
        """One API call. Unauthenticated unless ``signed`` (hotkey signature) or ``api_key`` (Bearer key).

        ``path`` is the decoded path; it is percent-encoded on the wire and signed decoded, which is how the
        server recomputes the message."""
        query = urlencode(params) if params else ""
        raw_body = protocol.canonical_json(body) if body is not None else b""
        wire = quote(path, safe="/-._~:@!$&'()*+,;=") + (f"?{query}" if query else "")
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if api_key:
            if not self._api_key:
                raise ApiError(0, "api.key is not set")
            headers["Authorization"] = f"Bearer {self._api_key}"
        if signed:
            timestamp = int(time.time())
            nonce = secrets.token_hex(16)
            message = protocol.request_message(method, unquote(path) + (f"?{query}" if query else ""),
                                               timestamp, nonce, raw_body)
            with self._sign_lock:
                signature = self.signer.sign(message)
            headers.update({"X-Hotkey": self.signer.ss58, "X-Timestamp": str(timestamp),
                            "X-Nonce": nonce, "X-Signature": signature})
        try:
            resp = self.client.request(method, wire, content=raw_body or None, headers=headers)
        except httpx.HTTPError as exc:
            raise ApiError(0, f"cannot reach {self.base}: {type(exc).__name__}") from exc
        if resp.status_code >= 400:
            raise ApiError(resp.status_code, _detail(resp))
        return resp.json() if resp.content else None

    # ---------------------------------------------------------------- endpoints

    def platform(self) -> dict:
        return self.request("GET", "/v1/platform")

    def queue(self, limit: int) -> list[dict]:
        """What this hotkey should evaluate next, in the order to evaluate it. No secrets."""
        data = self.request("GET", "/v1/validator/queue", params={"hotkey": self.signer.ss58, "limit": limit},
                            api_key=True)
        queue = data.get("queue") if isinstance(data, dict) else None
        if not isinstance(queue, list):
            raise ApiError(0, "the queue response has no 'queue' list")
        return queue

    def fetch(self, submission_id: int) -> dict:
        """The miner's Hugging Face read token and a bundle link for one submission. Signed, and recorded."""
        return self.request("POST", f"/v1/validator/submissions/{submission_id}/fetch",
                            body={"bundle": True, "token": True}, signed=True)

    def benchmark_download(self, benchmark_id: str) -> dict:
        return self.request("GET", f"/v1/benchmarks/{benchmark_id}/download", signed=True)

    def post_result(self, payload: dict, signature: str, results: dict | None, error: str | None) -> dict:
        body: dict[str, Any] = {"payload": payload, "signature": signature}
        if results is not None:
            body["results"] = results
        if error:
            body["error"] = error
        return self.request("POST", "/v1/validator/results", body=body)

    def weight_targets(self) -> dict:
        return self.request("GET", "/v1/weights/targets")

    # ---------------------------------------------------------------- downloads

    def download_to(self, url: str, target: Path, *, max_bytes: int) -> tuple[str, int]:
        """Stream a presigned link to ``target``. Returns (sha256, size). Stops past ``max_bytes``."""
        digest = hashlib.sha256()
        size = 0
        try:
            with self.raw.stream("GET", url) as resp:  # the link is the credential: nothing else is sent
                if resp.status_code >= 400:
                    raise ApiError(resp.status_code, "the download link was refused or has expired")
                with target.open("wb") as out:
                    for chunk in resp.iter_bytes(1 << 20):
                        size += len(chunk)
                        if size > max_bytes:
                            raise ApiError(0, f"the download is larger than the {max_bytes} bytes allowed")
                        out.write(chunk)
                        digest.update(chunk)
        except httpx.HTTPError as exc:
            raise ApiError(0, f"download failed: {type(exc).__name__}") from exc
        return digest.hexdigest(), size


def sign_result(signer: Signer, payload: dict) -> str:
    """Hotkey signature over the canonical payload (PROTOCOL.md section 6)."""
    return signer.sign(protocol.canonical_json(payload))


def compact(obj: Any) -> str:
    """Short JSON for log lines."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)[:500]


# ---------------------------------------------------------------- the job record

PHASES = ("public", "private")


@dataclass(frozen=True)
class BrainRef:
    id: str
    family: str
    image: str
    submission_mode: str
    submission_code: bool
    max_gpu_mem_gb: float | None


@dataclass(frozen=True)
class BundleRef:
    url: str = field(repr=False)
    sha256: str
    size_bytes: int
    agent_yaml_sha256: str
    weights_digest: str


@dataclass(frozen=True)
class BenchmarkRef:
    benchmark_id: str
    sha256: str
    size_bytes: int
    source: str


@dataclass(frozen=True)
class Job:
    job_id: str
    submission_id: int
    challenge_id: str
    phase: str
    hotkey: str
    hf_repo: str
    commit_sha: str
    hf_token: str | None = field(repr=False)
    brain: BrainRef
    task_repo: str
    eval_repo: str
    eval_config: str
    benchmarks: tuple[BenchmarkRef, ...]
    bundle: BundleRef | None
    payload: dict[str, Any] = field(repr=False)
    # What the challenge pins. Empty when the platform sent none; the runner refuses such a job with an error.
    task_commit: str = ""
    eval_commit: str = ""
    sandbox_image: str = ""
    brain_comm_repo: str = ""
    brain_comm_commit: str = ""


def _str(raw: dict, key: str, where: str = "job") -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise Deferred(f"{where} has no '{key}'")
    return value


def needs_grant(job: Job) -> bool:
    """True for a queue entry: it has a bundle but no link to download it yet."""
    return job.bundle is not None and not job.bundle.url


def with_grant(job: Job, grant: object) -> Job:
    """``job`` with the secrets ``fetch`` returned: the miner's token and the bundle link.

    The grant must describe the same submission and bundle as the queue entry. A mismatch is the platform's
    problem, so it raises ``Deferred``.
    """
    if not isinstance(grant, dict) or job.bundle is None:
        raise Deferred(f"job {job.job_id}: the fetch response is not usable")
    ref = grant.get("bundle")
    if not isinstance(ref, dict) or not isinstance(ref.get("url"), str) or not ref["url"]:
        raise Deferred(f"job {job.job_id}: the fetch response has no bundle link")
    if grant.get("submission_id") != job.submission_id:
        raise Deferred(f"job {job.job_id}: the fetch response is for another submission")
    for key in ("sha256", "agent_yaml_sha256", "weights_digest"):
        if str(ref.get(key) or "").lower() != getattr(job.bundle, key):
            raise Deferred(f"job {job.job_id}: the fetched bundle's '{key}' differs from the queue's")
    token = grant.get("hf_token")
    return replace(job, hf_token=token if isinstance(token, str) and token else None,
                   bundle=replace(job.bundle, url=ref["url"]))


def parse_job(raw: object) -> Job:
    """Validate one entry of the queue. A malformed job is the platform's problem, so it raises ``Deferred``.

    A queue entry has no ``hf_token`` and its bundle has no ``url``: ``with_grant`` adds them after ``fetch``."""
    if not isinstance(raw, dict):
        raise Deferred("a job is not an object")
    job_id = _str(raw, "job_id")
    submission_id = raw.get("submission_id")
    if isinstance(submission_id, bool) or not isinstance(submission_id, int):
        raise Deferred(f"job {job_id} has no integer 'submission_id'")
    phase = raw.get("phase")
    if phase not in PHASES:
        raise Deferred(f"job {job_id} has an unknown phase")
    brain_raw = raw.get("brain")
    if not isinstance(brain_raw, dict):
        raise Deferred(f"job {job_id} has no brain")
    brain = BrainRef(
        id=str(brain_raw.get("id") or ""),
        family=str(brain_raw.get("family") or raw.get("model_family") or ""),
        image=_str(brain_raw, "image", f"job {job_id} brain"),
        submission_mode=str(brain_raw.get("submission_mode") or "bundle"),
        submission_code=bool(brain_raw.get("submission_code")),
        max_gpu_mem_gb=float(brain_raw["max_gpu_mem_gb"]) if isinstance(brain_raw.get("max_gpu_mem_gb"), (int, float))
        and not isinstance(brain_raw.get("max_gpu_mem_gb"), bool) else None,
    )
    benchmarks = []
    for item in raw.get("benchmarks") or []:
        if not isinstance(item, dict) or not isinstance(item.get("benchmark_id"), str):
            raise Deferred(f"job {job_id} has a malformed benchmark entry")
        size = item.get("size_bytes")
        benchmarks.append(BenchmarkRef(
            benchmark_id=item["benchmark_id"],
            sha256=str(item.get("sha256") or "").lower(),
            size_bytes=int(size) if isinstance(size, int) and not isinstance(size, bool) else 0,
            source=str(item.get("source") or ""),
        ))
    bundle = None
    bundle_raw = raw.get("bundle")
    if isinstance(bundle_raw, dict):
        size = bundle_raw.get("size_bytes")
        bundle = BundleRef(
            url=str(bundle_raw.get("url") or ""),
            sha256=str(bundle_raw.get("sha256") or "").lower(),
            size_bytes=int(size) if isinstance(size, int) and not isinstance(size, bool) else 0,
            agent_yaml_sha256=str(bundle_raw.get("agent_yaml_sha256") or "").lower(),
            weights_digest=str(bundle_raw.get("weights_digest") or "").lower(),
        )
    token = raw.get("hf_token")
    payload = raw.get("payload")
    return Job(
        job_id=job_id,
        submission_id=submission_id,
        challenge_id=_str(raw, "challenge_id"),
        phase=phase,
        hotkey=_str(raw, "hotkey"),
        hf_repo=_str(raw, "hf_repo"),
        commit_sha=_str(raw, "commit_sha"),
        hf_token=token if isinstance(token, str) and token else None,
        brain=brain,
        task_repo=str(raw.get("task_repo") or ""),
        eval_repo=str(raw.get("eval_repo") or ""),
        eval_config=_str(raw, "eval_config"),
        benchmarks=tuple(benchmarks),
        bundle=bundle,
        payload=payload if isinstance(payload, dict) else {},
        task_commit=str(raw.get("task_commit") or ""),
        eval_commit=str(raw.get("eval_commit") or ""),
        sandbox_image=str(raw.get("sandbox_image") or ""),
        brain_comm_repo=str(raw.get("brain_comm_repo") or ""),
        brain_comm_commit=str(raw.get("brain_comm_commit") or ""),
    )
