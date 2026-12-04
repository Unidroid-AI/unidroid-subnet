# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""HTTP client for the Unidroid platform and presigned artifact downloads (PROTOCOL.md sections 5-7)."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, unquote, urlencode

import httpx

from unidroid_subnet import __version__, protocol
from unidroid_subnet.models import (  # noqa: F401 - re-exported for callers importing job types from api
    PHASES,
    BenchmarkRef,
    BrainRef,
    BundleRef,
    Job,
    needs_grant,
    parse_job,
    with_grant,
)
from unidroid_subnet.storage.archive import sha256_file

RANGE_MIN_BYTES = 32 * 1024 * 1024
RANGE_CHUNK_BYTES = 16 * 1024 * 1024
RANGE_WORKERS = 4
_CONTENT_RANGE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+)$")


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
    if isinstance(detail, list):
        return "; ".join(f"{'.'.join(str(x) for x in d.get('loc', []))}: {d.get('msg')}" for d in detail)[:500]
    return str(detail)[:500]


class Api:
    def __init__(
        self,
        base_url: str,
        signer: Signer,
        *,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        api_key: str | None = None,
    ):
        self.base = base_url.rstrip("/")
        self.signer = signer
        self._api_key = api_key
        self._sign_lock = threading.Lock()
        self.client = httpx.Client(
            base_url=self.base,
            timeout=timeout,
            transport=transport,
            headers={"User-Agent": f"unidroid-subnet/{__version__}"},
        )
        self.raw = httpx.Client(
            timeout=httpx.Timeout(timeout, read=600.0),
            transport=transport,
            follow_redirects=True,
            headers={"User-Agent": f"unidroid-subnet/{__version__}"},
        )

    def close(self) -> None:
        self.client.close()
        self.raw.close()

    # ---------------------------------------------------------------- transport

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: Any = None,
        signed: bool = False,
        api_key: bool = False,
    ) -> Any:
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
            message = protocol.request_message(
                method, unquote(path) + (f"?{query}" if query else ""), timestamp, nonce, raw_body
            )
            with self._sign_lock:
                signature = self.signer.sign(message)
            headers.update({
                "X-Hotkey": self.signer.ss58,
                "X-Timestamp": str(timestamp),
                "X-Nonce": nonce,
                "X-Signature": signature,
            })
        try:
            resp = self.client.request(method, wire, content=raw_body or None, headers=headers)
        except httpx.HTTPError as exc:
            raise ApiError(0, f"cannot reach {self.base}: {type(exc).__name__}") from exc
        if resp.status_code >= 400:
            raise ApiError(resp.status_code, _detail(resp))
        return resp.json() if resp.content else None

    # ---------------------------------------------------------------- endpoints

    def platform(self) -> dict[str, Any]:
        return self.request("GET", "/v1/platform")

    def queue(self, limit: int) -> list[dict[str, Any]]:
        data = self.request(
            "GET", "/v1/validator/queue", params={"hotkey": self.signer.ss58, "limit": limit}, api_key=True
        )
        queue = data.get("queue") if isinstance(data, dict) else None
        if not isinstance(queue, list):
            raise ApiError(0, "the queue response has no 'queue' list")
        return queue

    def report_refused(self, refused: list[tuple[str, str]], job: str | None = None) -> dict[str, Any] | None:
        """Tell the platform which hosts the egress proxy refused, as ``(host, "https" | "http")`` pairs.

        An admin then allows or ignores each one (Admin, Sandbox egress, Requested hosts). Raises ``ApiError``; the
        caller treats it as best effort.
        """
        body = {"refused": [{"host": host, "kind": kind} for host, kind in refused[:50]], "job": (job or "")[:64] or None}
        return self.request("POST", "/v1/validator/egress/refused", params={"hotkey": self.signer.ss58}, body=body,
                            api_key=True)

    def egress(self) -> dict[str, Any]:
        """The hosts the evaluator sandbox may reach: ``{"hosts": [...], "digest": ..., "port": 443}``.

        ``ignored`` (when the platform sends it) lists hosts an admin chose to ignore: refused, but never a reason
        to defer a job.
        """
        data = self.request("GET", "/v1/validator/egress", params={"hotkey": self.signer.ss58}, api_key=True)
        if not isinstance(data, dict) or not isinstance(data.get("hosts"), list):
            raise ApiError(0, "the egress response has no 'hosts' list")
        return data

    def fetch(self, submission_id: int) -> dict[str, Any]:
        return self.request(
            "POST", f"/v1/validator/submissions/{submission_id}/fetch", body={"bundle": True, "token": True}, signed=True
        )

    def benchmark_download(self, benchmark_id: str) -> dict[str, Any]:
        return self.request("GET", f"/v1/benchmarks/{benchmark_id}/download", signed=True)

    def post_result(
        self,
        payload: dict[str, Any],
        signature: str,
        results: dict[str, Any] | None,
        error: str | None,
        *,
        attestation: dict[str, str] | None = None,
        log: str | None = None,
        artifacts: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"payload": payload, "signature": signature}
        if results is not None:
            body["results"] = results
        elif attestation:
            body["attestation"] = attestation
        if error:
            body["error"] = error
        if log:
            body["log"] = log
        if artifacts:
            body["artifacts"] = artifacts
        return self.request("POST", "/v1/validator/results", body=body)

    def weight_targets(self) -> dict[str, Any]:
        return self.request("GET", "/v1/weights/targets")

    # ---------------------------------------------------------------- downloads

    def _stream_to(self, resp: httpx.Response, target: Path, *, max_bytes: int) -> tuple[str, int]:
        digest = hashlib.sha256()
        size = 0
        with target.open("wb") as out:
            for chunk in resp.iter_bytes(1 << 20):
                size += len(chunk)
                if size > max_bytes:
                    raise ApiError(0, f"the download is larger than the {max_bytes} bytes allowed")
                out.write(chunk)
                digest.update(chunk)
        return digest.hexdigest(), size

    def _download_range_chunk(
        self,
        url_state: list[str],
        url_lock: threading.Lock,
        target: Path,
        start: int,
        end: int,
        refresh: Callable[[], str] | None,
    ) -> None:
        expected = end - start + 1
        for attempt in range(1, 4):
            with url_lock:
                current_url = url_state[0]
            try:
                with self.raw.stream("GET", current_url, headers={"Range": f"bytes={start}-{end}"}) as resp:
                    if resp.status_code in (401, 403) and refresh is not None and attempt < 3:
                        with url_lock:
                            if url_state[0] == current_url:
                                url_state[0] = refresh()
                        continue
                    if resp.status_code != 206:
                        raise ApiError(resp.status_code, "range request was refused or unsupported")
                    written = 0
                    with target.open("r+b") as fh:
                        fh.seek(start)
                        for part in resp.iter_bytes(1 << 20):
                            written += len(part)
                            if written > expected:
                                raise ApiError(0, "range chunk exceeded requested byte span")
                            fh.write(part)
                    if written != expected:
                        raise ApiError(0, "range chunk ended early")
                    return
            except httpx.HTTPError as exc:
                if attempt == 3:
                    raise ApiError(0, f"download failed: {type(exc).__name__}") from exc

    def download_to(
        self,
        url: str,
        target: Path,
        *,
        max_bytes: int,
        expected_bytes: int = 0,
        refresh: Callable[[], str] | None = None,
    ) -> tuple[str, int]:
        """Download a presigned URL to ``target``. Uses parallel HTTP Range chunks on large files."""
        target.parent.mkdir(parents=True, exist_ok=True)
        if expected_bytes < RANGE_MIN_BYTES:
            try:
                with self.raw.stream("GET", url) as resp:
                    if resp.status_code >= 400:
                        raise ApiError(resp.status_code, "the download link was refused or has expired")
                    return self._stream_to(resp, target, max_bytes=max_bytes)
            except httpx.HTTPError as exc:
                raise ApiError(0, f"download failed: {type(exc).__name__}") from exc

        first_end = RANGE_CHUNK_BYTES - 1
        try:
            with self.raw.stream("GET", url, headers={"Range": f"bytes=0-{first_end}"}) as resp:
                if resp.status_code >= 400:
                    raise ApiError(resp.status_code, "the download link was refused or has expired")
                if resp.status_code != 206:
                    return self._stream_to(resp, target, max_bytes=max_bytes)
                cr = _CONTENT_RANGE.match(resp.headers.get("Content-Range", "").strip())
                if cr is None or int(cr.group(1)) != 0:
                    raise ApiError(0, "invalid Content-Range header on 206 response")
                actual_first_end = int(cr.group(2))
                total = int(cr.group(3))
                if total > max_bytes:
                    raise ApiError(0, f"the download is larger than the {max_bytes} bytes allowed")
                with target.open("wb") as fh:
                    fh.truncate(total)
                    written = 0
                    for part in resp.iter_bytes(1 << 20):
                        written += len(part)
                        if written > actual_first_end + 1:
                            raise ApiError(0, "range chunk exceeded requested byte span")
                        fh.write(part)
                    if written != actual_first_end + 1:
                        raise ApiError(0, "range chunk ended early")
        except httpx.HTTPError as exc:
            raise ApiError(0, f"download failed: {type(exc).__name__}") from exc

        spans: list[tuple[int, int]] = []
        offset = actual_first_end + 1
        while offset < total:
            end = min(offset + RANGE_CHUNK_BYTES - 1, total - 1)
            spans.append((offset, end))
            offset = end + 1

        if spans:
            url_state = [url]
            url_lock = threading.Lock()
            with ThreadPoolExecutor(max_workers=min(RANGE_WORKERS, len(spans))) as pool:
                futures = [
                    pool.submit(self._download_range_chunk, url_state, url_lock, target, s, e, refresh)
                    for s, e in spans
                ]
                for fut in futures:
                    fut.result()
        return sha256_file(target), total


def sign_result(signer: Signer, payload: dict[str, Any]) -> str:
    """Hotkey signature over the canonical payload (PROTOCOL.md section 6)."""
    return signer.sign(protocol.canonical_json(payload))


def compact(obj: Any) -> str:
    """Short JSON for log lines."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)[:500]
