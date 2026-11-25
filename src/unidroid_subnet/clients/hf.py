# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hugging Face snapshot resolution, precheck, and cache-isolated download."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from unidroid_subnet import protocol
from unidroid_subnet.errors import Failed, JobFailure, TransientFetch, Unavailable
from unidroid_subnet.storage.archive import fail

_SHA40 = re.compile(r"^[0-9a-f]{40}$")
MAX_FILES = 20_000  # the backend's limit for one submission
_GB = 1024 ** 3


@dataclass(frozen=True)
class RepoFile:
    path: str
    hash: str  # LFS sha256, or the git blob id of a file without LFS
    size: int
    lfs: bool


@dataclass(frozen=True)
class Snapshot:
    repo: str
    sha: str
    files: tuple[RepoFile, ...]

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def manifest_hash(self) -> str:
        return protocol.manifest_hash((f.path, f.hash) for f in self.files)


def valid_sha(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA40.match(value))


def _status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def _is_network(exc: BaseException) -> bool:
    names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(
        names
        & {
            "ConnectionError",
            "ConnectError",
            "ConnectTimeout",
            "ReadTimeout",
            "Timeout",
            "TimeoutError",
            "ReadError",
            "RemoteProtocolError",
            "LocalEntryNotFoundError",
            "OfflineModeIsEnabled",
            "ProxyError",
            "SSLError",
        }
    )


def classify(exc: BaseException, what: str) -> JobFailure | TransientFetch:
    """Classify a Hugging Face error into ``Unavailable`` or retryable ``TransientFetch``."""
    status = _status(exc)
    if status in (401, 403, 404, 410):
        reason = {
            401: "the read token was refused",
            403: "access to the repository was refused",
            404: "the repository or commit was not found",
            410: "the repository is gone",
        }[status]
        return Unavailable(f"{what}: {reason} (HTTP {status})")
    if status == 429 or (status is not None and status >= 500) or _is_network(exc):
        return TransientFetch(f"{what}: Hugging Face is not reachable ({type(exc).__name__})")
    names = {cls.__name__ for cls in type(exc).__mro__}
    if names & {"RepositoryNotFoundError", "RevisionNotFoundError", "GatedRepoError", "EntryNotFoundError"}:
        return Unavailable(f"{what}: the repository or commit is not available")
    return Unavailable(f"{what}: Hugging Face refused the request ({type(exc).__name__})")


def resolve(repo: str, sha: str, token: str | None) -> Snapshot:
    """The exact commit and its file listing, without downloading. Raises the classified outcome."""
    from huggingface_hub import HfApi

    try:
        info = HfApi().model_info(repo, revision=sha, files_metadata=True, token=token or False)
    except Exception as exc:
        raise classify(exc, f"{repo}@{sha[:10]}") from exc
    files = []
    for sibling in info.siblings or []:
        if sibling.lfs is not None:
            lfs = sibling.lfs
            digest = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
            files.append(RepoFile(sibling.rfilename, str(digest).lower(), int(sibling.size or 0), True))
        else:
            files.append(RepoFile(sibling.rfilename, sibling.blob_id or "", int(sibling.size or 0), False))
    return Snapshot(repo, str(info.sha), tuple(files))


def precheck(
    snapshot: Snapshot,
    commit_sha: str,
    declared: dict[str, str],
    *,
    max_weights_gb: float,
    expected_manifest_hash: str = "",
) -> None:
    """Fail before downloading when the commit listing or manifest_hash is wrong or too large."""
    if snapshot.sha != commit_sha:
        raise Unavailable(f"{snapshot.repo}: commit {commit_sha[:10]} did not resolve to itself")
    if len(snapshot.files) > MAX_FILES:
        raise Failed(f"{len(snapshot.files)} files exceeds the limit of {MAX_FILES}")
    if snapshot.total_bytes > max_weights_gb * _GB:
        raise Failed(
            f"the commit holds {snapshot.total_bytes / _GB:.1f} GB; this validator accepts at most "
            f"{max_weights_gb:g} GB"
        )
    problems = []
    remote = {
        f.path: f
        for f in snapshot.files
        if f.path != ".gitattributes" and not (f.path == "README.md" and "README.md" not in declared)
    }
    for path in sorted(set(remote) - set(declared)):
        problems.append(f"{path}: at the commit, not in agent.yaml")
    for path in sorted(set(declared) - set(remote)):
        problems.append(f"{path}: in agent.yaml, not at the commit")
    for path in sorted(set(remote) & set(declared)):
        file = remote[path]
        if file.lfs and file.hash != declared[path]:
            problems.append(f"{path}: sha256 at the commit differs from agent.yaml")
    if not problems and expected_manifest_hash and all(f.hash for f in snapshot.files):
        if snapshot.manifest_hash != expected_manifest_hash.lower():
            problems.append("commit manifest_hash differs from the signed value")
    if problems:
        raise fail(problems)


def download(repo: str, sha: str, token: str | None, dest: Path, *, cache_dir: Path | None = None) -> None:
    """Download every file of ``sha`` into ``dest``, isolating temporary hub/Xet caches to ``cache_dir``."""
    from huggingface_hub import snapshot_download

    isolated_cache = cache_dir if cache_dir is not None else dest.parent / ".hf_cache"
    xet_cache = isolated_cache / "xet"
    isolated_cache.mkdir(parents=True, exist_ok=True)
    prev_xet = os.environ.get("HF_XET_CACHE")
    os.environ["HF_XET_CACHE"] = str(xet_cache)
    try:
        snapshot_download(repo, revision=sha, token=token or False, local_dir=dest, cache_dir=isolated_cache)
    except Exception as exc:
        shutil.rmtree(dest, ignore_errors=True)
        raise classify(exc, f"{repo}@{sha[:10]}") from exc
    finally:
        if prev_xet is None:
            os.environ.pop("HF_XET_CACHE", None)
        else:
            os.environ["HF_XET_CACHE"] = prev_xet
        shutil.rmtree(isolated_cache, ignore_errors=True)


class HfClient:
    """Default Hugging Face client passed by constructor injection (tests inject ``FakeHf``)."""

    @staticmethod
    def valid_sha(value: object) -> bool:
        return valid_sha(value)

    @staticmethod
    def resolve(repo: str, sha: str, token: str | None) -> Snapshot:
        return resolve(repo, sha, token)

    @staticmethod
    def precheck(
        snapshot: Snapshot,
        commit_sha: str,
        declared: dict[str, str],
        *,
        max_weights_gb: float,
        expected_manifest_hash: str = "",
    ) -> None:
        precheck(
            snapshot,
            commit_sha,
            declared,
            max_weights_gb=max_weights_gb,
            expected_manifest_hash=expected_manifest_hash,
        )

    @staticmethod
    def download(repo: str, sha: str, token: str | None, dest: Path, *, cache_dir: Path | None = None) -> None:
        download(repo, sha, token, dest, cache_dir=cache_dir)
