# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Assembling and verifying a miner's ``/submission`` directory from bundle ZIP + Hugging Face weights."""

from __future__ import annotations

import inspect
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unidroid_subnet import protocol
from unidroid_subnet.clients.api import Api, ApiError
from unidroid_subnet.clients.hf import (  # noqa: F401 - re-exported for callers/tests
    MAX_FILES,
    HfClient,
    RepoFile,
    Snapshot,
    classify,
    download,
    precheck,
    resolve,
    valid_sha,
)
from unidroid_subnet.errors import Deferred, Failed, Unavailable
from unidroid_subnet.models import Job
from unidroid_subnet.storage.archive import (  # noqa: F401 - re-exported for callers/tests
    AGENT_YAML,
    BUNDLE_MAX_BYTES,
    BUNDLE_MAX_FILE_BYTES,
    BUNDLE_MAX_FILES,
    MAX_PROBLEMS,
    REFUSED_FILES,
    REQUIRED_DIRS,
    ROOT_DIRS,
    ROOT_FILE_PREFIXES,
    WEIGHTS_DIR,
    archive_problems,
    entry_problem,
    extract_bundle,
    fail,
    path_problem,
    sha256_file,
    weights_key_problem,
)
from unidroid_subnet.yaml_min import load_yaml

log = logging.getLogger(__name__)

HF_CACHE_DIR = ".cache"
HF_GENERATED = (".gitattributes",)
AGENT_YAML_MAX_BYTES = 256 * 1024
SKIP_REHASH_LFS_MIN_BYTES = 64 * 1024 * 1024
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


# ---------------------------------------------------------------- agent.yaml

def parse_agent_yaml(data: bytes) -> tuple[dict[str, Any], dict[str, str]]:
    """The parsed agent.yaml and its weights map (path to lowercase sha256). Raises ``Failed``."""
    if len(data) > AGENT_YAML_MAX_BYTES:
        raise Failed(f"agent.yaml is larger than {AGENT_YAML_MAX_BYTES} bytes")
    try:
        config = load_yaml(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise Failed(f"agent.yaml: {exc}") from exc
    problems: list[str] = []
    entry = config.get("entry")
    if not isinstance(entry, str) or entry.count(":") != 1 or entry.startswith(":") or entry.endswith(":"):
        problems.append("agent.yaml: entry must be 'module:Class'")
    weights = config.get("weights")
    if not isinstance(weights, dict) or not weights:
        raise fail([*problems, "agent.yaml: weights must map each weights/ file to its sha256"])
    declared: dict[str, str] = {}
    for path, digest in weights.items():
        problem = weights_key_problem(str(path))
        if problem:
            problems.append(f"agent.yaml weights: {problem}")
            continue
        digest = str(digest).lower()
        if not _HEX64.match(digest):
            problems.append(f"agent.yaml weights: digest for {path} is not 64 hex characters")
            continue
        declared[str(path)] = digest
    lowered = [p.lower() for p in declared]
    if len(set(lowered)) != len(lowered):
        problems.append("agent.yaml weights: two paths differ only by case")
    if problems:
        raise fail(problems)
    return config, declared


def verify_agent_yaml(root: Path, *, agent_yaml_sha256: str, weights_digest: str) -> dict[str, str]:
    """Verify ``agent.yaml`` matches both signed hashes and return its ``weights`` map."""
    path = root / AGENT_YAML
    if not path.is_file() or path.is_symlink():
        raise Failed("agent.yaml is missing from the bundle")
    data = path.read_bytes()
    if protocol.sha256_hex(data) != agent_yaml_sha256.lower():
        raise Failed("agent.yaml: sha256 differs from the signed hash")
    _config, declared = parse_agent_yaml(data)
    if protocol.weights_digest(declared) != weights_digest.lower():
        raise Failed("agent.yaml weights map does not match the signed weights_digest")
    return declared


# ---------------------------------------------------------------- weights/

def clean_hf_files(weights: Path, declared: dict[str, str]) -> None:
    """Remove what Hugging Face adds: ``.cache/``, ``.gitattributes`` and an undeclared root ``README.md``."""
    cache = weights / HF_CACHE_DIR
    if cache.is_symlink():
        cache.unlink()
    elif cache.is_dir():
        shutil.rmtree(cache, ignore_errors=True)
    for name in HF_GENERATED:
        (weights / name).unlink(missing_ok=True)
    if "README.md" not in declared:
        (weights / "README.md").unlink(missing_ok=True)


def weights_problems(
    weights: Path,
    declared: dict[str, str],
    *,
    verified_lfs_sizes: dict[str, int] | None = None,
) -> list[str]:
    """Differences between ``weights/`` and ``agent.yaml``. Skips redundant re-read on large verified LFS files."""
    problems: list[str] = []
    if not weights.is_dir():
        return ["weights/ is missing"]
    present: dict[str, Path] = {}
    for path in sorted(weights.rglob("*")):
        rel = path.relative_to(weights)
        name = rel.as_posix()
        if path.is_symlink():
            problems.append(f"weights/{name}: symlinks are not allowed")
            continue
        if not path.is_file():
            continue
        if any(part.startswith(".") for part in rel.parts):
            problems.append(f"weights/{name}: hidden files are not allowed in weights/")
            continue
        present[name] = path
    for name in sorted(set(present) - set(declared)):
        problems.append(f"weights/{name} has no hash in agent.yaml")
    for name in sorted(set(declared) - set(present)):
        problems.append(f"weights/{name} is listed in agent.yaml but missing at the commit")
    lfs_sizes = verified_lfs_sizes or {}
    for name in sorted(set(present) & set(declared)):
        file_path = present[name]
        expected_lfs_size = lfs_sizes.get(name)
        if expected_lfs_size is not None and expected_lfs_size >= SKIP_REHASH_LFS_MIN_BYTES:
            try:
                if file_path.stat().st_size == expected_lfs_size:
                    continue
            except OSError:
                pass
        if sha256_file(file_path) != declared[name]:
            problems.append(f"sha256 mismatch for weights/{name}")
    return problems


# ---------------------------------------------------------------- assembling /submission

@dataclass(frozen=True)
class Prepared:
    submission: Path
    declared: dict[str, str]
    attestation: dict[str, str]


def _download_bundle(api: Api, job: Job, target: Path) -> None:
    ref = job.bundle
    assert ref is not None
    if ref.size_bytes > BUNDLE_MAX_BYTES:
        raise Failed(f"the bundle is {ref.size_bytes} bytes; the limit is {BUNDLE_MAX_BYTES}")
    if not ref.url or not ref.sha256 or not ref.agent_yaml_sha256 or not ref.weights_digest:
        raise Deferred(f"job {job.job_id} has an incomplete bundle record")
    for attempt in (1, 2):
        try:
            digest, _size = api.download_to(ref.url, target, max_bytes=BUNDLE_MAX_BYTES)
        except ApiError as exc:
            raise Deferred(f"bundle download for job {job.job_id}: {exc.detail}") from exc
        if digest == ref.sha256:
            return
        log.warning("bundle sha256 differs for job %s (attempt %d)", job.job_id, attempt)
    raise Failed("the bundle's sha256 differs from the signed value")


def _check_record_and_signature(job: Job) -> None:
    """Verify queue fields match ``job.payload``, then verify the miner's sr25519 signature."""
    payload = job.payload
    pairs = {
        "hf_repo": job.hf_repo,
        "commit_sha": job.commit_sha,
        "hotkey": job.hotkey,
        "challenge_id": job.challenge_id,
        "manifest_hash": job.manifest_hash or None,
        "bundle_sha256": job.bundle.sha256 if job.bundle else None,
        "agent_yaml_sha256": job.bundle.agent_yaml_sha256 if job.bundle else None,
        "weights_digest": job.bundle.weights_digest if job.bundle else None,
    }
    for key, value in pairs.items():
        signed = payload.get(key)
        if signed is not None and value is not None and str(signed).lower() != str(value).lower():
            raise Deferred(f"job {job.job_id}: '{key}' differs from the miner's signed payload")
    if job.signature and payload:
        if not protocol.verify_signature(job.hotkey, protocol.canonical_json(payload), job.signature):
            raise Failed("invalid miner signature over submission payload")


def prepare_submission(
    job: Job,
    work: Path,
    api: Api,
    *,
    max_weights_gb: float,
    hf: Any = None,
) -> Prepared:
    """Build ``work/submission`` for one job. Raises ``Failed``, ``Unavailable``, ``Deferred`` or ``TransientFetch``."""
    client = HfClient() if hf is None else hf
    if job.bundle is None:
        raise Unavailable("the job carries no bundle; this validator evaluates bundle submissions only")
    if job.brain.submission_mode != "bundle":
        raise Failed(f"brain submission mode '{job.brain.submission_mode}' is not supported; bundle submissions only")
    if not client.valid_sha(job.commit_sha):
        raise Failed("commit_sha is not a full 40-character commit")
    _check_record_and_signature(job)

    submission = work / "submission"
    archive = work / "bundle.zip"
    work.mkdir(parents=True, exist_ok=True)
    archive.unlink(missing_ok=True)
    if submission.exists():
        shutil.rmtree(submission, ignore_errors=True)
        if submission.exists():
            raise Deferred(f"job {job.job_id}: the work directory is not clean and cannot be emptied")
    try:
        _download_bundle(api, job, archive)
        extract_bundle(archive, submission)
    finally:
        archive.unlink(missing_ok=True)
    declared = verify_agent_yaml(
        submission, agent_yaml_sha256=job.bundle.agent_yaml_sha256, weights_digest=job.bundle.weights_digest
    )

    snapshot = client.resolve(job.hf_repo, job.commit_sha, job.hf_token)
    if _supports_kwarg(client.precheck, "expected_manifest_hash"):
        client.precheck(
            snapshot,
            job.commit_sha,
            declared,
            max_weights_gb=max_weights_gb,
            expected_manifest_hash=job.manifest_hash,
        )
    else:
        client.precheck(snapshot, job.commit_sha, declared, max_weights_gb=max_weights_gb)

    weights = submission / WEIGHTS_DIR
    if _supports_kwarg(client.download, "cache_dir"):
        client.download(job.hf_repo, job.commit_sha, job.hf_token, weights, cache_dir=work / ".hf_cache")
    else:
        client.download(job.hf_repo, job.commit_sha, job.hf_token, weights)
    clean_hf_files(weights, declared)
    lfs_sizes = {f.path: f.size for f in snapshot.files if f.lfs and f.hash == declared.get(f.path)}
    problems = weights_problems(weights, declared, verified_lfs_sizes=lfs_sizes)
    if problems:
        shutil.rmtree(weights, ignore_errors=True)
        raise fail(problems)
    attested_manifest = snapshot.manifest_hash if all(f.hash for f in snapshot.files) else job.manifest_hash
    attestation = {
        "commit_sha": snapshot.sha,
        "bundle_sha256": job.bundle.sha256,
        "agent_yaml_sha256": job.bundle.agent_yaml_sha256,
        "weights_digest": job.bundle.weights_digest,
    }
    if attested_manifest:
        attestation["manifest_hash"] = attested_manifest
    return Prepared(submission=submission, declared=declared, attestation=attestation)
