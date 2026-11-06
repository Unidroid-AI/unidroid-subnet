# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A miner's files: the bundle rules, the Hugging Face weights, and the checked ``/submission``.

The ZIP rules mirror the backend and ``brain-comm check``. This validator applies them again, because it extracts
the archive onto its own disk and must not trust a record it did not check. The miner's read token is passed
explicitly and only for that job; the validator's own ``HF_TOKEN`` is never used.
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import sys
import unicodedata
import zipfile
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from . import protocol
from .api import Api, ApiError, Job
from .errors import Deferred, Failed, TransientFetch, Unavailable
from .yaml_min import load_yaml

AGENT_YAML = "agent.yaml"
WEIGHTS_DIR = "weights"
ROOT_FILE_PREFIXES = ("README", "LICENSE", "NOTICE")
ROOT_DIRS = ("brain", "train", "tests", "docs")
REQUIRED_DIRS = ("brain", "train")
REFUSED_FILES = (
    "*.pyc", "*.pyo", "*.pkl", "*.pickle", "*.joblib", "*.dill",
    "*.so", "*.pyd", "*.dll", "*.dylib", "*.exe",
    "*.zip", "*.tar", "*.gz", "*.tgz", "*.bz2", "*.xz", "*.7z", "*.rar", "*.whl", "*.egg", "*.jar",
)
# Added by Hugging Face downloads, not by the miner.
HF_CACHE_DIR = ".cache"
HF_GENERATED = (".gitattributes",)

BUNDLE_MAX_BYTES = 256 * 1024 * 1024
BUNDLE_MAX_FILES = 2000
BUNDLE_MAX_FILE_BYTES = 32 * 1024 * 1024
AGENT_YAML_MAX_BYTES = 256 * 1024
MAX_PROBLEMS = 8  # a miner gets the first few, not a wall of text

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
# agent.yaml is read by brain-comm's minimal parser: a key cannot hold ':' or '#', nor start or end with spaces.
_UNSAFE_KEY = re.compile(r"[:#\"'\x00-\x1f\x7f]")
_S_IFMT, _S_IFLNK = 0o170000, 0o120000
_CHUNK = 8 << 20


def fail(problems: list[str]) -> Failed:
    shown = problems[:MAX_PROBLEMS]
    more = f" (and {len(problems) - len(shown)} more)" if len(problems) > len(shown) else ""
    return Failed("; ".join(shown) + more)


# ---------------------------------------------------------------- paths

def path_problem(path: str) -> str | None:
    """Rules shared by archive entries and weights files. None when the path is acceptable."""
    if not path or len(path) > 400:
        return "empty or too long path"
    if "\\" in path or path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        return f"{path}: use relative paths with '/' separators"
    if unicodedata.normalize("NFC", path) != path:
        return f"{path}: path is not NFC-normalized"
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        return f"{path}: control characters in path"
    if any(part in ("", ".", "..") for part in path.split("/")):
        return f"{path}: empty, '.' or '..' path segment"
    return None


def entry_problem(path: str) -> str | None:
    """Why an archive entry is refused, or None."""
    problem = path_problem(path)
    if problem:
        return problem
    parts = path.split("/")
    if any(part.startswith(".") for part in parts):
        return f"{path}: dot files are not allowed in the bundle"
    if "__pycache__" in parts:
        return f"{path}: __pycache__ is not allowed in the bundle"
    if parts[0] == WEIGHTS_DIR:
        return f"{path}: weights/ goes to Hugging Face, not into the bundle"
    if len(parts) == 1:
        if path != AGENT_YAML and not path.upper().startswith(ROOT_FILE_PREFIXES):
            return f"{path}: only agent.yaml, README, LICENSE and NOTICE files may sit at the root"
    elif parts[0] not in ROOT_DIRS:
        return f"{path}: top-level directory must be one of {', '.join(d + '/' for d in ROOT_DIRS)}"
    if any(fnmatch(parts[-1].lower(), pattern) for pattern in REFUSED_FILES):
        return f"{path}: compiled code, pickles and archives are not allowed in the bundle"
    return None


def weights_key_problem(path: str) -> str | None:
    problem = path_problem(path)
    if problem:
        return problem
    if _UNSAFE_KEY.search(path) or path != path.strip():
        return f"{path}: weights paths cannot hold ':', '#', quotes or surrounding spaces"
    if any(part.startswith(".") for part in path.split("/")):
        return f"{path}: dot files are not allowed in weights/ (brain-comm check refuses them)"
    return None


# ---------------------------------------------------------------- hashing

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- the archive

def archive_problems(infos: list[zipfile.ZipInfo]) -> list[str]:
    """Every rule the backend applies to the central directory. Empty when the archive is acceptable."""
    if not infos:
        return ["the archive is empty"]
    if len(infos) > BUNDLE_MAX_FILES:
        return [f"{len(infos)} entries exceeds the limit of {BUNDLE_MAX_FILES}"]
    problems: list[str] = []
    seen: set[str] = set()
    total = 0
    for info in infos:
        name = info.filename
        if name.endswith("/"):
            problems.append(f"{name}: directory entries are not allowed")
            continue
        problem = entry_problem(name)
        if problem:
            problems.append(problem)
        if name.lower() in seen:
            problems.append(f"{name}: two entries differ only by case")
        seen.add(name.lower())
        if (info.external_attr >> 16) & _S_IFMT == _S_IFLNK:
            problems.append(f"{name}: symlinks are not allowed")
        if info.flag_bits & 0x1:
            problems.append(f"{name}: encrypted entries are not allowed")
        if info.compress_type != zipfile.ZIP_STORED or info.compress_size != info.file_size:
            problems.append(f"{name}: entries must be stored uncompressed")
        if info.file_size > BUNDLE_MAX_FILE_BYTES:
            problems.append(f"{name}: {info.file_size} bytes exceeds the per-file limit of {BUNDLE_MAX_FILE_BYTES}")
        total += info.file_size
    if total > BUNDLE_MAX_BYTES:
        problems.append(f"the archive holds {total} bytes; the limit is {BUNDLE_MAX_BYTES}")
    names = {i.filename for i in infos}
    if AGENT_YAML not in names:
        problems.append("agent.yaml is missing at the archive root")
    for required in REQUIRED_DIRS:
        if not any(n.startswith(required + "/") for n in names):
            problems.append(f"{required}/ must hold at least one file")
    return problems


def extract_bundle(archive: Path, dest: Path) -> list[str]:
    """Check the archive, then write its files under ``dest``. Returns the archive paths.

    Raises ``Failed`` for anything the rules refuse. Nothing is written until every entry has passed. Files
    are written with plain permissions, whatever the archive says, and never outside ``dest``.
    """
    try:
        zf = zipfile.ZipFile(archive)
    except (zipfile.BadZipFile, OSError) as exc:
        raise Failed(f"not a valid ZIP archive: {type(exc).__name__}") from exc
    names: list[str] = []
    with zf:
        infos = zf.infolist()
        problems = archive_problems(infos)
        if problems:
            raise fail(problems)
        dest = dest.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        for info in infos:
            target = (dest / info.filename).resolve()
            if dest not in target.parents:  # entry_problem already refuses '..'; this is the second lock
                raise Failed(f"{info.filename}: path leaves the submission folder")
            target.parent.mkdir(parents=True, exist_ok=True)
            written = 0
            try:
                with zf.open(info) as src, target.open("xb") as out:
                    for chunk in iter(lambda: src.read(1 << 20), b""):
                        written += len(chunk)
                        if written > info.file_size:
                            raise Failed(f"{info.filename}: entry is longer than its header says")
                        out.write(chunk)
            except FileExistsError as exc:
                raise Failed(f"{info.filename}: two entries share one path") from exc
            except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
                raise Failed(f"{info.filename}: unreadable entry ({type(exc).__name__})") from exc
            if written != info.file_size:
                raise Failed(f"{info.filename}: entry is shorter than its header says")
            target.chmod(0o644)
            names.append(info.filename)
    return names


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
    """agent.yaml must hash to the signed value and its weights map must give the signed digest.

    Returns the declared weights (path to sha256).
    """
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
    """Remove what Hugging Face adds: ``.cache/``, ``.gitattributes`` and a README.md agent.yaml does not list."""
    cache = weights / HF_CACHE_DIR
    if cache.is_symlink():
        cache.unlink()
    elif cache.is_dir():
        shutil.rmtree(cache, ignore_errors=True)
    for name in HF_GENERATED:
        (weights / name).unlink(missing_ok=True)
    if "README.md" not in declared:
        (weights / "README.md").unlink(missing_ok=True)


def weights_problems(weights: Path, declared: dict[str, str]) -> list[str]:
    """Differences between ``weights/`` and the hashes agent.yaml declares. Same rules as ``brain-comm check``."""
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
    for name in sorted(set(present) & set(declared)):
        if sha256_file(present[name]) != declared[name]:
            problems.append(f"sha256 mismatch for weights/{name}")
    return problems


# ---------------------------------------------------------------- Hugging Face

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


def _status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def _is_network(exc: BaseException) -> bool:
    names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(names & {"ConnectionError", "ConnectError", "ConnectTimeout", "ReadTimeout", "Timeout", "TimeoutError",
                         "ReadError", "RemoteProtocolError", "LocalEntryNotFoundError", "OfflineModeIsEnabled",
                         "ProxyError", "SSLError"})


def classify(exc: BaseException, what: str):
    """The outcome for an error from Hugging Face: ``unavailable`` for a repo, commit or token that no longer
    works; a retryable ``TransientFetch`` for a network error, a rate limit or a server error."""
    status = _status(exc)
    if status in (401, 403, 404, 410):
        reason = {401: "the read token was refused", 403: "access to the repository was refused",
                  404: "the repository or commit was not found", 410: "the repository is gone"}[status]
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


def precheck(snapshot: Snapshot, commit_sha: str, declared: dict[str, str], *, max_weights_gb: float) -> None:
    """Fail before downloading when the listing alone shows the submission is wrong or too large."""
    if snapshot.sha != commit_sha:
        raise Unavailable(f"{snapshot.repo}: commit {commit_sha[:10]} did not resolve to itself")
    if len(snapshot.files) > MAX_FILES:
        raise Failed(f"{len(snapshot.files)} files exceeds the limit of {MAX_FILES}")
    if snapshot.total_bytes > max_weights_gb * _GB:
        raise Failed(f"the commit holds {snapshot.total_bytes / _GB:.1f} GB; this validator accepts at most "
                     f"{max_weights_gb:g} GB")
    problems = []
    remote = {f.path: f for f in snapshot.files
              if f.path != ".gitattributes" and not (f.path == "README.md" and "README.md" not in declared)}
    for path in sorted(set(remote) - set(declared)):
        problems.append(f"{path}: at the commit, not in agent.yaml")
    for path in sorted(set(declared) - set(remote)):
        problems.append(f"{path}: in agent.yaml, not at the commit")
    for path in sorted(set(remote) & set(declared)):
        file = remote[path]
        if file.lfs and file.hash != declared[path]:
            problems.append(f"{path}: sha256 at the commit differs from agent.yaml")
    if problems:
        raise fail(problems)


def download(repo: str, sha: str, token: str | None, dest: Path) -> None:
    """Every file of one commit into ``dest``. Raises the classified outcome."""
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(repo, revision=sha, token=token or False, local_dir=dest)
    except Exception as exc:
        shutil.rmtree(dest, ignore_errors=True)
        raise classify(exc, f"{repo}@{sha[:10]}") from exc


def valid_sha(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA40.match(value))


# ---------------------------------------------------------------- assembling /submission

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prepared:
    submission: Path
    declared: dict[str, str]
    attestation: dict[str, str]  # only hashes this validator checked itself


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
            # An expired link or a network error says nothing about the miner; the next poll brings a new link.
            raise Deferred(f"bundle download for job {job.job_id}: {exc.detail}") from exc
        if digest == ref.sha256:
            return
        log.warning("bundle sha256 differs for job %s (attempt %d)", job.job_id, attempt)
    raise Failed("the bundle's sha256 differs from the signed value")


def _check_record(job: Job) -> None:
    """The job's own fields must agree with the miner's signed payload. A disagreement is the platform's."""
    payload = job.payload
    pairs = {
        "hf_repo": job.hf_repo,
        "commit_sha": job.commit_sha,
        "hotkey": job.hotkey,
        "challenge_id": job.challenge_id,
        "bundle_sha256": job.bundle.sha256 if job.bundle else None,
        "agent_yaml_sha256": job.bundle.agent_yaml_sha256 if job.bundle else None,
        "weights_digest": job.bundle.weights_digest if job.bundle else None,
    }
    for key, value in pairs.items():
        signed = payload.get(key)
        if signed is not None and value is not None and str(signed).lower() != str(value).lower():
            raise Deferred(f"job {job.job_id}: '{key}' differs from the miner's signed payload")


def prepare_submission(job: Job, work: Path, api: Api, *, max_weights_gb: float,
                       hf: Any = None) -> Prepared:
    """Build ``work/submission`` for one job. Raises ``Failed``, ``Unavailable``, ``Deferred`` or ``TransientFetch``."""
    if hf is None:  # the real client; tests pass a stand-in with the same methods
        hf = sys.modules[__name__]
    if job.bundle is None:
        raise Unavailable("the job carries no bundle; this validator evaluates bundle submissions only")
    if job.brain.submission_mode != "bundle":
        raise Failed(f"brain submission mode '{job.brain.submission_mode}' is not supported; bundle submissions only")
    if not hf.valid_sha(job.commit_sha):
        raise Failed("commit_sha is not a full 40-character commit")
    _check_record(job)

    submission = work / "submission"
    archive = work / "bundle.zip"
    work.mkdir(parents=True, exist_ok=True)
    # A retry after a crash must not meet the previous attempt's files: that would look like the miner's fault.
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
        submission, agent_yaml_sha256=job.bundle.agent_yaml_sha256, weights_digest=job.bundle.weights_digest)

    snapshot = hf.resolve(job.hf_repo, job.commit_sha, job.hf_token)
    hf.precheck(snapshot, job.commit_sha, declared, max_weights_gb=max_weights_gb)
    weights = submission / WEIGHTS_DIR
    hf.download(job.hf_repo, job.commit_sha, job.hf_token, weights)
    clean_hf_files(weights, declared)
    problems = weights_problems(weights, declared)
    if problems:
        shutil.rmtree(weights, ignore_errors=True)
        raise fail(problems)
    return Prepared(
        submission=submission,
        declared=declared,
        attestation={
            "commit_sha": snapshot.sha,
            "bundle_sha256": job.bundle.sha256,
            "agent_yaml_sha256": job.bundle.agent_yaml_sha256,
            "weights_digest": job.bundle.weights_digest,
        },
    )
