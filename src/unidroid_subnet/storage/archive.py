# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single archive and path validation module for miner bundles and BenchHub archives.

Miner bundles follow the strict stored-ZIP rules of ``PROTOCOL.md`` section 4 and raise ``Failed`` on
any violation. Benchmark archives allow compression and subdirectories (up to ``max_bytes`` / ``max_files``)
and raise ``Deferred`` on any violation. Both set ``0o755`` on directories and ``0o644`` on files in a
single pass during extraction so containers without ``CAP_DAC_OVERRIDE`` can read them directly.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import zipfile
from fnmatch import fnmatch
from pathlib import Path

from unidroid_subnet.errors import Deferred, Failed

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

BUNDLE_MAX_BYTES = 256 * 1024 * 1024
BUNDLE_MAX_FILES = 2000
BUNDLE_MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_PROBLEMS = 8

_UNSAFE_KEY = re.compile(r"[:#\"'\x00-\x1f\x7f]")
_S_IFMT, _S_IFLNK = 0o170000, 0o120000
_CHUNK = 8 << 20


def fail(problems: list[str]) -> Failed:
    shown = problems[:MAX_PROBLEMS]
    more = f" (and {len(problems) - len(shown)} more)" if len(problems) > len(shown) else ""
    return Failed("; ".join(shown) + more)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- path rules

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
    """Why a bundle archive entry is refused, or None."""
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


def _ensure_dirs_readable(directory: Path, root: Path, seen_dirs: set[Path]) -> None:
    """Create ``directory`` under ``root`` and set ``0o755`` once per directory."""
    if directory in seen_dirs:
        return
    directory.mkdir(parents=True, exist_ok=True)
    cur = directory
    while cur not in seen_dirs:
        seen_dirs.add(cur)
        cur.chmod(0o755)
        if cur == root or root not in cur.parents:
            break
        cur = cur.parent


# ---------------------------------------------------------------- miner bundle ZIP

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
    """Validate a miner bundle archive, then extract its files under ``dest`` in one pass."""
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
        seen_dirs: set[Path] = set()
        _ensure_dirs_readable(dest, dest, seen_dirs)
        for info in infos:
            target = (dest / info.filename).resolve()
            if dest not in target.parents:
                raise Failed(f"{info.filename}: path leaves the submission folder")
            _ensure_dirs_readable(target.parent, dest, seen_dirs)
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


# ---------------------------------------------------------------- benchmark ZIP

def extract_benchmark_zip(archive: Path, dest: Path, *, max_bytes: int, max_files: int) -> None:
    """Safely extract a BenchHub archive into ``dest`` in one pass. Raises ``Deferred`` on any violation."""
    dest = dest.resolve()
    seen_dirs: set[Path] = set()
    _ensure_dirs_readable(dest, dest, seen_dirs)
    written_total = 0
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise Deferred("the benchmark archive holds too many entries")
        for info in infos:
            name = info.filename
            if not name or "\\" in name or name.startswith("/") or ".." in name.split("/"):
                raise Deferred("the benchmark archive holds an unsafe path")
            if info.flag_bits & 0x1:
                raise Deferred("the benchmark archive holds an encrypted entry")
            mode = (info.external_attr >> 16) & _S_IFMT
            if mode == _S_IFLNK:
                raise Deferred("the benchmark archive holds a symlink")
            target = (dest / name).resolve()
            if target != dest and dest not in target.parents:
                raise Deferred("the benchmark archive holds an unsafe path")
            if name.endswith("/"):
                _ensure_dirs_readable(target, dest, seen_dirs)
                continue
            _ensure_dirs_readable(target.parent, dest, seen_dirs)
            with zf.open(info) as src, target.open("wb") as out:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    written_total += len(chunk)
                    if written_total > max_bytes:
                        raise Deferred("the benchmark archive expands past the size limit")
                    out.write(chunk)
            target.chmod(0o644)
