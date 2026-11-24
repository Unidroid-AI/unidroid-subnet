# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What this validator fetches for itself: the private benchmark, and the pinned repositories.

The benchmark comes through ``GET /v1/benchmarks/{id}/download``, must hash to the job's sha256, and is extracted
once. ``task_repo`` and ``eval_repo`` arrive as links with no commit, so the commits live in ``pins.repos`` and
the checkouts are made here, on the host, before a container starts. A failure in either is never the miner's:
it is ``Deferred``.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import subprocess
import uuid
import zipfile
from collections.abc import Callable
from pathlib import Path

from .api import Api, ApiError, BenchmarkRef
from .config import Pins, normalize_repo_url
from .errors import Deferred

# ---------------------------------------------------------------- the benchmark

log = logging.getLogger(__name__)

MAX_BENCHMARK_BYTES = 20 * 1024 ** 3
MAX_BENCHMARK_FILES = 200_000
_VERIFIED = ".unidroid-verified"


def _safe_extract(archive: Path, dest: Path, *, max_bytes: int) -> None:
    """Extract without leaving ``dest``, without links, and without writing more than ``max_bytes``."""
    dest = dest.resolve()
    written_total = 0
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_BENCHMARK_FILES:
            raise Deferred("the benchmark archive holds too many entries")
        for info in infos:
            name = info.filename
            if not name or "\\" in name or name.startswith("/") or ".." in name.split("/"):
                raise Deferred("the benchmark archive holds an unsafe path")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise Deferred("the benchmark archive holds a symlink")
            target = (dest / name).resolve()
            if target != dest and dest not in target.parents:
                raise Deferred("the benchmark archive holds an unsafe path")
            if name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as out:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    written_total += len(chunk)
                    if written_total > max_bytes:
                        raise Deferred("the benchmark archive expands past the size limit")
                    out.write(chunk)
    for path in [dest, *dest.rglob("*")]:  # readable by the sandbox whatever the umask was
        path.chmod(0o755 if path.is_dir() else 0o644)


def bundle_root(extracted: Path) -> Path:
    """The folder holding ``manifest.yaml``: the extraction root, or the single folder inside it."""
    if (extracted / "manifest.yaml").is_file():
        return extracted
    children = [p for p in extracted.iterdir() if p.is_dir() and p.name != "__MACOSX"]
    if len(children) == 1 and (children[0] / "manifest.yaml").is_file():
        return children[0]
    raise Deferred("the benchmark bundle has no manifest.yaml at its root")


def ensure_benchmark(api: Api, ref: BenchmarkRef, cache_dir: Path) -> Path:
    """The extracted bundle of one benchmark (a folder with ``manifest.yaml``). Raises ``Deferred``."""
    if len(ref.sha256) != 64:
        raise Deferred(f"benchmark {ref.benchmark_id} has no sha256 in the job")
    final = cache_dir / "benchmarks" / ref.sha256
    if (final / _VERIFIED).is_file():
        return bundle_root(final)
    try:
        grant = api.benchmark_download(ref.benchmark_id)
    except ApiError as exc:
        raise Deferred(f"benchmark {ref.benchmark_id} download was refused: {exc.detail}") from exc
    if str(grant.get("sha256") or "").lower() != ref.sha256 or not grant.get("url"):
        raise Deferred(f"benchmark {ref.benchmark_id}: the download does not match the job's sha256")
    cache_dir.mkdir(parents=True, exist_ok=True)
    scratch = cache_dir / "benchmarks" / f".tmp-{uuid.uuid4().hex[:12]}"
    scratch.mkdir(parents=True, exist_ok=True)
    archive = scratch / "benchmark.zip"
    try:
        limit = min(MAX_BENCHMARK_BYTES, int(ref.size_bytes * 1.02) + (1 << 20)) if ref.size_bytes else MAX_BENCHMARK_BYTES
        try:
            digest, _size = api.download_to(str(grant["url"]), archive, max_bytes=limit)
        except ApiError as exc:
            raise Deferred(f"benchmark {ref.benchmark_id} download failed: {exc.detail}") from exc
        if digest != ref.sha256:
            raise Deferred(f"benchmark {ref.benchmark_id}: the downloaded zip's sha256 differs from the job's")
        extracted = scratch / "tree"
        try:
            _safe_extract(archive, extracted, max_bytes=MAX_BENCHMARK_BYTES)
        except zipfile.BadZipFile as exc:
            raise Deferred(f"benchmark {ref.benchmark_id} is not a valid zip") from exc
        archive.unlink(missing_ok=True)
        (extracted / _VERIFIED).write_text(ref.sha256 + "\n", encoding="utf-8")
        if final.exists():
            shutil.rmtree(final, ignore_errors=True)
        extracted.rename(final)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return bundle_root(final)


# ---------------------------------------------------------------- the repositories

GIT_TIMEOUT_S = 900
Runner = Callable[..., subprocess.CompletedProcess]


class RepoCache:
    def __init__(self, cache_dir: Path, *, run: Runner = subprocess.run):
        self.root = cache_dir / "repos"
        self._run = run

    def _git(self, args: list[str], cwd: Path | None = None) -> str:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1",
               "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
        try:
            done = self._run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True,
                             timeout=GIT_TIMEOUT_S, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise Deferred(f"git {args[0]} could not run: {type(exc).__name__}") from exc
        if done.returncode != 0:
            raise Deferred(f"git {args[0]} failed: {' '.join((done.stderr or done.stdout or '').split())[:300]}")
        return done.stdout.strip()

    def _intact(self, path: Path, commit: str) -> bool:
        if not (path / ".git").exists():
            return False
        try:
            return (self._git(["rev-parse", "HEAD"], path) == commit
                    and not self._git(["status", "--porcelain", "--ignored"], path))
        except Deferred:
            return False

    def checkout(self, url: str, commit: str) -> Path:
        """The repository at exactly ``commit``. Raises ``Deferred`` when it cannot be fetched or does not match."""
        normalized = normalize_repo_url(url)
        if normalized is None:
            raise Deferred("repository link is not https://github.com/<org>/<repo>")
        slug = normalized.removeprefix("https://github.com/").replace("/", "__")
        final = self.root / slug / commit
        if self._intact(final, commit):
            return final
        shutil.rmtree(final, ignore_errors=True)
        scratch = self.root / slug / f".tmp-{uuid.uuid4().hex[:12]}"
        scratch.mkdir(parents=True, exist_ok=True)
        try:
            self._git(["init", "-q", str(scratch)])
            self._git(["config", "core.fileMode", "false"], scratch)
            self._git(["remote", "add", "origin", normalized + ".git"], scratch)
            self._git(["fetch", "-q", "--depth", "1", "--no-tags", "origin", commit], scratch)
            self._git(["-c", "advice.detachedHead=false", "checkout", "-q", "--detach", "FETCH_HEAD"], scratch)
            head = self._git(["rev-parse", "HEAD"], scratch)
            if head != commit:
                raise Deferred(f"{normalized}: fetched {head[:10]}, expected {commit[:10]}")
            scratch.rename(final)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        for path in [final, *final.rglob("*")]:  # readable by the sandbox whatever the umask was
            if not path.is_symlink():
                executable = path.is_dir() or bool(path.stat().st_mode & 0o100)
                path.chmod(0o755 if executable else 0o644)
        return final

    def latest_commit(self, normalized: str) -> str:
        """The commit at the head of the repository's default branch."""
        out = self._git(["ls-remote", normalized + ".git", "HEAD"])
        commit = out.split()[0] if out else ""
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise Deferred(f"{normalized}: cannot read the latest commit")
        return commit

    def resolve(self, pins: Pins, url: str) -> tuple[str, str]:
        """(normalized URL, commit): the operator's pin when there is one, else the latest commit of the link."""
        pinned = pins.commit_for(url)
        if pinned is not None:
            return pinned
        normalized = normalize_repo_url(url)
        if normalized is None:
            raise Deferred(f"repository link {url!r} is not https://github.com/<org>/<repo>")
        return normalized, self.latest_commit(normalized)

    def for_job(self, pins: Pins, task_repo: str, eval_repo: str) -> tuple[Path, Path, Path]:
        """(task package, isaac-eval, brain-comm). The repositories come from the challenge; each runs at the latest
        commit of its link unless ``pins`` freezes it."""
        task = self.checkout(*self.resolve(pins, task_repo))
        evaluator = self.checkout(*self.resolve(pins, eval_repo))
        if pins.brain_comm_commit:
            comm = self.checkout(pins.brain_comm_repo, pins.brain_comm_commit)
        else:
            comm = self.checkout(*self.resolve(pins, pins.brain_comm_repo))
        return task, evaluator, comm