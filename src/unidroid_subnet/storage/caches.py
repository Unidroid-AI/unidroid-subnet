# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Benchmark bundle cache (with private-benchmark eviction) and shallow commit-pinned git RepoCache."""

from __future__ import annotations

import inspect
import json
import logging
import os
import shutil
import subprocess
import uuid
import zipfile
from collections.abc import Callable
from pathlib import Path

from unidroid_subnet.clients.api import Api, ApiError
from unidroid_subnet.config import is_commit, normalize_repo_url
from unidroid_subnet.errors import Deferred
from unidroid_subnet.models import BenchmarkRef
from unidroid_subnet.storage.archive import extract_benchmark_zip

log = logging.getLogger(__name__)

MAX_BENCHMARK_BYTES = 20 * 1024 ** 3
MAX_BENCHMARK_FILES = 200_000
_VERIFIED = ".unidroid-verified"
_META = ".unidroid-meta.json"


# ---------------------------------------------------------------- benchmarks

def bundle_root(extracted: Path) -> Path:
    """The folder holding ``manifest.yaml``: the extraction root, or the single folder inside it."""
    if (extracted / "manifest.yaml").is_file():
        return extracted
    children = [p for p in extracted.iterdir() if p.is_dir() and p.name != "__MACOSX"]
    if len(children) == 1 and (children[0] / "manifest.yaml").is_file():
        return children[0]
    raise Deferred("the benchmark bundle has no manifest.yaml at its root")


def _supports_kwarg(fn: Callable[..., object], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _write_meta(directory: Path, benchmark_id: str, sha256: str, visibility: str) -> None:
    (directory / _META).write_text(
        json.dumps({"benchmark_id": benchmark_id, "sha256": sha256, "visibility": visibility}),
        encoding="utf-8",
    )


def _refresh_visibility(directory: Path, ref: BenchmarkRef) -> None:
    if not ref.visibility:
        return
    meta_path = directory / _META
    existing: dict[str, object] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, ValueError):
            existing = {}
    wanted = ref.visibility.lower()
    if str(existing.get("visibility") or "").lower() != wanted:
        _write_meta(directory, ref.benchmark_id, ref.sha256, wanted)


def sync_benchmark_visibilities(cache_dir: Path, refs: list[BenchmarkRef] | tuple[BenchmarkRef, ...]) -> None:
    """Backfill or update cached ``.unidroid-meta.json`` visibility from active queue entries."""
    bench_root = cache_dir / "benchmarks"
    if not bench_root.is_dir():
        return
    for ref in refs:
        if len(ref.sha256) == 64 and ref.visibility:
            entry = bench_root / ref.sha256
            if entry.is_dir():
                _refresh_visibility(entry, ref)


def ensure_benchmark(api: Api, ref: BenchmarkRef, cache_dir: Path) -> Path:
    """Ensure ``ref`` is downloaded, verified against ``ref.sha256``, and extracted. Raises ``Deferred``."""
    if len(ref.sha256) != 64:
        raise Deferred(f"benchmark {ref.benchmark_id} has no sha256 in the job")
    final = cache_dir / "benchmarks" / ref.sha256
    root_verified = final / _VERIFIED
    if root_verified.is_file():
        root = bundle_root(final)
        if root == final or (root / _VERIFIED).is_file() or root_verified.is_file():
            _refresh_visibility(final, ref)
            return root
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
        limit = (
            min(MAX_BENCHMARK_BYTES, int(ref.size_bytes * 1.02) + (1 << 20))
            if ref.size_bytes
            else MAX_BENCHMARK_BYTES
        )
        dl_kwargs: dict[str, object] = {"max_bytes": limit}
        if _supports_kwarg(api.download_to, "expected_bytes"):
            dl_kwargs["expected_bytes"] = ref.size_bytes
        if _supports_kwarg(api.download_to, "refresh"):
            dl_kwargs["refresh"] = lambda: str(api.benchmark_download(ref.benchmark_id)["url"])
        try:
            digest, _size = api.download_to(str(grant["url"]), archive, **dl_kwargs)  # type: ignore[arg-type]
        except ApiError as exc:
            raise Deferred(f"benchmark {ref.benchmark_id} download failed: {exc.detail}") from exc
        if digest != ref.sha256:
            raise Deferred(f"benchmark {ref.benchmark_id}: the downloaded zip's sha256 differs from the job's")
        extracted = scratch / "tree"
        try:
            extract_benchmark_zip(archive, extracted, max_bytes=MAX_BENCHMARK_BYTES, max_files=MAX_BENCHMARK_FILES)
        except zipfile.BadZipFile as exc:
            raise Deferred(f"benchmark {ref.benchmark_id} is not a valid zip") from exc
        archive.unlink(missing_ok=True)
        visibility = str(grant.get("visibility") or ref.visibility or "").lower()
        _write_meta(extracted, ref.benchmark_id, ref.sha256, visibility)
        (extracted / _VERIFIED).write_text(ref.sha256 + "\n", encoding="utf-8")
        if final.exists():
            shutil.rmtree(final, ignore_errors=True)
        extracted.rename(final)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return bundle_root(final)


def evict_inactive_private(cache_dir: Path, active_sha256s: set[str]) -> int:
    """Remove cached private benchmarks that are no longer referenced by any active job in the queue."""
    bench_root = cache_dir / "benchmarks"
    if not bench_root.is_dir():
        return 0
    evicted = 0
    for entry in list(bench_root.iterdir()):
        if not entry.is_dir() or entry.name.startswith(".tmp") or entry.name.lower() in active_sha256s:
            continue
        meta_path = entry / _META
        visibility = "private"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                visibility = str(meta.get("visibility") or "").lower()
            except (OSError, ValueError):
                visibility = "private"
        if visibility == "private":
            log.info("evicting inactive private benchmark %s", entry.name[:12])
            shutil.rmtree(entry, ignore_errors=True)
            evicted += 1
    return evicted


# ---------------------------------------------------------------- git repositories

GIT_TIMEOUT_S = 900
Runner = Callable[..., subprocess.CompletedProcess]


class RepoCache:
    def __init__(self, cache_dir: Path, *, run: Runner = subprocess.run):
        self.root = cache_dir / "repos"
        self._run = run

    def _git(self, args: list[str], cwd: Path | None = None) -> str:
        env = {
            **os.environ,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_LFS_SKIP_SMUDGE": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
        }
        try:
            done = self._run(
                ["git", *args],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=GIT_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise Deferred(f"git {args[0]} could not run: {type(exc).__name__}") from exc
        if done.returncode != 0:
            raise Deferred(f"git {args[0]} failed: {' '.join((done.stderr or done.stdout or '').split())[:300]}")
        return done.stdout.strip()

    def _intact(self, path: Path, commit: str) -> bool:
        if not (path / ".git").exists():
            return False
        try:
            return (
                self._git(["rev-parse", "HEAD"], path) == commit
                and not self._git(["status", "--porcelain", "--ignored"], path)
            )
        except Deferred:
            return False

    def checkout(self, url: str, commit: str) -> Path:
        """The repository at exactly ``commit``. Raises ``Deferred`` when it cannot be fetched or does not match."""
        normalized = normalize_repo_url(url)
        if normalized is None:
            raise Deferred("repository link is not https://github.com/<org>/<repo>")
        if not is_commit(commit):
            raise Deferred(f"{normalized}: the pin is not a full commit SHA")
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
        for path in [final, *final.rglob("*")]:
            if not path.is_symlink():
                executable = path.is_dir() or bool(path.stat().st_mode & 0o100)
                path.chmod(0o755 if executable else 0o644)
        return final

    def for_job(
        self,
        task: tuple[str, str],
        evaluator: tuple[str, str],
        comm: tuple[str, str],
    ) -> tuple[Path, Path, Path]:
        """(task package, evaluator repo, brain-comm), each a ``(repository link, commit)`` pair."""
        return self.checkout(*task), self.checkout(*evaluator), self.checkout(*comm)

    def prune_lru(self, keep_commits: set[str], *, max_entries: int = 24) -> int:
        """Evict oldest unpinned commit checkouts when total cached checkouts exceed ``max_entries``."""
        if not self.root.is_dir():
            return 0
        entries: list[tuple[float, Path]] = []
        for slug_dir in self.root.iterdir():
            if not slug_dir.is_dir():
                continue
            for commit_dir in slug_dir.iterdir():
                if not commit_dir.is_dir() or commit_dir.name.startswith(".tmp"):
                    continue
                if commit_dir.name in keep_commits:
                    continue
                try:
                    mtime = commit_dir.stat().st_mtime
                except OSError:
                    mtime = 0.0
                entries.append((mtime, commit_dir))
        if len(entries) <= max_entries:
            return 0
        entries.sort(key=lambda item: item[0])
        removed = 0
        for _mtime, victim in entries[: len(entries) - max_entries]:
            shutil.rmtree(victim, ignore_errors=True)
            removed += 1
        return removed
