# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pinned checkouts, against real git and local repositories standing in for GitHub."""

import os
import shutil
import subprocess

import pytest
from helpers import HEX_A

from unidroid_subnet.errors import Deferred
from unidroid_subnet.storage.caches import RepoCache

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")

URL = "https://github.com/Unidroid-AI/isaac-eval"
ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
       "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, env=ENV, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def origin(tmp_path):
    """A bare repository with two commits, serving any commit by sha as GitHub does."""
    work = tmp_path / "origin-work"
    work.mkdir()
    git(work, "init", "-q", "-b", "main")
    (work / "eval.py").write_text("print('v1')\n")
    git(work, "add", ".")
    git(work, "commit", "-q", "-m", "one")
    first = git(work, "rev-parse", "HEAD")
    (work / "eval.py").write_text("print('v2')\n")
    (work / "run.sh").write_text("#!/bin/sh\n")
    (work / "run.sh").chmod(0o755)
    git(work, "add", ".")
    git(work, "commit", "-q", "-m", "two")
    second = git(work, "rev-parse", "HEAD")
    bare = tmp_path / "origin.git"
    git(tmp_path, "clone", "-q", "--bare", str(work), str(bare))
    git(bare, "config", "uploadpack.allowAnySHA1InWant", "true")
    return bare, first, second


def make_cache(tmp_path, bare):
    """Real git, but 'https://github.com/<org>/<repo>.git' is served from the local bare repository."""
    calls = []

    def run(cmd, **kwargs):
        calls.append(list(cmd))
        cmd = [str(bare) if part.startswith("https://github.com/") else part for part in cmd]
        # `check` arrives through kwargs (RepoCache passes check=False)
        return subprocess.run(cmd, **{**kwargs, "env": {**kwargs["env"], **ENV}})  # noqa: PLW1510

    cache = RepoCache(tmp_path / "cache", run=run)
    cache.calls = calls
    return cache


def test_a_pinned_commit_is_checked_out_exactly(tmp_path, origin):
    bare, first, _ = origin
    cache = make_cache(tmp_path, bare)
    path = cache.checkout(URL, first)
    assert (path / "eval.py").read_text() == "print('v1')\n" and not (path / "run.sh").exists()
    assert git(path, "rev-parse", "HEAD") == first


def test_two_commits_of_one_repository_live_side_by_side(tmp_path, origin):
    bare, first, second = origin
    cache = make_cache(tmp_path, bare)
    one, two = cache.checkout(URL, first), cache.checkout(URL, second)
    assert one != two and (two / "eval.py").read_text() == "print('v2')\n"


def test_the_cache_key_ignores_how_the_url_is_spelled(tmp_path, origin):
    bare, first, _ = origin
    cache = make_cache(tmp_path, bare)
    assert cache.checkout(URL, first) == cache.checkout(URL.lower() + ".git", first)


def test_a_verified_checkout_is_reused_without_fetching(tmp_path, origin):
    bare, first, _ = origin
    cache = make_cache(tmp_path, bare)
    cache.checkout(URL, first)
    cache.calls.clear()
    cache.checkout(URL, first)
    assert not any("fetch" in call for call in cache.calls)


def test_a_modified_checkout_is_restored_not_trusted(tmp_path, origin):
    bare, first, _ = origin
    cache = make_cache(tmp_path, bare)
    path = cache.checkout(URL, first)
    path.joinpath("eval.py").chmod(0o644)
    path.joinpath("eval.py").write_text("print('tampered')\n")
    again = cache.checkout(URL, first)
    assert again.joinpath("eval.py").read_text() == "print('v1')\n"


def test_an_untracked_file_added_to_a_checkout_is_removed(tmp_path, origin):
    bare, first, _ = origin
    cache = make_cache(tmp_path, bare)
    path = cache.checkout(URL, first)
    (path / "backdoor.py").write_text("x")
    assert not (cache.checkout(URL, first) / "backdoor.py").exists()


def test_an_ignored_file_is_also_detected(tmp_path, origin):
    bare, first, _ = origin
    cache = make_cache(tmp_path, bare)
    path = cache.checkout(URL, first)
    (path / ".git" / "info" / "exclude").write_text("hidden.py\n")
    (path / "hidden.py").write_text("x")
    assert not (cache.checkout(URL, first) / "hidden.py").exists()


def test_an_unknown_commit_is_deferred_and_leaves_no_scratch(tmp_path, origin):
    bare, _, _ = origin
    cache = make_cache(tmp_path, bare)
    with pytest.raises(Deferred, match="git fetch failed"):
        cache.checkout(URL, "f" * 40)
    slug = cache.root / "unidroid-ai__isaac-eval"
    assert not any(slug.iterdir()), "no half-made checkout is left behind"


def test_the_checkout_is_readable_by_a_container_whatever_the_umask(tmp_path, origin):
    bare, _, second = origin
    path = make_cache(tmp_path, bare).checkout(URL, second)
    if os.name == "posix":
        assert (path / "eval.py").stat().st_mode & 0o777 == 0o644
        assert (path / "run.sh").stat().st_mode & 0o777 == 0o755
        assert path.stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize("url", ["https://evil.example/a/b", "file:///etc", "git@github.com:a/b", "https://github.com/a"])
def test_only_github_links_are_fetched(tmp_path, origin, url):
    bare, first, _ = origin
    cache = make_cache(tmp_path, bare)
    with pytest.raises(Deferred, match="not https://github.com"):
        cache.checkout(url, first)
    assert cache.calls == []


def test_git_is_run_without_prompts_or_user_configuration(tmp_path, origin):
    bare, first, _ = origin
    seen = []

    def run(cmd, **kwargs):
        seen.append(kwargs["env"])
        return subprocess.run([str(bare) if p.startswith("https://github.com/") else p for p in cmd],  # noqa: PLW1510
                              **{**kwargs, "env": {**kwargs["env"], **ENV}})

    RepoCache(tmp_path / "cache", run=run).checkout(URL, first)
    assert all(e["GIT_TERMINAL_PROMPT"] == "0" and e["GIT_LFS_SKIP_SMUDGE"] == "1" for e in seen)


def test_a_missing_git_binary_is_deferred(tmp_path):
    def run(cmd, **kwargs):
        raise FileNotFoundError("git")

    with pytest.raises(Deferred, match="could not run"):
        RepoCache(tmp_path / "cache", run=run).checkout(URL, HEX_A)


def test_for_job_checks_out_exactly_the_three_pinned_commits(tmp_path, origin):
    bare, first, second = origin
    cache = make_cache(tmp_path, bare)
    task, evaluator, comm = cache.for_job(("https://github.com/Unidroid-AI/task-x", first), (URL, second),
                                          ("https://github.com/unidroid-ai/brain-comm", first))
    assert git(task, "rev-parse", "HEAD") == first and git(evaluator, "rev-parse", "HEAD") == second
    assert git(comm, "rev-parse", "HEAD") == first
    assert task != comm  # one directory per repository and commit, never a shared "latest"


@pytest.mark.parametrize("commit", ["main", "HEAD", "v1.0.0", "abc123", "../../x", "A" * 40, ""])
def test_a_commit_that_is_not_a_full_sha_is_never_resolved(tmp_path, origin, commit):
    bare, _, _ = origin
    cache = make_cache(tmp_path, bare)
    with pytest.raises(Deferred, match="not a full commit SHA"):
        cache.checkout(URL, commit)
    assert cache.calls == []
