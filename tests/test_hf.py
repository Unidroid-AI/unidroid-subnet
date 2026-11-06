# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import pytest

from unidroid_subnet import submission as hf
from unidroid_subnet.errors import Failed, TransientFetch, Unavailable
from unidroid_subnet.submission import RepoFile, Snapshot

SHA = "a" * 40


def http_error(status):
    return type("HfHubHTTPError", (Exception,), {})("boom") if status is None else _with_status(status)


def _with_status(status):
    exc = Exception("boom")
    exc.response = SimpleNamespace(status_code=status)
    return exc


@pytest.mark.parametrize("status", [401, 403, 404, 410])
def test_a_refused_or_missing_repo_is_unavailable(status):
    assert isinstance(hf.classify(_with_status(status), "alice/m"), Unavailable)


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_rate_limits_and_server_errors_are_transient(status):
    assert isinstance(hf.classify(_with_status(status), "alice/m"), TransientFetch)


@pytest.mark.parametrize("name", ["ConnectError", "ReadTimeout", "ConnectionError", "SSLError"])
def test_network_errors_are_transient(name):
    assert isinstance(hf.classify(type(name, (Exception,), {})("x"), "alice/m"), TransientFetch)


def test_hub_not_found_classes_are_unavailable():
    for name in ("RepositoryNotFoundError", "RevisionNotFoundError", "GatedRepoError"):
        assert isinstance(hf.classify(type(name, (Exception,), {})("x"), "alice/m"), Unavailable)


def test_anything_else_is_unavailable_without_leaking_the_message():
    outcome = hf.classify(ValueError("token hf_secret at /home/x"), "alice/m")
    assert isinstance(outcome, Unavailable) and "hf_secret" not in outcome.reason and "ValueError" in outcome.reason


def snapshot(files, sha=SHA):
    return Snapshot("alice/m", sha, tuple(files))


def lfs(path, digest, size=10):
    return RepoFile(path, digest, size, True)


def test_precheck_accepts_a_matching_listing():
    files = [lfs("m.bin", "1" * 64), RepoFile("c.json", "blob", 5, False), RepoFile(".gitattributes", "x", 1, False),
             RepoFile("README.md", "y", 1, False)]
    hf.precheck(snapshot(files), SHA, {"m.bin": "1" * 64, "c.json": "2" * 64}, max_weights_gb=1)


def test_precheck_keeps_a_declared_readme_in_the_comparison():
    files = [lfs("m.bin", "1" * 64), RepoFile("README.md", "y", 1, False)]
    with pytest.raises(Failed, match="README.md: in agent.yaml, not at the commit"):
        hf.precheck(snapshot(files[:1]), SHA, {"m.bin": "1" * 64, "README.md": "3" * 64}, max_weights_gb=1)
    hf.precheck(snapshot(files), SHA, {"m.bin": "1" * 64, "README.md": "3" * 64}, max_weights_gb=1)


def test_precheck_reports_extra_missing_and_mismatched_files():
    files = [lfs("m.bin", "9" * 64), RepoFile("extra.txt", "b", 1, False)]
    with pytest.raises(Failed) as exc:
        hf.precheck(snapshot(files), SHA, {"m.bin": "1" * 64, "gone.bin": "2" * 64}, max_weights_gb=1)
    text = str(exc.value)
    assert "extra.txt: at the commit, not in agent.yaml" in text
    assert "gone.bin: in agent.yaml, not at the commit" in text
    assert "m.bin: sha256 at the commit differs" in text


def test_precheck_refuses_an_oversized_commit_before_downloading():
    big = [lfs("m.bin", "1" * 64, size=3 * 1024**3)]
    with pytest.raises(Failed, match="at most 2 GB"):
        hf.precheck(snapshot(big), SHA, {"m.bin": "1" * 64}, max_weights_gb=2)


def test_precheck_refuses_too_many_files(monkeypatch):
    monkeypatch.setattr(hf, "MAX_FILES", 2)
    files = [RepoFile(f"f{i}", "x", 1, False) for i in range(3)]
    with pytest.raises(Failed, match="exceeds the limit"):
        hf.precheck(snapshot(files), SHA, {}, max_weights_gb=1)


def test_a_commit_that_does_not_resolve_to_itself_is_unavailable():
    with pytest.raises(Unavailable, match="did not resolve"):
        hf.precheck(snapshot([], sha="b" * 40), SHA, {}, max_weights_gb=1)


def test_valid_sha():
    assert hf.valid_sha(SHA)
    for bad in ("A" * 40, "a" * 39, "a" * 41, "main", None, 5):
        assert not hf.valid_sha(bad)
