# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
from helpers import COMMIT, FakeApi, FakeHf, Submission, make_job, sha256, zip_bytes

from unidroid_subnet.clients.api import parse_job
from unidroid_subnet.engine import submission as real_hf
from unidroid_subnet.engine.submission import prepare_submission
from unidroid_subnet.errors import Deferred, Failed, TransientFetch, Unavailable

BUNDLE_URL = "https://files.example/bundle.zip?X-Sig=SECRET"


def setup(sub=None, **hf_kwargs):
    sub = sub or Submission()
    return sub, FakeApi({BUNDLE_URL: sub.zip}), FakeHf(sub, **hf_kwargs)


def run(tmp_path, job_raw, api, hf):
    return prepare_submission(parse_job(job_raw), tmp_path / "job", api, max_weights_gb=100, hf=hf)


def test_a_good_submission_is_assembled_and_attested(tmp_path):
    sub, api, hf = setup()
    prepared = run(tmp_path, make_job(sub), api, hf)
    root = prepared.submission
    assert (root / "agent.yaml").read_bytes() == sub.agent_yaml
    assert (root / "brain" / "policy.py").exists()
    assert sorted(p.name for p in (root / "weights").rglob("*") if p.is_file()) == ["config.json", "model.safetensors"]
    assert prepared.declared == sub.declared
    assert prepared.attestation == {
        "commit_sha": COMMIT,
        "manifest_hash": sub.manifest_hash,
        "bundle_sha256": sha256(sub.zip),
        "agent_yaml_sha256": sha256(sub.agent_yaml),
        "weights_digest": sub.bundle["weights_digest"],
    }
    assert not (tmp_path / "job" / "bundle.zip").exists(), "the archive is removed once extracted"
    assert hf.calls == ["resolve", "download"]


def test_a_retry_starts_from_a_clean_work_directory(tmp_path):
    """A crash can leave the previous attempt behind; that must not look like the miner's fault."""
    sub, api, hf = setup()
    stale = tmp_path / "job" / "submission"
    (stale / "brain").mkdir(parents=True)
    (stale / "brain" / "policy.py").write_text("stale")
    (stale / "leftover.txt").write_text("stale")
    prepared = run(tmp_path, make_job(sub), api, hf)
    assert not (prepared.submission / "leftover.txt").exists()
    assert (prepared.submission / "brain" / "policy.py").read_bytes() == sub.files["brain/policy.py"]


def test_an_unremovable_stale_directory_is_deferred(tmp_path, monkeypatch):
    import shutil

    sub, api, hf = setup()
    (tmp_path / "job" / "submission").mkdir(parents=True)
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)
    with pytest.raises(Deferred, match="not clean"):
        run(tmp_path, make_job(sub), api, hf)


def test_hf_housekeeping_files_are_removed_before_hashing(tmp_path):
    _, api, hf = setup()
    prepared = run(tmp_path, make_job(), api, hf)
    names = {p.name for p in (prepared.submission / "weights").rglob("*")}
    assert ".gitattributes" not in names and ".cache" not in names


def test_a_job_without_a_bundle_is_unavailable(tmp_path):
    _, api, hf = setup()
    raw = make_job()
    raw.pop("bundle")
    with pytest.raises(Unavailable, match="no bundle"):
        run(tmp_path, raw, api, hf)


def test_only_bundle_mode_brains_are_supported(tmp_path):
    _, api, hf = setup()
    raw = make_job()
    raw["brain"]["submission_mode"] = "code"
    with pytest.raises(Failed, match="not supported"):
        run(tmp_path, raw, api, hf)


@pytest.mark.parametrize("sha", ["main", "A" * 40, "a" * 39])
def test_a_commit_that_is_not_a_full_sha_fails(tmp_path, sha):
    _, api, hf = setup()
    with pytest.raises(Failed, match="40-character"):
        run(tmp_path, make_job(commit_sha=sha), api, hf)


def test_a_record_that_disagrees_with_the_signed_payload_is_deferred(tmp_path):
    sub, api, hf = setup()
    raw = make_job(sub, payload={"hf_repo": "someone/else"})
    with pytest.raises(Deferred, match="hf_repo"):
        run(tmp_path, raw, api, hf)
    raw = make_job(sub, payload={"bundle_sha256": "0" * 64})
    with pytest.raises(Deferred, match="bundle_sha256"):
        run(tmp_path, raw, api, hf)


def test_a_matching_signed_payload_is_accepted_whatever_the_case(tmp_path):
    sub, api, hf = setup()
    raw = make_job(sub, payload={"hf_repo": "alice/pi05", "commit_sha": COMMIT.upper(),
                                 "bundle_sha256": sha256(sub.zip).upper()})
    run(tmp_path, raw, api, hf)


def test_an_expired_bundle_link_is_deferred_not_failed(tmp_path):
    sub, _, hf = setup()
    with pytest.raises(Deferred) as exc:
        run(tmp_path, make_job(sub), FakeApi({}), hf)
    assert not isinstance(exc.value, (Failed, Unavailable)) and "SECRET" not in exc.value.reason


def test_a_bundle_with_the_wrong_hash_fails(tmp_path):
    sub, _, hf = setup()
    api = FakeApi({BUNDLE_URL: zip_bytes({**sub.files, "brain/policy.py": b"tampered"})})
    with pytest.raises(Failed, match="sha256 differs"):
        run(tmp_path, make_job(sub), api, hf)
    assert not (tmp_path / "job" / "bundle.zip").exists()


def test_a_bundle_that_breaks_the_rules_fails_and_leaves_nothing(tmp_path):
    sub = Submission()
    bad_zip = zip_bytes({**sub.files, "brain/model.pkl": b"x"})
    job = make_job(sub)
    job["bundle"] = {**job["bundle"], "sha256": sha256(bad_zip), "size_bytes": len(bad_zip)}
    with pytest.raises(Failed, match="compiled code"):
        run(tmp_path, job, FakeApi({BUNDLE_URL: bad_zip}), FakeHf(sub))
    assert not (tmp_path / "job" / "submission").exists()


def test_an_oversized_bundle_record_fails_without_downloading(tmp_path):
    sub, api, hf = setup()
    job = make_job(sub)
    job["bundle"]["size_bytes"] = 300 * 1024 * 1024
    with pytest.raises(Failed, match="limit"):
        run(tmp_path, job, api, hf)


def test_an_incomplete_bundle_record_is_deferred(tmp_path):
    sub, api, hf = setup()
    job = make_job(sub)
    job["bundle"]["weights_digest"] = ""
    with pytest.raises(Deferred, match="incomplete"):
        run(tmp_path, job, api, hf)


def test_agent_yaml_must_match_the_signed_hashes(tmp_path):
    sub, api, hf = setup()
    job = make_job(sub)
    job["bundle"]["agent_yaml_sha256"] = "0" * 64
    with pytest.raises(Failed, match="agent.yaml: sha256 differs"):
        run(tmp_path, job, api, hf)
    job = make_job(sub)
    job["bundle"]["weights_digest"] = "0" * 64
    with pytest.raises(Failed, match="signed weights_digest"):
        run(tmp_path, job, api, hf)


@pytest.mark.parametrize("error, outcome", [
    (type("RepositoryNotFoundError", (Exception,), {})("x"), Unavailable),
    (type("ConnectError", (Exception,), {})("x"), TransientFetch),
])
def test_hugging_face_errors_are_classified(tmp_path, error, outcome):
    sub = Submission()
    _, api, hf = setup(sub, error=real_hf.classify(error, "alice/pi05"))
    with pytest.raises(outcome):
        run(tmp_path, make_job(sub), api, hf)


def test_a_commit_listing_that_differs_from_agent_yaml_fails_before_downloading(tmp_path):
    sub = Submission()
    files = (real_hf.RepoFile("model.safetensors", "9" * 64, 10, True), real_hf.RepoFile("config.json", "x", 1, False))
    _, api, hf = setup(sub, snapshot=real_hf.Snapshot("alice/pi05", COMMIT, files))
    with pytest.raises(Failed, match="sha256 at the commit differs"):
        run(tmp_path, make_job(sub), api, hf)
    assert "download" not in hf.calls


def test_a_downloaded_file_that_differs_from_its_hash_fails_and_removes_weights(tmp_path):
    sub = Submission()
    tampered = Submission({"model.safetensors": b"other", "config.json": b'{"a": 1}'})
    _, api, hf = setup(sub)  # the listing comes from the signed submission...
    hf.extra = {"model.safetensors": tampered.weight_files["model.safetensors"]}  # ...but the bytes differ
    with pytest.raises(Failed, match="sha256 mismatch for weights/model.safetensors"):
        run(tmp_path, make_job(sub), api, hf)
    assert not (tmp_path / "job" / "submission" / "weights").exists()


def test_an_extra_hidden_file_in_the_download_fails(tmp_path):
    sub = Submission()
    _, api, hf = setup(sub, extra_files={".env": b"TOKEN=1"})
    with pytest.raises(Failed, match="hidden files"):
        run(tmp_path, make_job(sub), api, hf)


def test_an_extra_undeclared_file_in_the_download_fails(tmp_path):
    sub = Submission()
    _, api, hf = setup(sub, extra_files={"extra.bin": b"1"})
    with pytest.raises(Failed, match="no hash in agent.yaml"):
        run(tmp_path, make_job(sub), api, hf)


def test_the_miners_token_is_passed_explicitly_and_never_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "validators-own-token")
    seen = {}
    sub, api, hf = setup()
    original = hf.resolve

    def resolve(repo, sha, token):
        seen["token"] = token
        return original(repo, sha, token)

    hf.resolve = resolve
    run(tmp_path, make_job(sub), api, hf)
    assert seen["token"].startswith("hf_") and seen["token"] != "validators-own-token"


def test_an_invalid_miner_signature_fails_before_downloading(tmp_path):
    sub, api, hf = setup()
    bad_sig = "00" * 64
    with pytest.raises(Failed, match="invalid miner signature"):
        run(tmp_path, make_job(sub, signature=bad_sig), api, hf)
    assert hf.calls == []


def test_a_manifest_hash_mismatch_fails_before_downloading(tmp_path):
    sub, api, hf = setup()
    tampered_manifest = "f" * 64
    raw = make_job(sub, manifest_hash=tampered_manifest, payload={"manifest_hash": tampered_manifest})
    with pytest.raises(Failed, match="manifest_hash"):
        run(tmp_path, raw, api, hf)
    assert hf.calls == ["resolve"]
