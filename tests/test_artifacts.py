# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The sandbox's output files: collected, sanitized and capped, posted with a signed digest, kept in the outbox."""

import json
import os

import pytest
from helpers import FakeApi, Submission, make_job, mount_source
from test_evaluator import Rig as EvalRig
from test_validator import Rig as ValidatorRig

from unidroid_subnet import artifacts, protocol
from unidroid_subnet.clients.api import ApiError
from unidroid_subnet.engine.runtime import Result
from unidroid_subnet.models import Outcome
from unidroid_subnet.storage.outbox import Outbox

SUMMARY = "Evaluation Summary\nFinal Score: 0.5000\n"


def put(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- collecting


def test_files_of_out_and_out_eval_are_collected_by_name(tmp_path):
    put(tmp_path, "evaluation_result.json", '{"score": 0.5}')
    put(tmp_path, "sandbox_status.json", '{"stage": "eval"}')
    put(tmp_path, "eval/results.json", '{"report": {}}')
    put(tmp_path, "eval/summary.txt", SUMMARY)
    put(tmp_path, "eval/config.yaml", "a: 1\n")
    put(tmp_path, "eval/evaluation_result.json", '{"score": 0.1}')  # the one in out/ wins
    noted = []
    files = artifacts.collect(tmp_path, note=noted.append)
    assert files == {"config.yaml": "a: 1\n", "evaluation_result.json": '{"score": 0.5}',
                     "results.json": '{"report": {}}', "sandbox_status.json": '{"stage": "eval"}',
                     "summary.txt": SUMMARY}
    assert list(files) == sorted(files) and noted and noted[-1].startswith("artifacts: ")


def test_no_output_means_none(tmp_path):
    assert artifacts.collect(tmp_path) is None
    assert artifacts.collect(tmp_path / "missing") is None


def test_secrets_and_work_paths_are_removed_from_every_file(tmp_path):
    put(tmp_path, "eval/results.json", '{"path": "/srv/work/jobs/7/x", "token": "TOP-SECRET-1"}')
    put(tmp_path, "eval/summary.txt", "token TOP-SECRET-1 at /srv/work/jobs/7\n\x1b[31mred\x1b[0m\r\n")
    files = artifacts.collect(tmp_path, secrets=["TOP-SECRET-1"], paths=["/srv/work"])
    assert "TOP-SECRET-1" not in files["results.json"] and "/srv/work" not in files["results.json"]
    assert "TOP-SECRET-1" not in files["summary.txt"]
    assert "<work>" in files["summary.txt"] and "\x1b" not in files["summary.txt"] and "\r" not in files["summary.txt"]
    json.loads(files["results.json"])  # still valid JSON


def test_files_that_are_not_plain_utf8_text_are_skipped(tmp_path):
    put(tmp_path, "summary.txt", SUMMARY)
    (tmp_path / "weights.bin").write_bytes(b"\xff\xfe\x00\x01")
    (tmp_path / "bad name.txt").write_text("x")  # not a name the platform accepts
    (tmp_path / ".hidden").write_text("x")
    (tmp_path / "subdir").mkdir()
    noted = []
    assert artifacts.collect(tmp_path, note=noted.append) == {"summary.txt": SUMMARY}
    assert any("weights.bin skipped: not UTF-8" in n for n in noted)


def test_links_are_never_followed(tmp_path):
    outside = tmp_path / "host"
    outside.mkdir()
    put(outside, "passwd", "root:x:0:0\n")
    out = tmp_path / "out"
    out.mkdir()
    put(out, "summary.txt", SUMMARY)
    try:
        os.symlink(outside / "passwd", out / "results.json")
        os.symlink(outside, out / "eval", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    assert artifacts.collect(out) == {"summary.txt": SUMMARY}


def test_the_summary_is_cut_at_its_limit_on_a_character_boundary(tmp_path):
    put(tmp_path, "summary.txt", "é" * (artifacts.MAX_SUMMARY_BYTES))  # twice the limit in bytes
    files = artifacts.collect(tmp_path)
    assert len(files["summary.txt"].encode()) <= artifacts.MAX_SUMMARY_BYTES
    assert files["summary.txt"].endswith("[truncated]\n")


def test_a_file_over_its_limit_is_skipped_and_the_largest_go_first_past_the_total(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "MAX_FILE_BYTES", 100)
    monkeypatch.setattr(artifacts, "MAX_TOTAL_BYTES", 150)
    put(tmp_path, "huge.json", "x" * 101)
    put(tmp_path, "a.json", "a" * 90)
    put(tmp_path, "b.json", "b" * 50)
    put(tmp_path, "summary.txt", "s" * 40)
    noted = []
    files = artifacts.collect(tmp_path, note=noted.append)
    assert set(files) == {"b.json", "summary.txt"}  # huge skipped, then a (the largest) dropped for the total
    assert any("huge.json skipped" in n for n in noted) and any("a.json dropped" in n for n in noted)


def test_the_summary_is_never_dropped_for_size(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "MAX_TOTAL_BYTES", 10)
    put(tmp_path, "summary.txt", "s" * 40)
    put(tmp_path, "results.json", "r" * 5)
    assert artifacts.collect(tmp_path) == {"summary.txt": "s" * 40}


def test_too_many_files_drop_the_largest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "MAX_FILES", 2)
    put(tmp_path, "summary.txt", "s")
    put(tmp_path, "big.json", "b" * 30)
    put(tmp_path, "mid.json", "m" * 20)
    put(tmp_path, "small.json", "x")
    assert set(artifacts.collect(tmp_path)) == {"summary.txt", "small.json"}


def test_collecting_never_raises(tmp_path, monkeypatch):
    put(tmp_path, "summary.txt", SUMMARY)
    monkeypatch.setattr(artifacts, "sanitize_log", lambda *a, **k: 1 / 0)
    noted = []
    assert artifacts.collect(tmp_path, note=noted.append) is None
    assert noted == ["could not collect the output files: ZeroDivisionError"]


# ---------------------------------------------------------------- a job's files


def sandbox_writing(files, *, result=True):
    def sandbox(args):
        out = mount_source(args, "/out")
        for name, text in files.items():
            put(out, name, text)
        if result:
            put(out, "evaluation_result.json", json.dumps({"score": 0.5, "metadata": {"success_rate": 0.5}}))
        return Result(0, "", "")

    return sandbox


def test_a_scored_job_carries_the_sandbox_files(tmp_path, monkeypatch):
    rig = EvalRig(tmp_path, monkeypatch)
    rig.docker.sandbox = sandbox_writing({"eval/summary.txt": SUMMARY, "eval/results.json": '{"report": 1}',
                                          "sandbox_status.json": '{"stage": "eval", "code": 0}'})
    outcome = rig.runner.run(rig.job())
    assert outcome.status == "scored"
    assert outcome.artifacts["summary.txt"] == SUMMARY and outcome.artifacts["results.json"] == '{"report": 1}'
    assert set(outcome.artifacts) == {"summary.txt", "results.json", "sandbox_status.json", "evaluation_result.json"}
    assert "artifacts: " in outcome.log  # the job log says what was collected
    assert rig.leftovers() == []


def test_a_failed_job_keeps_what_the_sandbox_left(tmp_path, monkeypatch):
    rig = EvalRig(tmp_path, monkeypatch)

    def sandbox(args):
        out = mount_source(args, "/out")
        put(out, "evaluation_result.json", json.dumps({"score": 7}))  # outside [0, 1]: the job fails
        put(out, "eval/summary.txt", "Status: FAILED\n")
        return Result(0, "", "")

    rig.docker.sandbox = sandbox
    outcome = rig.runner.run(rig.job())
    assert outcome.status == "failed" and outcome.results is None
    assert outcome.artifacts["summary.txt"] == "Status: FAILED\n" and "evaluation_result.json" in outcome.artifacts
    assert rig.leftovers() == []


def test_a_job_that_wrote_nothing_has_no_files(tmp_path, monkeypatch):
    rig = EvalRig(tmp_path, monkeypatch)
    outcome = rig.runner.run(rig.job())  # the default fake sandbox writes only evaluation_result.json
    assert set(outcome.artifacts) == {"evaluation_result.json"}
    rig.docker.check = Result(1, json.dumps({"ok": False, "errors": ["bad"]}), "")
    failed = rig.runner.run(rig.job())
    assert failed.status == "failed" and failed.artifacts is None  # the sandbox never ran


def test_a_secret_in_a_file_never_reaches_the_outcome(tmp_path, monkeypatch):
    rig = EvalRig(tmp_path, monkeypatch)
    job = rig.job()
    rig.docker.sandbox = sandbox_writing({"eval/summary.txt": f"token {job.hf_token} in {rig.work}/jobs/x\n"})
    outcome = rig.runner.run(job)
    assert job.hf_token not in outcome.artifacts["summary.txt"] and str(rig.work) not in outcome.artifacts["summary.txt"]


# ---------------------------------------------------------------- the outbox


def test_files_survive_the_outbox(tmp_path):
    box = Outbox(tmp_path)
    outcome = Outcome(7, "c", "private", "scored", 0.5, {"schema_version": 1, "score": 0.5}, "ab" * 32,
                      artifacts={"summary.txt": SUMMARY, "results.json": "{}"})
    box.save(outcome)
    [back] = box.pending()
    assert back.artifacts == outcome.artifacts and back.to_json() == outcome.to_json()


def test_an_outbox_entry_from_before_this_feature_still_loads(tmp_path):
    box = Outbox(tmp_path)
    old = Outcome(7, "c", "public", "failed", error="x").to_json()
    del old["artifacts"]
    (tmp_path / "7-public.json").write_text(json.dumps(old))
    [back] = box.pending()
    assert back.artifacts is None and back.status == "failed"


# ---------------------------------------------------------------- posting

FILES = {"summary.txt": SUMMARY, "results.json": '{"report": 1}'}


def scored_with(files):
    return Outcome(7, "pi05-tabletop-s1", "private", "scored", 0.5, {"schema_version": 1, "score": 0.5, "metrics": {}},
                   "ab" * 32, artifacts=files)


def test_the_files_are_posted_with_a_signed_digest(tmp_path):
    rig = ValidatorRig(tmp_path, scored_with(FILES))
    rig.validator.poll_once()
    [post] = rig.posted()
    assert post["artifacts"] == FILES
    assert post["payload"]["artifacts_sha256"] == protocol.artifacts_sha256(FILES)
    assert protocol.canonical_json(post["payload"]) in rig.signer.signed  # the digest is inside the signature


def test_a_failed_result_posts_its_files_too(tmp_path):
    out = Outcome(7, "c", "private", "failed", error="bad", artifacts={"sandbox_status.json": "{}"})
    rig = ValidatorRig(tmp_path, out)
    rig.validator.poll_once()
    [post] = rig.posted()
    assert post["artifacts"] == {"sandbox_status.json": "{}"} and post["payload"]["status"] == "failed"
    assert post["payload"]["artifacts_sha256"] == protocol.artifacts_sha256({"sandbox_status.json": "{}"})


def test_no_files_means_no_digest_in_the_payload(tmp_path):
    rig = ValidatorRig(tmp_path, scored_with(None))
    rig.validator.poll_once()
    [post] = rig.posted()
    assert "artifacts" not in post and "artifacts_sha256" not in post["payload"]


def test_an_api_without_artifacts_support_posts_the_result_alone(tmp_path):
    class OldApi(FakeApi):
        def post_result(self, payload, signature, results, error, *, attestation=None, log=None):
            return super().post_result(payload, signature, results, error, attestation=attestation, log=log)

    rig = ValidatorRig(tmp_path, scored_with(FILES))
    rig.api = rig.validator.api = OldApi()
    rig.api.jobs_response = [make_job(Submission())]
    rig.validator.poll_once()
    [post] = rig.posted()
    assert "artifacts" not in post and "artifacts_sha256" not in post["payload"]


def test_a_platform_that_refuses_the_files_still_gets_the_result(tmp_path):
    rig = ValidatorRig(tmp_path, scored_with(FILES))
    real = rig.api.post_result
    calls = []

    def post_result(payload, signature, results, error, **kwargs):
        calls.append("artifacts" in kwargs)
        if "artifacts" in kwargs:
            raise ApiError(422, "artifacts has more than 32 files")
        return real(payload, signature, results, error, **kwargs)

    rig.api.post_result = post_result
    rig.validator.poll_once()
    assert calls == [True, False]
    [post] = rig.posted()
    assert post["payload"]["status"] == "scored" and "artifacts" not in post
    assert "artifacts_sha256" not in post["payload"]  # re-signed without the digest
    assert rig.outbox.pending() == []


def test_a_422_without_files_is_still_final(tmp_path):
    rig = ValidatorRig(tmp_path, scored_with(None))
    rig.api.post_error = ApiError(422, "no")
    rig.validator.poll_once()
    assert rig.posted() == [] and rig.outbox.pending() == []


def test_a_network_error_keeps_the_files_for_the_retry(tmp_path):
    rig = ValidatorRig(tmp_path, scored_with(FILES))
    rig.api.post_error = ApiError(0, "cannot reach")
    rig.validator.poll_once()
    assert len(rig.outbox.pending()) == 1
    rig.api.post_error = None
    rig.wall.now += 120
    rig.validator.poll_once()
    [post] = rig.posted()
    assert post["artifacts"] == FILES and post["payload"]["artifacts_sha256"] == protocol.artifacts_sha256(FILES)
