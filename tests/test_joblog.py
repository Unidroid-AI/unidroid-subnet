# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The full per-job log that admins read: complete for every status, and never carrying a secret."""

import json
import logging
import threading

import pytest
from helpers import FakeApi, FakeDocker, FakeSigner, Submission, make_config, make_job
from test_evaluator import BUNDLE_URL, Rig
from test_validator import FakeChain, FakeRunner

from unidroid_subnet.engine.runtime import Result
from unidroid_subnet.engine.validator import Outbox, Outcome, Validator, work_dirs
from unidroid_subnet.errors import Failed, sanitize_log
from unidroid_subnet.joblog import SECTION_LIMIT, JobLog, clip


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return Rig(tmp_path, monkeypatch)


# ---------------------------------------------------------------- the log itself


def test_sanitize_log_keeps_lines_and_removes_secrets_paths_and_escape_codes():
    raw = (
        "\x1b[31mERROR\x1b[0m token hf_" + "a" * 30 + "\n"
        "GET https://files.example/b.zip?X-Sig=SECRET ok\n"
        "Authorization: Bearer abc.def\n"
        "path /srv/validator/work/jobs/x/file.py\r\n"
        "key s3cr3t-value\x00end"
    )
    out = sanitize_log(raw, secrets=["s3cr3t-value"], paths=["/srv/validator/work"])
    lines = out.split("\n")
    assert len(lines) == 5 and "ERROR token [redacted]" in lines[0]
    for leaked in ("hf_aaaa", "SECRET", "X-Sig", "abc.def", "/srv/validator", "s3cr3t-value", "\x1b", "\x00"):
        assert leaked not in out
    assert "<work>/jobs/x/file.py" in out


def test_clip_keeps_the_head_and_the_tail():
    text = "".join(f"{i:05d}\n" for i in range(5000))
    short = clip(text, 1000)
    assert len(short) < 1100 and short.startswith("00000\n") and short.rstrip().endswith("04999")
    assert "characters cut" in short
    assert clip("small", 1000) == "small"


def test_a_log_is_bounded_and_empty_output_is_still_recorded():
    jl = JobLog(limit=2000)
    jl.section("quiet", "")
    jl.section("loud", "x" * 100_000)
    out = jl.text()
    assert "(no output)" in out and len(out) <= 2000 + 60
    big = JobLog()
    big.section("loud", "y" * 500_000)
    assert len(big.text()) < SECTION_LIMIT + 400


def test_capture_records_only_the_job_thread_and_stops_afterwards():
    jl = JobLog()
    log = logging.getLogger("unidroid_subnet.test")
    log.setLevel(logging.DEBUG)

    def other():
        log.warning("from the weights loop")

    with jl.capture():
        log.warning("from the job")
        t = threading.Thread(target=other)
        t.start()
        t.join()
    log.warning("after the job")
    out = jl.text()
    assert "from the job" in out and "from the weights loop" not in out and "after the job" not in out


def test_secrets_learned_later_are_redacted_everywhere():
    jl = JobLog()
    jl.note("before the grant: tok-123")
    jl.add_secrets(["tok-123"])
    jl.section("output", "echo tok-123")
    assert "tok-123" not in jl.text()


# ---------------------------------------------------------------- through a real job


def test_a_scored_job_carries_the_whole_story(rig):
    rig.docker.logs_text = "brain: model loaded\nbrain: served 10 episodes\n"
    rig.docker.sandbox = lambda args: Result(0, "episode 1 ok\nepisode 2 ok\n", "warn: slow GPU\n") \
        if rig.docker.write_result(args) else None
    outcome = rig.runner.run(rig.job())
    assert outcome.status == "scored"
    log = outcome.log
    for expected in (
        "job 7:", "pins:", "stage: brain-comm check", "--- brain-comm check (exit 0) ---", "stage: start the brain",
        "the brain container started", "--- sandbox output (exit 0) ---", "episode 2 ok", "warn: slow GPU",
        "--- brain container logs ---", "brain: served 10 episodes", "wrote evaluation_result.json",
        "scored 0.5",
    ):
        assert expected in log, expected


def test_a_failed_job_log_has_the_brain_output_that_the_short_error_leaves_out(rig):
    rig.docker.check = Result(1, json.dumps({"ok": False, "errors": ["bad horizon"]}), "Traceback...\n  line 3\n")
    rig.docker.logs_text = "brain stderr: no module named torch\n"
    outcome = rig.runner.run(rig.job())
    assert outcome.status == "failed" and "bad horizon" in outcome.error
    assert "Traceback...\n  line 3" in outcome.log
    assert "brain stderr: no module named torch" in outcome.log  # the container logs are read before removal
    assert "failed: brain-comm check failed: bad horizon" in outcome.log
    assert rig.leftovers() == []


def test_a_sandbox_that_ends_without_a_result_still_logs_its_output(rig):
    rig.docker.sandbox = lambda args: Result(137, "loading scene\n", "Killed\n")
    outcome = rig.runner.run(rig.job())
    assert outcome.status == "failed" and "evaluation_failed" in outcome.error
    assert "loading scene" in outcome.log and "Killed" in outcome.log and "(exit 137)" in outcome.log


def test_the_log_never_holds_a_token_link_or_host_path(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    job = rig.job()
    rig.docker.logs_text = f"brain saw {job.hf_token} and {BUNDLE_URL} under {rig.work}/jobs/x\n"
    rig.docker.sandbox = lambda args: (rig.docker.write_result(args),
                                       Result(0, f"auth {job.hf_token} hf_{'q' * 30}\n", ""))[1]
    outcome = rig.runner.run(job)
    assert outcome.status == "scored"
    for secret in (job.hf_token, "SECRET", "X-Sig", str(rig.work), "hf_qqqq"):
        assert secret not in outcome.log
    assert "<work>" in outcome.log and "[redacted]" in outcome.log


def test_a_failure_while_fetching_the_submission_is_logged(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)

    def resolve(repo, sha, token):
        raise Failed("the commit does not exist")

    rig.hf.resolve = resolve
    outcome = rig.runner.run(rig.job())
    assert outcome.status == "failed"
    assert "stage: download and verify the submission" in outcome.log
    assert "failed: the commit does not exist" in outcome.log


# ---------------------------------------------------------------- posting


class Poster:
    def __init__(self, tmp_path, *outcomes):
        self.cfg = make_config(tmp_path / "work")
        work_dirs(self.cfg)
        self.api = FakeApi()
        self.api.jobs_response = [make_job(Submission())]
        self.outbox = Outbox(self.cfg.runtime.work_dir / "outbox")
        self.validator = Validator(self.cfg, self.api, FakeSigner(), FakeChain(), FakeRunner(*outcomes),
                                   FakeDocker(), self.outbox, clock=lambda: 1_800_000_000.0,
                                   monotonic=lambda: 1_800_000_000.0)


@pytest.mark.parametrize("status, extra", [
    ("scored", {"score": 0.5, "results": {"schema_version": 1, "score": 0.5, "metrics": {}},
                "results_sha256": "ab" * 32}),
    ("failed", {"error": "bad horizon"}),
    ("unavailable", {"error": "could not download"}),
])
def test_the_log_is_posted_for_every_status(tmp_path, status, extra):
    poster = Poster(tmp_path, Outcome(7, "pi05-tabletop-s1", "private", status, log=f"full log of a {status} job", **extra))
    poster.validator.poll_once()
    [post] = poster.api.posted
    assert post["log"] == f"full log of a {status} job"


def test_no_log_means_the_field_is_left_out(tmp_path):
    poster = Poster(tmp_path, Outcome(7, "c", "private", "failed", error="x"))
    poster.validator.poll_once()
    assert "log" not in poster.api.posted[0]


def test_the_log_survives_the_outbox_until_the_platform_takes_it(tmp_path):
    from unidroid_subnet.clients.api import ApiError

    poster = Poster(tmp_path, Outcome(7, "c", "private", "failed", error="x", log="line 1\nline 2"))
    poster.api.post_error = ApiError(503, "down")
    poster.validator.poll_once()
    [held] = poster.outbox.pending()
    assert held.log == "line 1\nline 2"
    poster.api.post_error = None
    poster.validator.flush_outbox()
    assert poster.api.posted[0]["log"] == "line 1\nline 2" and poster.outbox.pending() == []


def test_an_old_outbox_file_without_a_log_still_loads(tmp_path):
    outbox = Outbox(tmp_path / "outbox")
    outbox.save(Outcome(7, "c", "private", "failed", error="x"))
    path = next((tmp_path / "outbox").glob("*.json"))
    data = json.loads(path.read_text())
    data.pop("log")
    path.write_text(json.dumps(data))
    assert outbox.pending()[0].log is None
