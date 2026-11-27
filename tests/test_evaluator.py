# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import json

import pytest
from helpers import (
    HEX_B,
    HEX_C,
    IMAGE,
    SANDBOX_IMAGE,
    FakeApi,
    FakeClock,
    FakeDocker,
    FakeHf,
    Submission,
    make_config,
    make_job,
    mount_source,
)

from unidroid_subnet.clients.api import parse_job
from unidroid_subnet.engine import submission as real_hf
from unidroid_subnet.engine import validator as evaluator_module
from unidroid_subnet.engine.runtime import PROTOCOL_LABEL, BrainRuntime, DockerError, PathMap, Result
from unidroid_subnet.engine.validator import JobRunner, Outcome, results_digest
from unidroid_subnet.errors import Deferred, Failed

BUNDLE_URL = "https://files.example/bundle.zip?X-Sig=SECRET"


class FakeRepos:
    def __init__(self, base):
        self.dirs = [base / n for n in ("task", HEX_C)]
        for d in self.dirs:
            d.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def for_job(self, task, evaluator):
        self.calls += 1
        self.last = (task, evaluator)
        return tuple(self.dirs)


class Rig:
    def __init__(self, tmp_path, monkeypatch, *, sub=None, **sections):
        monkeypatch.setattr(BrainRuntime, "_is_socket", staticmethod(lambda path: path.is_file()))
        self.sub = sub or Submission()
        self.work = tmp_path / "work"
        self.cfg = make_config(self.work, **sections)
        self.api = FakeApi({BUNDLE_URL: self.sub.zip})
        self.hf = FakeHf(self.sub)
        self.docker = FakeDocker()
        clock = FakeClock()
        self.runtime = BrainRuntime(self.docker, self.cfg, PathMap(self.work, None), sleep=clock.sleep, clock=clock)
        # As in production, the pinned checkouts and the benchmark live under work_dir/cache.
        self.repos = FakeRepos(self.work / "cache" / "repos")
        self.bench_dir = self.work / "cache" / "bench"
        self.bench_dir.mkdir(parents=True)
        self.benchmark_calls = []
        monkeypatch.setattr(evaluator_module, "ensure_benchmark",
                            lambda api, ref, cache: self.benchmark_calls.append(ref.benchmark_id) or self.bench_dir)
        self.runner = JobRunner(self.cfg, self.api, self.runtime, self.repos, hf=self.hf)

    def job(self, **overrides):
        return parse_job(make_job(self.sub, **overrides))

    def leftovers(self):
        return list(self.cfg.jobs_dir.iterdir()) if self.cfg.jobs_dir.exists() else []


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return Rig(tmp_path, monkeypatch)


def test_a_good_job_is_scored_with_results_that_agree_with_the_signed_score(rig):
    outcome = rig.runner.run(rig.job())
    assert (outcome.status, outcome.score, outcome.error) == ("scored", 0.5, None)
    assert outcome.results["score"] == outcome.score == 0.5
    assert outcome.results["metrics"] == {"success_rate": 0.5, "episodes": 10}
    assert outcome.results["evaluator"] == {"name": "isaac-eval", "version": HEX_C[:12]}
    assert outcome.results["attestation"]["commit_sha"] == rig.job().commit_sha
    assert outcome.results_sha256 == results_digest(outcome.results)
    assert (outcome.submission_id, outcome.challenge_id, outcome.phase) == (7, "pi05-tabletop-s1", "private")


def test_the_job_directory_is_always_removed(rig):
    rig.runner.run(rig.job())
    assert rig.leftovers() == []


# ---- a queue entry has no secrets: they come from one fetch, made just before the download


def queued(rig, **overrides):
    """The job as the queue lists it, and the platform ready to hand out its secrets."""
    raw = make_job(rig.sub, **overrides)
    rig.api.jobs_response = [raw]
    return parse_job(rig.api.queue(5)[0])


def test_a_queue_entry_is_fetched_once_and_then_evaluated(rig):
    job = queued(rig)
    assert job.hf_token is None and job.bundle.url == ""
    outcome = rig.runner.run(job)
    assert outcome.status == "scored"
    assert rig.api.fetch_calls == [7]


def test_a_job_that_already_has_its_secrets_is_not_fetched_again(rig):
    rig.runner.run(rig.job())
    assert rig.api.fetch_calls == []


def test_the_fetch_comes_after_the_cheap_checks(rig):
    with pytest.raises(Deferred):
        rig.runner.run(queued(rig, eval_config="runtime: direct\n"))
    assert rig.api.fetch_calls == [], "a validator that is not ready asks for no secret"


@pytest.mark.parametrize("status, wait", [(404, 300), (409, 300), (429, 600)])
def test_a_refused_fetch_defers_the_job_with_the_right_wait(rig, status, wait):
    from unidroid_subnet.clients.api import ApiError

    rig.api.fetch_error = ApiError(status, "no")
    with pytest.raises(Deferred) as exc:
        rig.runner.run(queued(rig))
    assert exc.value.retry_after_s == wait
    assert rig.hf.calls == [] and rig.leftovers() == []


def test_a_fetched_bundle_that_differs_from_the_queue_is_deferred(rig):
    job = queued(rig)
    rig.api.jobs_response[0]["bundle"] = {**rig.api.jobs_response[0]["bundle"], "sha256": "9" * 64}
    with pytest.raises(Deferred, match="sha256"):
        rig.runner.run(job)
    assert rig.hf.calls == []


def test_only_the_benchmark_the_eval_config_names_is_downloaded(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    raw = make_job(rig.sub)
    raw["benchmarks"] = [{"benchmark_id": "other-bench", "sha256": "1" * 64, "size_bytes": 1, "source": "hosted"},
                         *raw["benchmarks"]]
    rig.runner.run(parse_job(raw))
    assert rig.benchmark_calls == ["franka-tabletop-v13"]


def test_a_benchmark_missing_from_the_job_is_deferred(rig):
    job = rig.job(benchmarks=[])
    with pytest.raises(Deferred, match="not among the job's benchmarks"):
        rig.runner.run(job)
    assert rig.hf.calls == []


# ---- a validator that is not ready never touches the miner's files or token


@pytest.mark.parametrize("override, fragment", [
    ({"eval_config": "runtime: direct\n"}, "runtime: brain"),
])
def test_validator_side_problems_are_deferred_before_any_download(rig, override, fragment):
    with pytest.raises(Deferred, match=fragment):
        rig.runner.run(rig.job(**override))
    assert rig.hf.calls == [] and rig.docker.calls == []
    assert rig.leftovers() == []


def test_a_brain_image_that_is_not_a_digest_is_deferred_before_any_download(rig):
    job = rig.job(brain={**make_job()["brain"], "image": "ghcr.io/unidroid-ai/brain:latest"})
    with pytest.raises(Deferred, match="not pinned by digest"):
        rig.runner.run(job)
    assert rig.hf.calls == []


def test_too_little_disk_is_deferred_for_a_while(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, runtime={"min_free_gb": 10 ** 9})
    with pytest.raises(Deferred, match="GB free") as exc:
        rig.runner.run(rig.job())
    assert exc.value.retry_after_s == 600 and rig.hf.calls == []


# ---- the miner's problems are posted, with a safe reason


def test_a_hash_mismatch_is_posted_as_failed(rig):
    rig.api.downloads = {BUNDLE_URL: rig.sub.zip + b"tampered"}
    outcome = rig.runner.run(rig.job())
    assert outcome.status == "failed" and "sha256 differs" in outcome.error
    assert outcome.score is None and outcome.results is None and outcome.results_sha256 is None
    assert rig.leftovers() == []


def test_an_unavailable_model_is_posted_as_unavailable(tmp_path, monkeypatch):
    sub = Submission()
    rig = Rig(tmp_path, monkeypatch, sub=sub)
    rig.hf.error = real_hf.classify(type("RepositoryNotFoundError", (Exception,), {})("x"), "alice/pi05")
    outcome = rig.runner.run(rig.job())
    assert outcome.status == "unavailable" and rig.docker.calls == []


def test_a_brain_comm_check_refusal_is_posted_as_failed_with_its_reasons(rig):
    rig.docker.check = Result(1, json.dumps({"ok": False, "errors": ["bad horizon"]}), "")
    outcome = rig.runner.run(rig.job())
    assert outcome.status == "failed" and "bad horizon" in outcome.error
    assert rig.leftovers() == []


def test_a_bad_evaluation_result_is_posted_as_failed(rig):
    def sandbox(args):
        (mount_source(args, "/out") / "evaluation_result.json").write_text(json.dumps({"score": 7}))
        return Result(0, "", "")

    rig.docker.sandbox = sandbox
    outcome = rig.runner.run(rig.job())
    assert outcome.status == "failed" and "evaluation_failed" in outcome.error


def test_secrets_and_paths_never_reach_the_posted_error(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    job = rig.job()

    def resolve(repo, sha, token):
        raise Failed(f"boom {token} {job.bundle.url} at {rig.work}/jobs/x and hf_{'z' * 30}")

    rig.hf.resolve = resolve
    outcome = rig.runner.run(job)
    assert outcome.status == "failed"
    for secret in (job.hf_token, "SECRET", "X-Sig", str(rig.work), "hf_zzzz"):
        assert secret not in outcome.error
    assert "<work>" in outcome.error


# ---- the validator's problems are never posted


def test_docker_trouble_is_deferred_and_cleans_up(rig):
    rig.docker.check = Result(125, "", "daemon error")
    with pytest.raises(Deferred):
        rig.runner.run(rig.job())
    assert rig.leftovers() == []
    brain, sandbox = sorted(set(rig.docker.removed))
    assert brain.startswith("unidroid-brain-7-") and sandbox.startswith("unidroid-sandbox-7-")
    assert brain.removeprefix("unidroid-brain-") == sandbox.removeprefix("unidroid-sandbox-")


def test_a_sandbox_that_cannot_start_is_deferred(rig):
    def sandbox(args):
        (mount_source(args, "/out") / "sandbox_status.json").write_text(json.dumps({"stage": "gpu", "code": 9}))
        return Result(9, "", "")

    rig.docker.sandbox = sandbox
    with pytest.raises(Deferred, match="gpu"):
        rig.runner.run(rig.job())
    assert rig.leftovers() == []


def test_the_eval_commit_is_the_evaluator_version(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    assert rig.runner.run(rig.job()).results["evaluator"]["version"] == HEX_C[:12]
    # The commits that were checked out are the ones the job (that is, the challenge) pins.
    assert rig.repos.last == (("https://github.com/unidroid-ai/task-franka-tabletop", HEX_B),
                              ("https://github.com/unidroid-ai/isaac-eval", HEX_C))


def test_the_sandbox_that_runs_is_the_challenges_image(rig):
    other = "ghcr.io/unidroid-ai/sandbox-mujoco@sha256:" + "7" * 64
    rig.docker.present = False
    assert rig.runner.run(rig.job(sandbox_image=other)).status == "scored"
    assert ["pull", other] in rig.docker.calls
    assert rig.docker.calls[-1][-1] == other  # the last container started is the sandbox, in that image


@pytest.mark.parametrize("missing", ["task_commit", "eval_commit", "sandbox_image"])
def test_a_challenge_without_a_pin_is_deferred_and_runs_nothing(rig, missing):
    with pytest.raises(Deferred, match=f"no {missing}"):
        rig.runner.run(rig.job(**{missing: ""}))
    assert rig.repos.calls == 0 and rig.docker.calls == [] and rig.benchmark_calls == []


@pytest.mark.parametrize("field", ["task_commit", "eval_commit"])
@pytest.mark.parametrize("value", ["main", "v1.0.0", "abc123", "A" * 40])
def test_a_branch_tag_or_short_sha_is_not_a_pin_and_is_deferred(rig, field, value):
    with pytest.raises(Deferred, match=f"{field}.*40-character"):
        rig.runner.run(rig.job(**{field: value}))
    assert rig.repos.calls == 0


def test_a_repository_the_operator_does_not_allow_is_deferred(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, repos={"allowed_orgs": ["unidroid-ai"]})
    assert rig.runner.run(rig.job()).status == "scored"
    with pytest.raises(Deferred, match="eval_repo.*allowed_orgs"):
        rig.runner.run(rig.job(eval_repo="https://github.com/evil/isaac-eval"))
    with pytest.raises(Deferred, match="task_repo"):
        rig.runner.run(rig.job(task_repo="https://gitlab.com/a/b"))


@pytest.mark.parametrize("image", ["ghcr.io/unidroid-ai/sandbox-isaaclab:latest",
                                   "ghcr.io/evil/sandbox-isaaclab@sha256:" + "a" * 64])
def test_a_sandbox_image_the_operator_does_not_allow_is_deferred_and_never_pulled(rig, image):
    with pytest.raises(Deferred, match=r"sandbox\.image_pattern"):
        rig.runner.run(rig.job(sandbox_image=image))
    assert not [c for c in rig.docker.calls if c and c[0] == "pull"]
    assert rig.leftovers() == []


def test_a_brain_comm_is_never_checked_out_or_mounted(rig):
    rig.runner.run(rig.job())
    assert len(rig.repos.last) == 2
    sandbox = rig.docker.calls[-1]
    assert not any("brain-comm" in arg and ":/src/" in arg for arg in sandbox)


def test_matching_protocol_labels_let_the_job_run(rig):
    rig.docker.labels = {SANDBOX_IMAGE: {PROTOCOL_LABEL: "2.1"}, IMAGE: {PROTOCOL_LABEL: "2.1"}}
    assert rig.runner.run(rig.job()).status == "scored"


def test_a_sandbox_and_a_brain_with_different_protocols_are_deferred_and_run_nothing(rig):
    rig.docker.labels = {SANDBOX_IMAGE: {PROTOCOL_LABEL: "2.0"}, IMAGE: {PROTOCOL_LABEL: "1.0"}}
    with pytest.raises(Deferred, match=r"sandbox image speaks brain-comm protocol 2\.0 and the brain image 1\.0"):
        rig.runner.run(rig.job())
    assert not [c for c in rig.docker.calls if "-d" in c or "check" in c]
    assert rig.leftovers() == []


@pytest.mark.parametrize("which", [SANDBOX_IMAGE, IMAGE])
def test_an_image_without_the_protocol_label_is_deferred(rig, which):
    rig.docker.labels = {which: {}}
    with pytest.raises(Deferred, match="no ai.unidroid.brain-comm.protocol label"):
        rig.runner.run(rig.job())
    assert rig.leftovers() == []


def test_images_that_cannot_be_inspected_are_deferred(rig):
    rig.docker.labels_error = DockerError("docker could not inspect")
    with pytest.raises(Deferred, match="could not inspect"):
        rig.runner.run(rig.job())


def test_the_brain_image_given_to_docker_is_the_jobs_pinned_digest(rig):
    rig.runner.run(rig.job())
    assert any(IMAGE in call for call in rig.docker.calls)


# ---- Outcome


def test_outcome_json_round_trips():
    outcome = Outcome(7, "c", "private", "scored", 0.5, {"score": 0.5}, "ab" * 32, None)
    assert Outcome.from_json(json.loads(json.dumps(outcome.to_json()))) == outcome
    failed = Outcome(8, "c", "public", "failed", error="why")
    assert Outcome.from_json(failed.to_json()) == failed


def test_outcome_json_holds_no_secrets():
    text = json.dumps(Outcome(7, "c", "private", "failed", error="why").to_json())
    assert "token" not in text and "url" not in text
