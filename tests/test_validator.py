# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import json
import logging
import threading

import pytest
from helpers import FakeApi, FakeDocker, FakeSigner, Submission, make_config, make_job

from unidroid_subnet.clients.api import ApiError
from unidroid_subnet.clients.chain import ChainError, RateLimited
from unidroid_subnet.engine import validator as validator_module
from unidroid_subnet.engine.runtime import DockerError
from unidroid_subnet.engine.validator import (
    BACKOFF_STEPS_S,
    Outbox,
    Outcome,
    StartupError,
    Validator,
    work_dirs,
)
from unidroid_subnet.errors import Deferred, TransientFetch

SCORED = Outcome(7, "pi05-tabletop-s1", "private", "scored", 0.5, {"schema_version": 1, "score": 0.5, "metrics": {}},
                 "ab" * 32)


class FakeRuntime:
    def __init__(self):
        self.removed = []

    def remove_tree(self, path):
        self.removed.append(path)


class FakeRunner:
    """Returns or raises what it is told to, per call."""

    def __init__(self, *script):
        self.script = list(script)
        self.jobs = []
        self.runtime = FakeRuntime()

    def run(self, job):
        self.jobs.append(job)
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, BaseException):
            raise step
        return step


class FakeChain:
    def __init__(self, uids=None):
        self.uids = uids if uids is not None else {"5Leader": 1, "5Podium": 2}
        self.set = []
        self.error = None

    def hotkey_uids(self):
        if self.error:
            raise self.error
        return dict(self.uids)

    def set_weights(self, vector):
        if self.error:
            raise self.error
        self.set.append(dict(vector))


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


class Rig:
    def __init__(self, tmp_path, *script, **sections):
        self.cfg = make_config(tmp_path / "work", **sections)
        work_dirs(self.cfg)
        self.api = FakeApi()
        self.signer = FakeSigner()
        self.chain = FakeChain()
        self.docker = FakeDocker()
        self.runner = FakeRunner(*(script or (SCORED,)))
        self.outbox = Outbox(self.cfg.runtime.work_dir / "outbox")
        self.wall = Clock()
        self.mono = Clock()
        self.validator = Validator(self.cfg, self.api, self.signer, self.chain, self.runner, self.docker, self.outbox,
                                   clock=self.wall, monotonic=self.mono)
        self.api.jobs_response = [make_job(Submission())]

    def posted(self):
        return self.api.posted


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


# ---------------------------------------------------------------- posting a scored job


def test_a_scored_job_is_signed_and_posted_with_its_results(rig):
    assert rig.validator.poll_once() is True
    [post] = rig.posted()
    payload = post["payload"]
    assert payload == {"type": "unidroid.result", "submission_id": 7, "challenge_id": "pi05-tabletop-s1",
                       "phase": "private", "validator_hotkey": rig.signer.ss58, "status": "scored", "score": 0.5,
                       "results_sha256": "ab" * 32, "timestamp": int(rig.wall.now)}
    assert post["results"] == SCORED.results and post["error"] is None
    assert post["signature"]
    assert rig.outbox.pending() == [], "an accepted result leaves nothing on disk"


def test_the_signature_covers_the_canonical_payload(rig):
    from unidroid_subnet import protocol

    rig.validator.poll_once()
    assert protocol.canonical_json(rig.posted()[0]["payload"]) in rig.signer.signed


def test_a_failed_job_posts_the_reason_and_no_results(rig):
    rig.runner = rig.validator.runner = FakeRunner(Outcome(7, "c", "private", "failed", error="bad horizon"))
    rig.validator.poll_once()
    [post] = rig.posted()
    assert post["payload"]["status"] == "failed" and post["payload"]["score"] is None
    assert post["payload"]["results_sha256"] is None
    assert post["results"] is None and post["error"] == "bad horizon"


def test_no_jobs_means_nothing_is_done(rig):
    rig.api.jobs_response = []
    assert rig.validator.poll_once() is False and rig.runner.jobs == [] and rig.posted() == []


def test_one_job_is_handled_per_poll(rig):
    rig.api.jobs_response = [{**make_job(Submission()), "submission_id": 1, "job_id": "1:private"},
                             {**make_job(Submission()), "submission_id": 2, "job_id": "2:private"}]
    rig.validator.poll_once()
    assert [j.submission_id for j in rig.runner.jobs] == [1]


def test_a_malformed_job_is_skipped_and_the_next_one_runs(rig):
    rig.api.jobs_response = [{"job_id": "x"}, make_job(Submission())]
    assert rig.validator.poll_once() is True and len(rig.runner.jobs) == 1


def test_an_unreachable_api_is_not_a_crash(rig):
    rig.api.queue = lambda limit: (_ for _ in ()).throw(ApiError(0, "cannot reach"))
    assert rig.validator.poll_once() is False


# ---------------------------------------------------------------- deferral and backoff


def test_a_deferred_job_posts_nothing_and_waits(rig):
    rig.runner.script = [Deferred("docker is down")]
    assert rig.validator.poll_once() is True
    assert rig.posted() == [] and rig.outbox.pending() == []
    assert rig.validator.poll_once() is False, "the job is not retried straight away"
    assert len(rig.runner.jobs) == 1


def test_the_backoff_grows_and_then_stays_at_the_last_step(rig):
    rig.runner.script = [Deferred("still down")]
    delays = []
    for _ in range(len(BACKOFF_STEPS_S) + 2):
        rig.validator.poll_once()
        delays.append(rig.validator._backoff["7:private"].until - rig.mono.now)
        rig.mono.now += delays[-1] + 1
    assert delays == [60, 120, 300, 300, 300, 300]


def test_a_job_is_retried_once_its_wait_is_over_and_a_success_clears_the_backoff(rig):
    rig.runner.script = [Deferred("down"), SCORED]
    rig.validator.poll_once()
    rig.mono.now += 61
    assert rig.validator.poll_once() is True
    assert len(rig.posted()) == 1 and "7:private" not in rig.validator._backoff


def test_a_deferred_job_is_retried_at_once_when_the_schedule_moves(rig):
    rig.runner.script = [Deferred("benchmark not available yet"), SCORED]
    rig.validator.poll_once()
    assert rig.validator.poll_once() is False, "still waiting: nothing changed on the platform"
    rig.api.jobs_response = [make_job(Submission(), deadline="2026-11-20T00:00:00Z")]  # an admin moved the phase end
    assert rig.validator.poll_once() is True
    assert len(rig.runner.jobs) == 2 and len(rig.posted()) == 1


@pytest.mark.parametrize("change", [{"task_commit": "d" * 40}, {"eval_config": "changed: true\n"}])
def test_a_deferred_job_is_retried_at_once_when_its_pins_or_eval_config_change(rig, change):
    rig.runner.script = [Deferred("down"), SCORED]
    rig.validator.poll_once()
    rig.api.jobs_response = [make_job(Submission(), **change)]
    assert rig.validator.poll_once() is True and len(rig.runner.jobs) == 2


def test_jobs_behind_a_long_backoff_are_still_found(rig):
    rig.cfg = rig.validator.cfg = make_config(rig.cfg.runtime.work_dir, polling={"jobs_limit": 1})
    seen = []
    rig.api.queue = lambda limit: seen.append(limit) or []
    rig.validator.poll_once()
    assert seen == [validator_module.QUEUE_FETCH_MIN], "more is read than jobs_limit, so waiting jobs cannot hide others"


def test_a_deferral_can_ask_for_its_own_delay(rig):
    rig.runner.script = [Deferred("disk full", retry_after_s=600)]
    rig.validator.poll_once()
    assert rig.validator._backoff["7:private"].until - rig.mono.now == 600


def test_another_job_runs_while_one_waits(rig):
    rig.api.jobs_response = [{**make_job(Submission()), "submission_id": 1, "job_id": "1:private"},
                             {**make_job(Submission()), "submission_id": 2, "job_id": "2:private"}]
    rig.runner.script = [Deferred("job 1 is not ready"), SCORED]
    rig.validator.poll_once()
    rig.validator.poll_once()
    assert [j.submission_id for j in rig.runner.jobs] == [1, 2]


def test_an_unexpected_error_defers_the_job_and_the_validator_lives_on(rig, caplog):
    rig.runner.script = [RuntimeError("bug")]
    with caplog.at_level(logging.ERROR):
        assert rig.validator.poll_once() is True
    assert rig.posted() == [] and "7:private" in rig.validator._backoff
    assert "crashed the runner" in caplog.text


# ---------------------------------------------------------------- Hugging Face outages


def test_an_unreachable_hugging_face_is_retried_then_becomes_unavailable(rig):
    rig.runner.script = [TransientFetch("HF down")]
    attempts = rig.cfg.runtime.fetch_attempts
    for attempt in range(1, attempts):
        assert rig.validator.poll_once() is True
        assert rig.posted() == [], f"attempt {attempt}: the miner is not blamed yet"
        rig.mono.now += 120.0 * attempt + 1
    rig.validator.poll_once()
    [post] = rig.posted()
    assert post["payload"]["status"] == "unavailable" and f"{attempts} tries" in post["error"]


def test_a_recovered_hugging_face_resets_the_count(rig):
    rig.runner.script = [TransientFetch("down"), SCORED]
    rig.validator.poll_once()
    rig.mono.now += 1000
    rig.validator.poll_once()
    assert rig.posted()[0]["payload"]["status"] == "scored" and "7:private" not in rig.validator._transient


# ---------------------------------------------------------------- when posting fails


def test_a_failed_post_keeps_the_outcome_and_never_repeats_the_evaluation(rig):
    rig.api.post_error = ApiError(500, "server error")
    rig.validator.poll_once()
    assert rig.posted() == [] and len(rig.outbox.pending()) == 1
    rig.api.post_error = None
    rig.wall.now += 120
    assert rig.validator.poll_once() is False, "the held job is not evaluated again"
    assert len(rig.runner.jobs) == 1
    [post] = rig.posted()
    assert post["payload"]["timestamp"] == int(rig.wall.now), "the retry is signed with a fresh timestamp"
    assert rig.outbox.pending() == []


def test_a_network_error_while_posting_is_retried_too(rig):
    rig.api.post_error = ApiError(0, "cannot reach")
    rig.validator.poll_once()
    assert len(rig.outbox.pending()) == 1


@pytest.mark.parametrize("status", [404, 409, 422])
def test_a_result_the_platform_decided_on_is_dropped(rig, status, caplog):
    rig.api.post_error = ApiError(status, "no")
    with caplog.at_level(logging.INFO):
        rig.validator.poll_once()
    assert rig.outbox.pending() == [] and rig.posted() == []


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503])
def test_other_errors_are_retried(rig, status):
    rig.api.post_error = ApiError(status, "later")
    rig.validator.poll_once()
    assert len(rig.outbox.pending()) == 1


def test_an_outbox_survives_a_restart(tmp_path):
    first = Rig(tmp_path)
    first.api.post_error = ApiError(500, "down")
    first.validator.poll_once()
    second = Rig(tmp_path)  # the same work directory, a new process
    second.api.jobs_response = []
    second.validator.poll_once()
    assert len(second.posted()) == 1 and second.outbox.pending() == []


def test_the_outbox_holds_no_token_or_link(rig):
    rig.api.post_error = ApiError(500, "down")
    rig.validator.poll_once()
    text = "".join(p.read_text() for p in rig.outbox.dir.glob("*.json"))
    assert "hf_" not in text and "X-Sig" not in text and json.loads(text)["status"] == "scored"


def test_an_unreadable_outbox_file_is_dropped(rig):
    (rig.outbox.dir / "9-private.json").write_text("{broken")
    assert rig.outbox.pending() == [] and not (rig.outbox.dir / "9-private.json").exists()


def test_the_outbox_is_keyed_by_submission_and_phase(rig):
    rig.outbox.save(SCORED)
    assert rig.outbox.holds(7, "private") and not rig.outbox.holds(7, "public") and not rig.outbox.holds(8, "private")
    rig.outbox.remove(SCORED)
    assert not rig.outbox.holds(7, "private")


# ---------------------------------------------------------------- startup


def test_startup_succeeds_on_the_right_subnet(rig):
    rig.validator.startup()


def test_startup_refuses_the_wrong_subnet(rig):
    rig.api.platform_response = {"netuid": 12}
    with pytest.raises(StartupError, match="wrong subnet"):
        rig.validator.startup()


def test_startup_reports_an_unreachable_platform(rig):
    rig.api.platform = lambda: (_ for _ in ()).throw(ApiError(0, "cannot reach"))
    with pytest.raises(StartupError, match="cannot read"):
        rig.validator.startup()


@pytest.mark.parametrize("status", [401, 403])
def test_startup_refuses_an_api_key_or_hotkey_the_platform_rejects(rig, status):
    rig.api.queue = lambda limit: (_ for _ in ()).throw(ApiError(status, "hotkey is not linked to this account"))
    with pytest.raises(StartupError, match="refused the API key or the hotkey"):
        rig.validator.startup()


def test_startup_reports_an_unreachable_queue(rig):
    rig.api.queue = lambda limit: (_ for _ in ()).throw(ApiError(0, "cannot reach"))
    with pytest.raises(StartupError, match="queue"):
        rig.validator.startup()


def test_startup_needs_docker(rig):
    rig.docker.info_error = DockerError("the Docker daemon is not reachable")
    with pytest.raises(StartupError, match="not reachable"):
        rig.validator.startup()


def test_startup_does_not_need_a_sandbox_image(rig):
    """Challenges name their own image; it is pulled when a job needs it, not at startup."""
    rig.docker.present = False
    rig.validator.startup()
    assert not [c for c in rig.docker.calls if c and c[0] == "pull"]


def test_startup_needs_git(rig, monkeypatch):
    monkeypatch.setattr(validator_module.shutil, "which", lambda name: None)
    with pytest.raises(StartupError, match="git"):
        rig.validator.startup()


def test_startup_removes_what_a_dead_validator_left(rig, monkeypatch):
    monkeypatch.setattr(validator_module.shutil, "which", lambda name: "/usr/bin/git")
    rig.docker.leftovers = ["unidroid-brain-1-aa", "unidroid-sandbox-1-aa", "other-container"]
    (rig.cfg.jobs_dir / "1-aa").mkdir()
    rig.validator.startup(clean=True)
    assert rig.docker.removed == ["unidroid-brain-1-aa", "unidroid-sandbox-1-aa"]
    assert [p.name for p in rig.runner.runtime.removed] == ["1-aa"]


def test_startup_removes_an_egress_proxy_and_network_a_dead_validator_left(rig, monkeypatch):
    monkeypatch.setattr(validator_module.shutil, "which", lambda name: "/usr/bin/git")
    rig.docker.leftovers = ["unidroid-egress-1-aa", "unidroid-egressnet-1-aa", "other-container"]
    rig.docker.leftover_networks = ["unidroid-egressnet-1-aa", "bridge"]
    rig.validator.startup(clean=True)
    assert rig.docker.removed == ["unidroid-egress-1-aa"]
    assert rig.docker.removed_networks == ["unidroid-egressnet-1-aa"]


def test_a_plain_startup_check_leaves_a_running_job_alone(rig, monkeypatch):
    monkeypatch.setattr(validator_module.shutil, "which", lambda name: "/usr/bin/git")
    rig.docker.leftovers = ["unidroid-brain-1-aa", "unidroid-sandbox-1-aa"]
    (rig.cfg.jobs_dir / "1-aa").mkdir()
    rig.validator.startup()
    assert rig.docker.removed == []
    assert rig.runner.runtime.removed == []
    assert (rig.cfg.jobs_dir / "1-aa").is_dir()


# ---------------------------------------------------------------- weights


def targets(**kw):
    return {"leader_share": 0.1, "leaders": [{"challenge_id": "c", "hotkey": "5Leader"}],
            "reward": {"challenge_id": "c", "podium": [{"place": 1, "hotkey": "5Podium", "share": 1.0,
                                                          "published": True}]}, **kw}


def test_weights_are_computed_from_the_targets_and_the_metagraph(rig):
    rig.api.targets_response = targets()
    vector = rig.validator.weights_once()
    assert vector == pytest.approx({1: 0.1, 2: 0.9}) and rig.chain.set == [vector]


def test_a_pinned_vault_gets_the_dataset_reserve_on_chain(rig, monkeypatch):
    from unidroid_subnet.clients import chain as chain_module

    monkeypatch.setitem(chain_module.VAULT_HOTKEYS, rig.cfg.network, "5Vault")
    rig.chain.uids["5Vault"] = 7
    rig.api.targets_response = targets()
    vector = rig.validator.weights_once()
    # reserve 0.6 to the vault; the challenge lane holds 0.4: leader 0.1 (absolute), podium pool 0.3
    assert vector == pytest.approx({7: 0.6, 1: 0.1, 2: 0.3}) and rig.chain.set == [vector]


def test_a_switched_off_lane_burns_the_reserve_on_chain(rig, monkeypatch):
    from unidroid_subnet.clients import chain as chain_module

    monkeypatch.setitem(chain_module.VAULT_HOTKEYS, rig.cfg.network, "5Vault")
    rig.chain.uids["5Vault"] = 7
    rig.api.targets_response = targets(dataset_lane_enabled=False)
    vector = rig.validator.weights_once()
    # reserve 0.6 burns (uid 0); the challenge lane holds 0.4: leader 0.1, podium pool 0.3
    assert vector == pytest.approx({0: 0.6, 1: 0.1, 2: 0.3}) and 7 not in vector
    rig.api.targets_response = targets(dataset_lane_enabled=True)
    assert rig.validator.weights_once() == pytest.approx({7: 0.6, 1: 0.1, 2: 0.3})


def test_the_dataset_reserve_is_the_one_the_platform_sends_with_no_clamp(rig, monkeypatch):
    from unidroid_subnet.clients import chain as chain_module

    monkeypatch.setitem(chain_module.VAULT_HOTKEYS, rig.cfg.network, "5Vault")
    rig.chain.uids["5Vault"] = 7
    rig.api.targets_response = targets(dataset_reserve=0.5)
    assert rig.validator.weights_once() == pytest.approx({7: 0.5, 1: 0.1, 2: 0.4})
    rig.api.targets_response = targets(dataset_reserve=0.8)  # no band in the validator: 0.8 is 0.8
    assert rig.validator.weights_once() == pytest.approx({7: 0.8, 1: 0.1, 2: 0.1})


def test_a_malformed_dataset_reserve_sets_nothing(rig):
    rig.api.targets_response = targets(dataset_reserve="0.5")
    with pytest.raises(ChainError, match="malformed"):
        rig.validator.weights_once()
    assert rig.chain.set == []


def test_nothing_to_reward_burns(rig):
    rig.api.targets_response = {}
    assert rig.validator.weights_once() == {0: 1.0}


def test_malformed_targets_set_nothing(rig):
    rig.api.targets_response = {"leader_share": 5}
    with pytest.raises(ChainError, match="malformed"):
        rig.validator.weights_once()
    assert rig.chain.set == []


def test_an_unreachable_targets_endpoint_sets_nothing(rig):
    rig.api.weight_targets = lambda: (_ for _ in ()).throw(ApiError(0, "down"))
    with pytest.raises(ChainError, match="cannot read weight targets"):
        rig.validator.weights_once()
    assert rig.chain.set == []


class StopAfter:
    """A stand-in for threading.Event that records the waits and stops after ``n`` of them."""

    def __init__(self, n):
        self.n, self.waits = n, []

    def is_set(self):
        return len(self.waits) >= self.n

    def wait(self, timeout=None):
        self.waits.append(timeout)
        return self.is_set()

    def set(self):
        self.n = 0


def test_the_weights_loop_checks_often_but_sets_weights_only_when_something_changed(rig):
    rig.api.targets_response = targets()
    rig.validator.stop = StopAfter(3)
    rig.validator.weights_loop()
    assert rig.validator.stop.waits == [validator_module.WEIGHTS_POLL_S] * 3
    assert len(rig.chain.set) == 1, "the targets never changed, so only the first read set weights"


def test_the_weights_loop_sets_weights_at_once_when_the_targets_change(rig):
    stop = rig.validator.stop = StopAfter(3)
    reads = iter([targets(server_time="2026-12-02T07:00:00Z"),
                  targets(server_time="2026-12-02T07:01:00Z"),  # only the clock moved: no change
                  targets(leaders=[{"challenge_id": "c", "hotkey": "5Podium"}])])  # a new leader
    rig.api.weight_targets = lambda: next(reads)
    rig.validator.weights_loop()
    assert stop.waits == [validator_module.WEIGHTS_POLL_S] * 3
    assert len(rig.chain.set) == 2 and rig.chain.set[0] != rig.chain.set[1]


def test_the_weights_loop_still_refreshes_on_the_interval_when_nothing_changed(rig):
    rig.api.targets_response = targets()

    class Ticking(StopAfter):
        def wait(self, timeout=None):
            rig.mono.now += rig.cfg.weights_interval_s  # a whole interval passes during each wait
            return super().wait(timeout)

    rig.validator.stop = Ticking(2)
    rig.validator.weights_loop()
    assert len(rig.chain.set) == 2, "the first read, then the heartbeat after weights.interval_s"


def test_the_weights_loop_retries_soon_after_a_failure_and_keeps_going(rig):
    rig.chain.error = ChainError("rpc down")
    rig.validator.stop = StopAfter(2)
    rig.validator.weights_loop()
    assert rig.validator.stop.waits == [validator_module.WEIGHTS_RETRY_S] * 2


def test_the_weights_loop_sleeps_exactly_until_the_chain_allows_an_update(rig, caplog):
    rig.chain.error = RateLimited("too soon", 732.0)
    rig.validator.stop = StopAfter(1)
    with caplog.at_level(logging.INFO):
        rig.validator.weights_loop()
    assert rig.validator.stop.waits == [732.0 + validator_module.WEIGHTS_RATE_LIMIT_MARGIN_S]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR], "a rate limit is not an error"


def test_a_rate_limit_without_a_figure_retries_on_the_normal_short_delay(rig):
    rig.chain.error = RateLimited("SettingWeightsTooFast")
    rig.validator.stop = StopAfter(1)
    rig.validator.weights_loop()
    assert rig.validator.stop.waits == [validator_module.WEIGHTS_RETRY_S]


@pytest.mark.parametrize(("retry_after", "expected"), [
    (0.0, validator_module.WEIGHTS_MIN_WAIT_S),
    (10_000_000.0, validator_module.WEIGHTS_MAX_WAIT_S),
])
def test_the_rate_limit_wait_is_bounded(rig, retry_after, expected):
    rig.chain.error = RateLimited("x", retry_after)
    rig.validator.stop = StopAfter(1)
    rig.validator.weights_loop()
    assert rig.validator.stop.waits == [expected]


# ---------------------------------------------------------------- the whole process


def run_for(validator, seconds=0.3):
    timer = threading.Timer(seconds, validator.stop.set)
    timer.start()
    try:
        validator.run()
    finally:
        timer.cancel()


def test_run_does_both(tmp_path, monkeypatch):
    monkeypatch.setattr(validator_module.shutil, "which", lambda name: "/usr/bin/git")
    rig = Rig(tmp_path)
    rig.api.targets_response = targets()
    run_for(rig.validator)
    assert rig.chain.set and len(rig.runner.jobs) >= 1 and len(rig.posted()) >= 1


def test_run_refuses_to_start_on_the_wrong_subnet(tmp_path):
    rig = Rig(tmp_path)
    rig.api.platform_response = {"netuid": 1}
    with pytest.raises(StartupError):
        rig.validator.run()
    assert rig.chain.set == []


def test_work_dirs_are_created(tmp_path):
    cfg = make_config(tmp_path / "fresh")
    assert work_dirs(cfg) == tmp_path / "fresh"
    assert all((tmp_path / "fresh" / d).is_dir() for d in ("jobs", "cache", "outbox"))


def test_stale_outbox_entry_is_evicted_when_challenge_config_or_pins_change(tmp_path):
    rig = Rig(tmp_path)
    old_att = {"config_sha256": "0" * 64, "eval_commit": "c" * 40}
    stale = Outcome(7, "pi05-tabletop-s1", "private", "scored", 0.2,
                    {"schema_version": 1, "score": 0.2, "metrics": {}, "attestation": old_att}, "11" * 32,
                    attestation=old_att)
    rig.outbox.save(stale)
    # flush_outbox fails transiently with 503 so the stale entry stays on disk until _next_job inspects the queue
    rig.api.post_error = ApiError(503, "maintenance")
    rig.validator.flush_outbox()
    assert rig.outbox.holds(7, "private")

    rig.api.post_error = None
    assert rig.validator.poll_once() is True
    assert len(rig.runner.jobs) == 1, "stale outbox file was dropped and the job was re-evaluated"
    assert rig.posted()[-1]["payload"]["score"] == 0.5

# ---------------------------------------------------------------- what the log shows


def test_the_log_says_what_is_in_the_queue_and_what_runs_next(rig, caplog):
    rig.api.jobs_response = [{**make_job(Submission()), "submission_id": 1, "job_id": "1:private"},
                             {**make_job(Submission()), "submission_id": 2, "job_id": "2:private"}]
    with caplog.at_level(logging.INFO):
        rig.validator.poll_once()
    assert "queue: 2 job(s): 2 ready to evaluate; next: job 1:private" in caplog.text
    assert "job 1:private: pi05-tabletop-s1/private" in caplog.text and "running next" in caplog.text
    assert "ready, queued behind the running job" in caplog.text


def test_the_log_shows_why_a_job_is_waiting(rig, caplog):
    rig.runner.script = [Deferred("benchmark not available yet")]
    rig.validator.poll_once()
    caplog.clear()
    with caplog.at_level(logging.INFO):
        rig.mono.now += 10
        rig.validator.poll_once()
    assert "1 waiting out a backoff" in caplog.text and "nothing to run now" in caplog.text
    assert "retry in 50s (attempt 1): benchmark not available yet" in caplog.text


def test_an_unchanged_queue_is_logged_again_only_as_a_heartbeat(rig, caplog):
    rig.api.jobs_response = []
    with caplog.at_level(logging.INFO):
        rig.validator.poll_once()
        rig.validator.poll_once()
        assert caplog.text.count("queue: empty") == 1, "an idle poll does not repeat itself"
        rig.mono.now += validator_module.QUEUE_HEARTBEAT_S + 1
        rig.validator.poll_once()
    assert caplog.text.count("queue: empty") == 2 and "still waiting" in caplog.text


def test_a_jobs_stages_reach_the_validator_log_without_secrets(tmp_path, caplog):
    from unidroid_subnet.joblog import JobLog

    jl = JobLog(secrets=["s3cret"], echo_to=lambda text: validator_module.log.info("job x > %s", text))
    with caplog.at_level(logging.INFO):
        jl.note("stage: download with s3cret")
        jl.note("quiet line", echo=False)
    assert "job x > stage: download with" in caplog.text and "s3cret" not in caplog.text
    assert "quiet line" not in caplog.text and "quiet line" in jl.text()
