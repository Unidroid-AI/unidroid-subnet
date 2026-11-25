# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""From one job to a posted score, and the process that keeps doing it.

``load_evaluation`` and ``build_results`` turn ``evaluation_result.json`` into the object the platform checks.
``JobRunner`` evaluates one job. ``Outbox`` holds an outcome until the platform accepts or refuses it, so a failed
post never costs a second evaluation. ``Validator`` polls the feed, posts, and sets chain weights on its own thread.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import protocol
from .api import Api, ApiError, Job, Signer, needs_grant, parse_job, sign_result, with_grant
from .chain import Chain, ChainError, TargetsError, compute_weights, describe, parse_targets
from .config import Config, is_commit, normalize_repo_url
from .errors import Deferred, Failed, JobFailure, PinError, TransientFetch, Unavailable, sanitize
from .runtime import BrainRuntime, Docker, DockerError, EvalInputs, parse_eval_config
from .sources import RepoCache, ensure_benchmark
from .submission import prepare_submission

# ---------------------------------------------------------------- the posted result

MAX_RESULT_BYTES = 8 * 1024 * 1024
EVALUATOR_NAME = "isaac-eval"
_SLACK = 1e-9


def load_evaluation(path: Path) -> dict[str, Any]:
    """Read ``evaluation_result.json``. A missing, oversized or malformed file is ``failed``."""
    try:
        size = path.stat().st_size
        if size > MAX_RESULT_BYTES:
            raise Failed("evaluation_failed: the result file is too large")
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Failed(f"evaluation_failed: the result file is unreadable ({type(exc).__name__})") from exc
    if not isinstance(data, dict):
        raise Failed("evaluation_failed: the result file is not an object")
    return data


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def score_of(evaluation: dict[str, Any]) -> float:
    """The score, a number in [0, 1]. Anything else is ``failed``: it is not a score the platform would accept."""
    score = evaluation.get("score")
    if not _is_number(score):
        raise Failed("evaluation_failed: the result has no numeric score")
    value = float(score)
    if -_SLACK <= value < 0.0:
        return 0.0
    if 1.0 < value <= 1.0 + _SLACK:
        return 1.0
    if not 0.0 <= value <= 1.0:
        raise Failed("evaluation_failed: the score is outside [0, 1]")
    return value


def build_results(evaluation: dict[str, Any], attestation: dict[str, str], *, evaluator_version: str,
                  ) -> tuple[dict[str, Any], float]:
    """(results, score). ``results`` agrees with itself: its score is the signed score."""
    score = score_of(evaluation)
    metadata = evaluation.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    metrics: dict[str, float | int] = {}
    rate = metadata.get("success_rate")
    if _is_number(rate) and 0.0 <= float(rate) <= 1.0:
        metrics["success_rate"] = float(rate)
    episodes = metadata.get("total_episodes")
    if _is_number(episodes) and episodes >= 0 and int(episodes) == episodes:
        metrics["episodes"] = int(episodes)
    results: dict[str, Any] = {
        "schema_version": 1,
        "score": score,
        "metrics": metrics,
        "evaluator": {"name": EVALUATOR_NAME, "version": evaluator_version},
        "attestation": dict(attestation),
    }
    return results, score


def results_digest(results: dict[str, Any]) -> str:
    return protocol.results_sha256(results)


# ---------------------------------------------------------------- one job

log = logging.getLogger(__name__)

GB = 1024 ** 3


@dataclass
class Outcome:
    """What to post for a job. ``results`` and ``score`` are set only when ``status`` is ``scored``."""

    submission_id: int
    challenge_id: str
    phase: str
    status: str
    score: float | None = None
    results: dict[str, Any] | None = None
    results_sha256: str | None = None
    error: str | None = field(default=None)

    def to_json(self) -> dict[str, Any]:
        return {"submission_id": self.submission_id, "challenge_id": self.challenge_id, "phase": self.phase,
                "status": self.status, "score": self.score, "results": self.results,
                "results_sha256": self.results_sha256, "error": self.error}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Outcome:
        return cls(int(data["submission_id"]), str(data["challenge_id"]), str(data["phase"]), str(data["status"]),
                   data.get("score"), data.get("results"), data.get("results_sha256"), data.get("error"))


class JobRunner:
    def __init__(self, cfg: Config, api: Api, runtime: BrainRuntime, repos: RepoCache, *,
                 hf: Any = None):
        self.cfg = cfg
        self.api = api
        self.runtime = runtime
        self.repos = repos
        self.hf = hf

    def _secrets(self, job: Job) -> list[str]:
        return [job.hf_token or "", job.bundle.url if job.bundle else ""]

    def _paths(self) -> list[str]:
        out = [str(self.cfg.runtime.work_dir)]
        if self.cfg.runtime.host_work_dir:
            out.append(str(self.cfg.runtime.host_work_dir))
        return out

    def _refuse(self, job: Job, failure: JobFailure) -> Outcome:
        reason = sanitize(failure.reason, secrets=self._secrets(job), paths=self._paths())
        log.info("job %s: %s: %s", job.job_id, failure.status, reason)
        return Outcome(job.submission_id, job.challenge_id, job.phase, failure.status, error=reason)

    def _check_disk(self) -> None:
        work = self.cfg.runtime.work_dir
        work.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(work).free / GB
        if free < self.cfg.runtime.min_free_gb:
            raise Deferred(f"only {free:.0f} GB free in the work directory; {self.cfg.runtime.min_free_gb:g} GB "
                           "are required", retry_after_s=600)

    def _grant(self, job: Job) -> Job:
        """``job`` with the miner's token and bundle link, from one signed fetch. Raises ``Deferred``."""
        if not needs_grant(job):
            return job
        try:
            grant = self.api.fetch(job.submission_id)
        except ApiError as exc:
            if exc.status in (404, 409):
                # No longer open for this hotkey (the phase ended, or it already has a result): skip it and
                # look at the queue again later.
                raise Deferred(f"job {job.job_id} is no longer open: {exc.detail}", retry_after_s=300) from exc
            if exc.status == 429:
                raise Deferred(f"fetch limit reached: {exc.detail}", retry_after_s=600) from exc
            raise Deferred(f"job {job.job_id}: fetch failed: {exc}") from exc
        return with_grant(job, grant)

    def _pins(self, job: Job) -> tuple[tuple[str, str], tuple[str, str], tuple[str, str]]:
        """The ``(link, commit)`` of the task, evaluator and brain-comm the challenge pins.

        The challenge decides what runs, so a missing or malformed pin, or a repository this validator does not
        allow, is an error for the platform (``PinError``). There is no fallback to a default branch."""
        missing = [name for name, value in (
            ("task_commit", job.task_commit), ("eval_commit", job.eval_commit), ("sandbox_image", job.sandbox_image),
            ("brain_comm_repo", job.brain_comm_repo), ("brain_comm_commit", job.brain_comm_commit)) if not value]
        if missing:
            raise PinError("the challenge is not pinned: no " + ", ".join(missing))
        for name, value in (("task_commit", job.task_commit), ("eval_commit", job.eval_commit),
                            ("brain_comm_commit", job.brain_comm_commit)):
            if not is_commit(value):
                raise PinError(f"the challenge's {name} is not a full 40-character commit SHA")
        # Refuse a sandbox image outside the allowlist before any repository or benchmark is downloaded.
        if re.fullmatch(self.cfg.sandbox.image_pattern, job.sandbox_image) is None:
            raise PinError("the sandbox image is not allowed by sandbox.image_pattern "
                           "(ghcr.io/unidroid-ai/sandbox-<engine>@sha256:...)")
        pairs = []
        for name, link, commit in (("task_repo", job.task_repo, job.task_commit),
                                   ("eval_repo", job.eval_repo, job.eval_commit),
                                   ("brain_comm_repo", job.brain_comm_repo, job.brain_comm_commit)):
            normalized = normalize_repo_url(link)
            if normalized is None:
                raise PinError(f"the challenge's {name} is not https://github.com/<org>/<repo>")
            if not self.cfg.repos.allows(normalized):
                raise PinError(f"the challenge's {name} is not in this validator's repos.allowed_orgs")
            pairs.append((normalized, commit))
        return pairs[0], pairs[1], pairs[2]

    def run(self, job: Job) -> Outcome:
        """Evaluate one job. Returns the outcome to post. Raises ``Deferred`` when nothing should be posted."""
        try:
            task_pin, eval_pin, comm_pin = self._pins(job)
        except PinError as failure:
            return self._refuse(job, failure)
        view = parse_eval_config(job.eval_config)
        benchmark = next((b for b in job.benchmarks if b.benchmark_id == view.benchmark_env_id), None)
        if benchmark is None:
            raise Deferred(f"job {job.job_id}: benchmark_env_id '{view.benchmark_env_id}' is not among the job's benchmarks")
        self._check_disk()

        # What depends on this validator comes first.
        task, evaluator, comm = self.repos.for_job(task_pin, eval_pin, comm_pin)
        benchmark_dir = ensure_benchmark(self.api, benchmark, self.cfg.cache_dir)
        try:
            self.runtime.ensure_sandbox_image(job.sandbox_image)
        except PinError as failure:
            return self._refuse(job, failure)
        try:
            self.runtime.ensure_image(job.brain.image)
        except DockerError as exc:
            raise Deferred(str(exc)) from exc

        label = f"{job.submission_id}-{uuid.uuid4().hex[:8]}"
        job_dir = self.cfg.jobs_dir / label
        job_dir.mkdir(parents=True, exist_ok=True)
        try:
            # The miner's token and the bundle link are fetched last, so the short-lived link is fresh.
            job = self._grant(job)
            prepared = prepare_submission(job, job_dir, self.api, max_weights_gb=self.cfg.runtime.max_weights_gb,
                                          hf=self.hf)
            evaluation_file = self.runtime.evaluate(EvalInputs(
                label=label, job_dir=job_dir, submission=prepared.submission, eval_config=job.eval_config, view=view,
                brain_image=job.brain.image, task=task, evaluator=evaluator, comm=comm, benchmark=benchmark_dir,
                sandbox_image=job.sandbox_image))
            evaluation = load_evaluation(evaluation_file)
            results, score = build_results(evaluation, prepared.attestation,
                                           evaluator_version=evaluator.name[:12])
        except JobFailure as failure:
            return self._refuse(job, failure)
        except DockerError as exc:
            raise Deferred(str(exc)) from exc
        finally:
            self.runtime.remove_tree(job_dir)
        log.info("job %s: scored %.6f", job.job_id, score)
        return Outcome(job.submission_id, job.challenge_id, job.phase, "scored", score=score, results=results,
                       results_sha256=results_digest(results))


# ---------------------------------------------------------------- outcomes waiting to be posted

class Outbox:
    def __init__(self, directory: Path):
        self.dir = directory

    def _path(self, outcome: Outcome) -> Path:
        return self.dir / f"{outcome.submission_id}-{outcome.phase}.json"

    def save(self, outcome: Outcome) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(outcome)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(outcome.to_json(), sort_keys=True), encoding="utf-8")
        os.replace(temp, path)

    def remove(self, outcome: Outcome) -> None:
        self._path(outcome).unlink(missing_ok=True)

    def pending(self) -> list[Outcome]:
        if not self.dir.is_dir():
            return []
        found = []
        for path in sorted(self.dir.glob("*.json")):
            try:
                found.append(Outcome.from_json(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError, KeyError, TypeError):
                log.warning("dropping unreadable outbox file %s", path.name)
                path.unlink(missing_ok=True)
        return found

    def holds(self, submission_id: int, phase: str) -> bool:
        return (self.dir / f"{submission_id}-{phase}.json").is_file()


# ---------------------------------------------------------------- the process

BACKOFF_STEPS_S = (300, 900, 1800, 3600)
WEIGHTS_RETRY_S = 300


class StartupError(Exception):
    """The validator cannot run as configured. Fix the configuration or the host and start it again."""


@dataclass
class _Backoff:
    until: float
    attempts: int


class Validator:
    def __init__(self, cfg: Config, api: Api, signer: Signer, chain: Chain | None, runner: JobRunner | None,
                 docker: Docker | None, outbox: Outbox, *, clock: Callable[[], float] = time.time,
                 monotonic: Callable[[], float] = time.monotonic):
        self.cfg = cfg
        self.api = api
        self.signer = signer
        self.chain = chain
        self.runner = runner
        self.docker = docker
        self.outbox = outbox
        self._clock = clock
        self._monotonic = monotonic
        self.stop = threading.Event()
        self._backoff: dict[str, _Backoff] = {}
        self._transient: dict[str, int] = {}

    # ---------------------------------------------------------------- startup

    def startup(self, *, clean: bool = False) -> None:
        """Refuse to run on the wrong subnet or without what evaluation needs.

        ``clean`` removes the containers and job directories a dead validator left. Only ``run`` sets it: a
        ``check`` made while a validator is running must not destroy that validator's job."""
        try:
            platform = self.api.platform()
        except ApiError as exc:
            raise StartupError(f"cannot read {self.cfg.api_url}/v1/platform: {exc}") from exc
        served = platform.get("netuid")
        if served != self.cfg.netuid:
            raise StartupError(f"chain.netuid is {self.cfg.netuid} but the platform serves subnet {served}; weights "
                               "would go to the wrong subnet")
        log.info("platform %s serves subnet %s on %s; validator hotkey %s", self.cfg.api_url, served,
                 platform.get("network"), self.signer.ss58)
        if self.cfg.mode != "full":
            return
        try:  # the API key and the hotkey are checked together: the queue is what they are for
            self.api.queue(1)
        except ApiError as exc:
            if exc.status in (401, 403):
                raise StartupError(f"the platform refused the API key or the hotkey {self.signer.ss58}: "
                                   f"{exc.detail}") from exc
            raise StartupError(f"cannot read {self.cfg.api_url}/v1/validator/queue: {exc}") from exc
        assert self.docker is not None
        try:
            self.docker.info()
            if shutil.which("git") is None:
                raise StartupError("git is not installed; pinned repositories are fetched with it")
            if clean:
                self._clean_leftovers()
        except DockerError as exc:
            raise StartupError(str(exc)) from exc

    def _clean_leftovers(self) -> None:
        """Containers and job directories left by a validator that died mid-job."""
        assert self.docker is not None and self.runner is not None
        for prefix in ("unidroid-brain-", "unidroid-sandbox-"):
            for name in self.docker.names_with_prefix(prefix):
                log.warning("removing leftover container %s", name)
                self.docker.remove(name)
        jobs_dir = self.cfg.jobs_dir
        if jobs_dir.is_dir():
            for path in jobs_dir.iterdir():
                self.runner.runtime.remove_tree(path)

    # ---------------------------------------------------------------- posting

    def post(self, outcome: Outcome) -> bool:
        """Sign and post an outcome. True when the platform has decided (accepted or refused for good)."""
        payload = protocol.result_payload(
            submission_id=outcome.submission_id, challenge_id=outcome.challenge_id, phase=outcome.phase,
            validator_hotkey=self.signer.ss58, status=outcome.status, score=outcome.score,
            results_sha256=outcome.results_sha256, timestamp=int(self._clock()))
        signature = sign_result(self.signer, payload)
        scored = outcome.status == "scored"
        try:
            self.api.post_result(payload, signature, outcome.results if scored else None,
                                 None if scored else outcome.error)
        except ApiError as exc:
            if exc.status in (404, 409, 422):
                # 409: already submitted, or the phase is over. 422/404: the platform refused this result for good.
                level = logging.INFO if exc.status == 409 else logging.ERROR
                log.log(level, "result for submission %s (%s) dropped: %s", outcome.submission_id, outcome.phase, exc)
                return True
            log.warning("could not post the result for submission %s: %s; will retry", outcome.submission_id, exc)
            return False
        log.info("posted %s for submission %s (%s)", outcome.status, outcome.submission_id, outcome.phase)
        return True

    def flush_outbox(self) -> None:
        for outcome in self.outbox.pending():
            if self.post(outcome):
                self.outbox.remove(outcome)

    # ---------------------------------------------------------------- jobs

    def _defer(self, job: Job, reason: str, retry_after_s: float | None) -> None:
        state = self._backoff.get(job.job_id)
        attempts = (state.attempts if state else 0) + 1
        delay = retry_after_s if retry_after_s is not None else BACKOFF_STEPS_S[min(attempts, len(BACKOFF_STEPS_S)) - 1]
        self._backoff[job.job_id] = _Backoff(self._monotonic() + delay, attempts)
        log.warning("job %s deferred (attempt %d, retry in %d s): %s", job.job_id, attempts, delay, reason)

    def _next_job(self) -> Job | None:
        assert self.runner is not None
        now = self._monotonic()
        for raw in self.api.queue(self.cfg.jobs_limit):  # in the order the platform wants them evaluated
            try:
                job = parse_job(raw)
            except Deferred as exc:
                log.warning("skipping a malformed job: %s", exc.reason)
                continue
            state = self._backoff.get(job.job_id)
            if (state and state.until > now) or self.outbox.holds(job.submission_id, job.phase):
                continue
            return job
        return None

    def poll_once(self) -> bool:
        """Evaluate and post at most one job. True when a job was handled, so the caller polls again at once."""
        assert self.runner is not None
        self.flush_outbox()
        try:
            job = self._next_job()
        except ApiError as exc:
            log.warning("cannot fetch jobs: %s", exc)
            return False
        if job is None:
            return False
        log.info("job %s: %s/%s from %s on brain %s", job.job_id, job.challenge_id, job.phase, job.hotkey[:10],
                 job.brain.id or job.brain.family)
        try:
            outcome = self.runner.run(job)
        except TransientFetch as exc:
            attempts = self._transient.get(job.job_id, 0) + 1
            self._transient[job.job_id] = attempts
            if attempts < self.cfg.runtime.fetch_attempts:
                self._defer(job, exc.reason, 120.0 * attempts)
                return True
            failure = Unavailable(f"Hugging Face could not be reached in {attempts} tries")
            outcome = Outcome(job.submission_id, job.challenge_id, job.phase, failure.status, error=failure.reason)
        except Deferred as exc:
            self._defer(job, exc.reason, exc.retry_after_s)
            return True
        except Exception:
            log.exception("job %s crashed the runner", job.job_id)
            self._defer(job, "unexpected error (see log)", None)
            return True
        self._transient.pop(job.job_id, None)
        self._backoff.pop(job.job_id, None)
        self.outbox.save(outcome)
        if self.post(outcome):
            self.outbox.remove(outcome)
        return True

    def job_loop(self) -> None:
        while not self.stop.is_set():
            busy = False
            try:
                busy = self.poll_once()
            except Exception:
                log.exception("job loop error")
            if not busy:
                self.stop.wait(self.cfg.poll_interval_s)

    # ---------------------------------------------------------------- weights

    def weights_once(self) -> dict[int, float]:
        """Fetch the targets, read the metagraph, and set the vector. Raises on any failure."""
        assert self.chain is not None
        try:
            targets = parse_targets(self.api.weight_targets())
        except ApiError as exc:
            raise ChainError(f"cannot read weight targets: {exc}") from exc
        except TargetsError as exc:
            raise ChainError(f"weight targets are malformed: {exc}") from exc
        vector = compute_weights(targets, self.chain.hotkey_uids())
        log.info("setting weights: %s", describe(vector))
        self.chain.set_weights(vector)
        return vector

    def weights_loop(self) -> None:
        while not self.stop.is_set():
            delay = self.cfg.weights_interval_s
            try:
                self.weights_once()
            except Exception as exc:
                log.error("setting weights failed: %s", exc)
                delay = min(delay, WEIGHTS_RETRY_S)
            self.stop.wait(delay)

    # ---------------------------------------------------------------- run

    def run(self) -> None:
        self.startup(clean=True)
        thread = threading.Thread(target=self.weights_loop, name="weights", daemon=True)
        if self.chain is not None:
            thread.start()
        try:
            if self.cfg.mode == "full":
                self.job_loop()
            else:
                log.info("mode 'weights': no evaluation, weights only")
                self.stop.wait()
        finally:
            self.stop.set()
            if thread.is_alive():
                thread.join(timeout=30)


def work_dirs(cfg: Config) -> Path:
    path = cfg.runtime.work_dir
    for sub in ("jobs", "cache", "outbox"):
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path
