# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validator orchestration: ``JobRunner`` (single job) and ``Validator`` (poll, outbox, weights loop)."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from unidroid_subnet import models as _models
from unidroid_subnet import protocol
from unidroid_subnet.artifacts import collect as collect_artifacts
from unidroid_subnet.clients.api import Api, ApiError, Signer, sign_result
from unidroid_subnet.clients.chain import (
    BURN_UID,
    Chain,
    ChainError,
    RateLimited,
    TargetsError,
    compute_weights,
    dataset_lane_for,
    describe,
    describe_lane,
    parse_targets,
)
from unidroid_subnet.config import Config, is_commit, normalize_repo_url
from unidroid_subnet.engine.egress import NETWORK_PREFIX, PROXY_PREFIX, clean_entries
from unidroid_subnet.engine.runtime import BrainRuntime, Docker, DockerError, EvalInputs
from unidroid_subnet.engine.submission import prepare_submission
from unidroid_subnet.errors import Deferred, JobFailure, PinError, TransientFetch, Unavailable, sanitize
from unidroid_subnet.joblog import JobLog
from unidroid_subnet.models import (  # noqa: F401 - re-exported for callers/tests
    MAX_RESULT_BYTES,
    Job,
    Outcome,
    build_results,
    environment_attestation,
    needs_grant,
    parse_eval_config,
    parse_job,
    results_digest,
    score_of,
    with_grant,
)
from unidroid_subnet.storage.caches import (
    RepoCache,
    ensure_benchmark,
    evict_inactive_private,
    sync_benchmark_visibilities,
)
from unidroid_subnet.storage.outbox import BACKOFF_STEPS_S, BackoffEntry, Outbox

log = logging.getLogger(__name__)

GB = 1024 ** 3
WEIGHTS_RETRY_S = 300
WEIGHTS_RATE_LIMIT_MARGIN_S = 24.0  # two blocks past the chain's stated wait, so the retry lands after the limit
WEIGHTS_MIN_WAIT_S = 30.0
WEIGHTS_MAX_WAIT_S = 3600.0
WEIGHTS_POLL_S = 60.0  # how often the public weight targets are read; weights are set when they change
QUEUE_HEARTBEAT_S = 300.0  # an unchanged queue is logged again this often
QUEUE_LOG_JOBS = 15  # jobs listed per queue summary
MAX_TRACKED_BACKOFFS = 512
QUEUE_FETCH_MIN = 50  # jobs read per poll, so jobs waiting out a backoff cannot hide the ones behind them


def job_fingerprint(job: Job) -> tuple:
    """What the platform says about a job that an admin can change: its phase end (the schedule), eval config,
    pins and images. A deferred job is retried at once when this differs from what it had when it was deferred."""
    return (job.phase, job.deadline, job.config_sha256, job.task_commit, job.eval_commit, job.sandbox_image,
            job.brain.image)


def targets_digest(raw: object) -> str:
    """Hash of the weight targets without ``server_time``, so only a real change (leader, podium, reward period)
    differs between two reads."""
    body = {k: v for k, v in raw.items() if k != "server_time"} if isinstance(raw, dict) else raw
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def load_evaluation(path: Path) -> dict[str, Any]:
    """Read ``evaluation_result.json`` (delegates to ``models`` while honoring ``validator.MAX_RESULT_BYTES``)."""
    _models.MAX_RESULT_BYTES = MAX_RESULT_BYTES
    return _models.load_evaluation(path)


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


# ---------------------------------------------------------------- one job

class JobRunner:
    def __init__(self, cfg: Config, api: Api, runtime: BrainRuntime, repos: RepoCache, *, hf: Any = None):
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

    def _refuse(self, job: Job, failure: JobFailure, attestation: dict[str, str]) -> Outcome:
        reason = sanitize(failure.reason, secrets=self._secrets(job), paths=self._paths())
        log.info("job %s: %s: %s", job.job_id, failure.status, reason)
        return Outcome(
            job.submission_id,
            job.challenge_id,
            job.phase,
            failure.status,
            error=reason,
            attestation=attestation or None,
        )

    def _artifacts(self, job: Job, job_dir: Path, jl: JobLog) -> dict[str, str] | None:
        """The sandbox's output files for this job, sanitized. Never raises."""
        return collect_artifacts(
            job_dir / "out", secrets=self._secrets(job), paths=self._paths(), note=lambda text: jl.note(text, echo=False)
        )

    def _check_disk(self) -> None:
        work = self.cfg.runtime.work_dir
        work.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(work).free / GB
        if free < self.cfg.runtime.min_free_gb:
            raise Deferred(
                f"only {free:.0f} GB free in the work directory; {self.cfg.runtime.min_free_gb:g} GB are required",
                retry_after_s=600,
            )

    def _grant(self, job: Job) -> Job:
        if not needs_grant(job):
            return job
        try:
            grant = self.api.fetch(job.submission_id)
        except ApiError as exc:
            if exc.status in (404, 409):
                raise Deferred(f"job {job.job_id} is no longer open: {exc.detail}", retry_after_s=300) from exc
            if exc.status == 429:
                raise Deferred(f"fetch limit reached: {exc.detail}", retry_after_s=600) from exc
            raise Deferred(f"job {job.job_id}: fetch failed: {exc}") from exc
        return with_grant(job, grant)

    def _egress(self, jl: JobLog) -> tuple[tuple[str, ...], tuple[str, ...], str]:
        """``(hosts, ignored, image)``: the hosts the sandbox may reach, from the platform, the hosts an admin chose to
        ignore (still refused, but a refusal of one never defers a job), and the proxy image to run. No hosts means
        no network.

        Off (empty) when ``sandbox.network`` is not "none", or when the platform names no proxy image (``proxy_image``
        of the list). The image is the platform's alone, so every validator runs the same proxy with nothing to set
        in ``.env``. A list that cannot be read, or whose digest does not match, defers the job: the sandbox is never
        given a network because the list was unavailable, and the miner is never blamed for it.
        """
        sandbox = self.cfg.sandbox
        if sandbox.network != "none":
            return (), (), ""
        try:
            data = self.api.egress()
        except ApiError as exc:
            raise Deferred(f"cannot read the sandbox egress list: {exc}", retry_after_s=300) from exc
        image = data.get("proxy_image")
        image = image.strip() if isinstance(image, str) else ""
        if not image:
            return (), (), ""
        listed = [str(h) for h in data["hosts"]]
        digest = hashlib.sha256("\n".join(sorted(listed)).encode("utf-8")).hexdigest()
        if data.get("digest") and data["digest"] != digest:
            raise Deferred("the sandbox egress list does not match its digest; not using it", retry_after_s=300)
        entries, refused = clean_entries(listed)
        if refused:
            jl.note(f"ignored {len(refused)} unsafe egress entr{'y' if len(refused) == 1 else 'ies'}: {', '.join(refused)}")
        if not entries:
            jl.note("sandbox egress: the platform lists no host, the sandbox gets no network")
            return (), (), ""
        jl.note(f"sandbox egress: {len(entries)} host(s), list digest {digest[:16]}, proxy image {image.split('@')[-1][:19]}")
        self.runtime.ensure_egress_image(image)  # refuses anything but a digest-pinned ghcr.io/unidroid-ai image
        raw_ignored = data.get("ignored")
        ignored = sorted({h.strip().lower() for h in raw_ignored if isinstance(h, str) and h.strip()}) \
            if isinstance(raw_ignored, list) else []
        if ignored:
            jl.note(f"sandbox egress: {len(ignored)} ignored host(s) never defer a job: {', '.join(ignored[:20])}")
        return tuple(entries), tuple(ignored), image

    def _pins(self, job: Job) -> tuple[tuple[str, str], tuple[str, str]]:
        """Validate challenge pins and local allowlists. Raises ``PinError`` (a ``Deferred`` subclass)."""
        missing = [
            name
            for name, value in (
                ("task_commit", job.task_commit),
                ("eval_commit", job.eval_commit),
                ("sandbox_image", job.sandbox_image),
            )
            if not value
        ]
        if missing:
            raise PinError("the challenge is not pinned: no " + ", ".join(missing))
        for name, value in (
            ("task_commit", job.task_commit),
            ("eval_commit", job.eval_commit),
        ):
            if not is_commit(value):
                raise PinError(f"the challenge's {name} is not a full 40-character commit SHA")
        if re.fullmatch(self.cfg.sandbox.image_pattern, job.sandbox_image) is None:
            raise PinError(
                "the sandbox image is not allowed by sandbox.image_pattern "
                "(ghcr.io/unidroid-ai/sandbox-<engine>@sha256:...)"
            )
        pairs = []
        for name, link, commit in (
            ("task_repo", job.task_repo, job.task_commit),
            ("eval_repo", job.eval_repo, job.eval_commit),
        ):
            normalized = normalize_repo_url(link)
            if normalized is None:
                raise PinError(f"the challenge's {name} is not https://github.com/<org>/<repo>")
            if not self.cfg.repos.allows(normalized):
                raise PinError(f"the challenge's {name} is not in this validator's repos.allowed_orgs")
            pairs.append((normalized, commit))
        return pairs[0], pairs[1]

    def run(self, job: Job) -> Outcome:
        """Evaluate one job. Returns the outcome to post. Raises ``Deferred`` when nothing should be posted.

        Whatever the outcome (scored, failed or unavailable), it carries the job's full log for the platform's
        admins. A deferred job posts nothing; its log lines stay in this validator's own log.
        """
        jl = JobLog(
            secrets=self._secrets(job),
            paths=self._paths(),
            echo_to=lambda text: log.info("job %s > %s", job.job_id, text),  # stages show in `docker compose logs`
        )
        jl.note(
            f"job {job.job_id}: challenge {job.challenge_id}, phase {job.phase}, hotkey {job.hotkey}, "
            f"submission {job.hf_repo}@{job.commit_sha}"
        )
        jl.note(
            f"pins: task {job.task_repo}@{job.task_commit}, eval {job.eval_repo}@{job.eval_commit}, "
            f"sandbox {job.sandbox_image}, brain {job.brain.image}, config_sha256 {job.config_sha256}"
        )
        with jl.capture():
            try:
                outcome = self._run(job, jl)
            except TransientFetch as exc:
                exc.joblog = jl  # type: ignore[attr-defined] - lets the last retry post `unavailable` with its log
                raise
        outcome.log = jl.text()
        return outcome

    def _run(self, job: Job, jl: JobLog) -> Outcome:
        task_pin, eval_pin = self._pins(job)
        view = parse_eval_config(job.eval_config)
        benchmark = next((b for b in job.benchmarks if b.benchmark_id == view.benchmark_env_id), None)
        if benchmark is None:
            raise Deferred(
                f"job {job.job_id}: benchmark_env_id '{view.benchmark_env_id}' is not among the job's benchmarks"
            )
        self._check_disk()
        jl.note("stage: pins and disk checked; preparing task, evaluator, benchmark and images")

        task, evaluator = self.repos.for_job(task_pin, eval_pin)
        if hasattr(self.repos, "prune_lru"):
            self.repos.prune_lru({job.task_commit, job.eval_commit})
        benchmark_dir = ensure_benchmark(self.api, benchmark, self.cfg.cache_dir)
        self.runtime.ensure_sandbox_image(job.sandbox_image)
        try:
            self.runtime.ensure_image(job.brain.image)
        except DockerError as exc:
            raise Deferred(str(exc)) from exc
        self.runtime.check_protocols(job.sandbox_image, job.brain.image)
        egress, egress_ignored, egress_image = self._egress(jl)

        env_att = environment_attestation(job)
        label = f"{job.submission_id}-{uuid.uuid4().hex[:8]}"
        job_dir = self.cfg.jobs_dir / label
        job_dir.mkdir(parents=True, exist_ok=True)
        full_att = dict(env_att)
        try:
            job = self._grant(job)
            jl.add_secrets(self._secrets(job))  # the miner's read token and the bundle link arrive with the grant
            jl.note("stage: download and verify the submission")
            prepared = prepare_submission(
                job, job_dir, self.api, max_weights_gb=self.cfg.runtime.max_weights_gb, hf=self.hf
            )
            full_att.update(prepared.attestation)
            jl.note("the submission is verified; stage: evaluate")
            evaluation_file = self.runtime.evaluate(
                EvalInputs(
                    label=label,
                    job_dir=job_dir,
                    submission=prepared.submission,
                    eval_config=job.eval_config,
                    view=view,
                    brain_image=job.brain.image,
                    task=task,
                    evaluator=evaluator,
                    benchmark=benchmark_dir,
                    sandbox_image=job.sandbox_image,
                    log=jl,
                    egress=egress,
                    egress_ignored=egress_ignored,
                    egress_image=egress_image,
                    report_refused=lambda refused: self.api.report_refused(refused, job=str(job.job_id)),
                )
            )
            evaluation = load_evaluation(evaluation_file)
            results, score = build_results(
                evaluation,
                full_att,
                eval_repo=job.eval_repo,
                evaluator_version=job.eval_commit[:12] or evaluator.name[:12],
            )
            artifacts = self._artifacts(job, job_dir, jl)
        except JobFailure as failure:
            outcome = self._refuse(job, failure, full_att)
            outcome.artifacts = self._artifacts(job, job_dir, jl)  # whatever the sandbox left, to see why it failed
            jl.note(f"{outcome.status}: {outcome.error}", echo=False)  # _refuse already logged it
            return outcome
        except DockerError as exc:
            raise Deferred(str(exc)) from exc
        finally:
            self.runtime.remove_tree(job_dir)
        log.info("job %s: scored %.6f", job.job_id, score)
        jl.note(f"scored {score:.6f}", echo=False)
        return Outcome(
            job.submission_id,
            job.challenge_id,
            job.phase,
            "scored",
            score=score,
            results=results,
            results_sha256=results_digest(results),
            attestation=full_att,
            artifacts=artifacts,
        )


# ---------------------------------------------------------------- the process

class StartupError(Exception):
    """The validator cannot run as configured. Fix the configuration or the host and start it again."""


class Validator:
    def __init__(
        self,
        cfg: Config,
        api: Api,
        signer: Signer,
        chain: Chain | None,
        runner: JobRunner | None,
        docker: Docker | None,
        outbox: Outbox,
        *,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ):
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
        self._backoff: dict[str, BackoffEntry] = {}
        self._transient: dict[str, int] = {}
        self._defer_reason: dict[str, str] = {}
        self._queue_signature: tuple | None = None
        self._queue_logged_at = float("-inf")

    def startup(self, *, clean: bool = False) -> None:
        try:
            platform = self.api.platform()
        except ApiError as exc:
            raise StartupError(f"cannot read {self.cfg.api_url}/v1/platform: {exc}") from exc
        served = platform.get("netuid")
        if served != self.cfg.netuid:
            raise StartupError(
                f"chain.netuid is {self.cfg.netuid} but the platform serves subnet {served}; weights "
                "would go to the wrong subnet"
            )
        log.info(
            "platform %s serves subnet %s on %s; validator hotkey %s",
            self.cfg.api_url,
            served,
            platform.get("network"),
            self.signer.ss58,
        )
        if self.cfg.mode != "full":
            return
        try:
            self.api.queue(1)
        except ApiError as exc:
            if exc.status in (401, 403):
                raise StartupError(
                    f"the platform refused the API key or the hotkey {self.signer.ss58}: {exc.detail}"
                ) from exc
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
        assert self.docker is not None and self.runner is not None
        for prefix in ("unidroid-brain-", "unidroid-sandbox-", PROXY_PREFIX):
            for name in self.docker.names_with_prefix(prefix):
                log.warning("removing leftover container %s", name)
                self.docker.remove(name)
        if hasattr(self.docker, "networks_with_prefix"):
            for name in self.docker.networks_with_prefix(NETWORK_PREFIX):
                log.warning("removing leftover network %s", name)
                self.docker.remove_network(name)
        jobs_dir = self.cfg.jobs_dir
        if jobs_dir.is_dir():
            for path in jobs_dir.iterdir():
                self.runner.runtime.remove_tree(path)

    def post(self, outcome: Outcome) -> bool:
        """Sign and post an outcome. True when the platform has decided (accepted or permanently refused)."""
        scored = outcome.status == "scored"
        post_kwargs: dict[str, Any] = {}
        if not scored and outcome.attestation and _supports_kwarg(self.api.post_result, "attestation"):
            post_kwargs["attestation"] = outcome.attestation
        if outcome.log and _supports_kwarg(self.api.post_result, "log"):
            post_kwargs["log"] = outcome.log  # every status: admins read it to see what happened
        files = outcome.artifacts if outcome.artifacts and _supports_kwarg(self.api.post_result, "artifacts") else None

        def send(artifacts: dict[str, str] | None) -> None:
            payload = protocol.result_payload(
                submission_id=outcome.submission_id,
                challenge_id=outcome.challenge_id,
                phase=outcome.phase,
                validator_hotkey=self.signer.ss58,
                status=outcome.status,
                score=outcome.score,
                results_sha256=outcome.results_sha256,
                timestamp=int(self._clock()),
                artifacts_sha256=protocol.artifacts_sha256(artifacts) if artifacts else None,
            )
            signature = sign_result(self.signer, payload)
            kwargs = {**post_kwargs, "artifacts": artifacts} if artifacts else post_kwargs
            self.api.post_result(
                payload,
                signature,
                outcome.results if scored else None,
                None if scored else outcome.error,
                **kwargs,
            )

        try:
            try:
                send(files)
            except ApiError as exc:
                if exc.status != 422 or not files:
                    raise
                # The output files must never cost the result: post it again without them.
                log.warning("submission %s (%s): the platform refused the output files (%s); posting without them",
                            outcome.submission_id, outcome.phase, exc)
                send(None)
        except ApiError as exc:
            if exc.status in (400, 404, 409, 422):
                level = logging.INFO if exc.status == 409 else logging.ERROR
                log.log(level, "result for submission %s (%s) dropped: %s", outcome.submission_id, outcome.phase, exc)
                return True
            log.warning("could not post the result for submission %s: %s; will retry", outcome.submission_id, exc)
            return False
        log.info("posted %s for submission %s (%s)", outcome.status, outcome.submission_id, outcome.phase)
        return True

    def flush_outbox(self) -> set[tuple[int, str]]:
        flushed: set[tuple[int, str]] = set()
        for outcome in self.outbox.pending():
            if self.post(outcome):
                self.outbox.remove(outcome)
                flushed.add((outcome.submission_id, outcome.phase))
        return flushed

    def _defer(self, job: Job, reason: str, retry_after_s: float | None) -> None:
        state = self._backoff.get(job.job_id)
        attempts = (state.attempts if state else 0) + 1
        delay = retry_after_s if retry_after_s is not None else BACKOFF_STEPS_S[min(attempts, len(BACKOFF_STEPS_S)) - 1]
        self._backoff[job.job_id] = BackoffEntry(self._monotonic() + delay, attempts, job_fingerprint(job))
        self._defer_reason[job.job_id] = reason
        log.warning("job %s deferred (attempt %d, retry in %d s): %s", job.job_id, attempts, delay, reason)

    def _queue_state(self, j: Job, flushed: set[tuple[int, str]], now: float) -> str:
        """What this poll does about one queued job: ``posted``, ``backoff``, ``outbox`` or ``ready``."""
        if (j.submission_id, j.phase) in flushed:
            return "posted"
        held = self._backoff.get(j.job_id)
        if held and held.until > now:
            return "backoff"
        if self.outbox.holds(j.submission_id, j.phase):
            return "outbox"
        return "ready"

    def _log_queue(self, jobs: list[Job], flushed: set[tuple[int, str]], now: float, chosen: Job | None) -> None:
        """Say what is in the queue and what happens to each job. Logged when the queue changes and, when it
        does not, every ``QUEUE_HEARTBEAT_S`` so a quiet validator is visibly alive and not stuck."""
        states = [(j, self._queue_state(j, flushed, now)) for j in jobs]
        signature = tuple((j.job_id, st, self._backoff[j.job_id].attempts if st == "backoff" else 0)
                          for j, st in states) + ((chosen.job_id,) if chosen else ())
        changed = signature != self._queue_signature
        if not changed and now - self._queue_logged_at < QUEUE_HEARTBEAT_S:
            return
        self._queue_signature, self._queue_logged_at = signature, now
        if not jobs:
            log.info("queue: empty; nothing to evaluate%s", "" if changed else " (still waiting)")
            return
        counts = {k: sum(1 for _, st in states if st == k) for k in ("ready", "backoff", "outbox", "posted")}
        labels = {"ready": "ready to evaluate", "backoff": "waiting out a backoff",
                  "outbox": "result saved, waiting to be posted", "posted": "result just posted"}
        log.info("queue: %d job(s): %s; %s", len(jobs),
                 ", ".join(f"{n} {labels[k]}" for k, n in counts.items() if n),
                 f"next: job {chosen.job_id}" if chosen else "nothing to run now")
        for j, st in states[:QUEUE_LOG_JOBS]:
            who = f"job {j.job_id}: {j.challenge_id}/{j.phase} from {j.hotkey[:10]}"
            if st == "backoff":
                held = self._backoff[j.job_id]
                what = (f"waiting, retry in {max(0, held.until - now):.0f}s (attempt {held.attempts}): "
                        f"{self._defer_reason.get(j.job_id, 'deferred')}")
            elif st == "outbox":
                what = "result is saved and will be posted again"
            elif st == "posted":
                what = "result was posted this poll"
            elif chosen is not None and j.job_id == chosen.job_id:
                what = "running next"
            else:
                what = "ready, queued behind the running job"
            log.info("  %s -> %s", who, what)
        if len(states) > QUEUE_LOG_JOBS:
            log.info("  ... and %d more job(s)", len(states) - QUEUE_LOG_JOBS)

    def _prune_tracking(self, active_ids: set[str], now: float) -> None:
        for jid in [k for k in self._defer_reason if k not in self._backoff]:
            self._defer_reason.pop(jid, None)
        if len(self._backoff) > MAX_TRACKED_BACKOFFS:
            expired = [jid for jid, entry in self._backoff.items() if jid not in active_ids and entry.until <= now]
            for jid in expired:
                self._backoff.pop(jid, None)
        if len(self._transient) > MAX_TRACKED_BACKOFFS:
            for jid in [k for k in self._transient if k not in active_ids]:
                self._transient.pop(jid, None)

    def poll_once(self) -> bool:
        assert self.runner is not None
        try:
            raw_queue = self.api.queue(max(self.cfg.jobs_limit, QUEUE_FETCH_MIN))
        except ApiError as exc:
            self.flush_outbox()
            log.warning("cannot fetch jobs: %s", exc)
            return False

        now = self._monotonic()
        parsed_jobs: list[Job] = []
        active_bench_shas: set[str] = set()
        active_bench_refs = []
        for raw in raw_queue:
            try:
                candidate = parse_job(raw)
            except Deferred as exc:
                log.warning("skipping a malformed job: %s", exc.reason)
                continue
            parsed_jobs.append(candidate)
            self.outbox.drop_stale_for_job(candidate)
            for bench in candidate.benchmarks:
                active_bench_refs.append(bench)
                if bench.sha256:
                    active_bench_shas.add(bench.sha256.lower())

        flushed = self.flush_outbox()
        sync_benchmark_visibilities(self.cfg.cache_dir, active_bench_refs)
        evict_inactive_private(self.cfg.cache_dir, active_bench_shas)
        self._prune_tracking({j.job_id for j in parsed_jobs}, now)
        for j in parsed_jobs:
            held = self._backoff.get(j.job_id)
            if held and held.fingerprint != job_fingerprint(j):
                log.info("job %s changed on the platform (schedule, eval config or pins); retrying it now", j.job_id)
                del self._backoff[j.job_id]
                self._transient.pop(j.job_id, None)

        job = next(
            (
                j
                for j in parsed_jobs
                if (j.submission_id, j.phase) not in flushed
                and not ((st := self._backoff.get(j.job_id)) and st.until > now)
                and not self.outbox.holds(j.submission_id, j.phase)
            ),
            None,
        )
        self._log_queue(parsed_jobs, flushed, now, job)
        if job is None:
            return False
        log.info(
            "job %s: %s/%s from %s on brain %s",
            job.job_id,
            job.challenge_id,
            job.phase,
            job.hotkey[:10],
            job.brain.id or job.brain.family,
        )
        try:
            outcome = self.runner.run(job)
        except TransientFetch as exc:
            attempts = self._transient.get(job.job_id, 0) + 1
            self._transient[job.job_id] = attempts
            if attempts < self.cfg.runtime.fetch_attempts:
                self._defer(job, exc.reason, 120.0 * attempts)
                return True
            failure = Unavailable(f"Hugging Face could not be reached in {attempts} tries")
            outcome = Outcome(
                job.submission_id,
                job.challenge_id,
                job.phase,
                failure.status,
                error=failure.reason,
                attestation=environment_attestation(job) or None,
            )
            held = getattr(exc, "joblog", None)
            if held is not None:
                held.note(f"giving up after {attempts} tries: {failure.reason}")
                outcome.log = held.text()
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

    def _read_targets(self) -> Any:
        try:
            return self.api.weight_targets()
        except ApiError as exc:
            raise ChainError(f"cannot read weight targets: {exc}") from exc

    def weights_once(self, raw: Any = None) -> dict[int, float]:
        """Set the weights from the platform's targets (``raw``, when the caller has just read them)."""
        assert self.chain is not None
        if raw is None:
            raw = self._read_targets()
        try:
            targets = parse_targets(raw)
        except TargetsError as exc:
            raise ChainError(f"weight targets are malformed: {exc}") from exc
        uids = self.chain.hotkey_uids()
        log.info("weight targets: leader_share=%.4f, %d leader(s), reward challenge=%s, %d podium entr%s; "
                 "metagraph has %d neuron(s)", targets.leader_share, len(targets.leaders),
                 targets.reward_challenge_id or "none", len(targets.podium),
                 "y" if len(targets.podium) == 1 else "ies", len(uids))
        for leader in targets.leaders:
            uid = uids.get(leader.hotkey)
            log.info("  leader of %s: %s -> %s", leader.challenge_id or "?", leader.hotkey,
                     f"uid {uid}" if uid is not None else "NOT in metagraph (share burns)")
        for place in targets.podium:
            uid = uids.get(place.hotkey)
            where = f"uid {uid}" if uid is not None else "NOT in metagraph"
            note = "" if place.published else " (unpublished: share burns)"
            log.info("  podium #%d: %s share=%.4f -> %s%s", place.place, place.hotkey, place.share, where, note)
        lane = dataset_lane_for(self.cfg.network, targets.dataset_reserve, enabled=targets.dataset_lane_enabled)
        vector = compute_weights(targets, uids, lane=lane)
        log.info(describe_lane(lane, uids, vector))
        if set(vector) <= {BURN_UID}:
            log.warning("nothing to reward (no leader or published podium hotkey is in the metagraph): "
                        "100%% of the weight goes to burn uid %d", BURN_UID)
        log.info("setting weights: %s", describe(vector))
        started = time.monotonic()
        self.chain.set_weights(vector)
        log.info("weights set OK: %d uid(s) in %.1fs", len(vector), time.monotonic() - started)
        return vector

    def weights_loop(self) -> None:
        """Read the public weight targets every ``WEIGHTS_POLL_S`` and set weights as soon as they change (a new
        leader, a period change, a podium published). Otherwise set them every ``weights.interval_s`` so a
        metagraph change is still picked up."""
        last_digest: str | None = None
        last_set: float | None = None
        while not self.stop.is_set():
            delay = WEIGHTS_POLL_S
            retry = min(self.cfg.weights_interval_s, WEIGHTS_RETRY_S)
            try:
                raw = self._read_targets()
                digest = targets_digest(raw)
                now = self._monotonic()
                changed = last_digest is not None and digest != last_digest
                if changed or last_set is None or now - last_set >= self.cfg.weights_interval_s:
                    if changed:
                        log.info("the weight targets changed on the platform; updating the weights now")
                    self.weights_once(raw)
                    last_digest, last_set = digest, now
                    log.info("next weight check in %.0fs; weights are refreshed at least every %.0fs",
                             delay, self.cfg.weights_interval_s)
            except RateLimited as exc:
                # Not a failure: weights were set recently (a restart, or another instance on this hotkey).
                # Sleep exactly until the chain allows it instead of polling every few minutes.
                if exc.retry_after_s is None:
                    delay = retry
                else:
                    delay = min(max(exc.retry_after_s + WEIGHTS_RATE_LIMIT_MARGIN_S, WEIGHTS_MIN_WAIT_S),
                                WEIGHTS_MAX_WAIT_S)
                log.info("weights were set recently and the chain rate-limits updates; next attempt in %.0fs (%s)",
                         delay, exc)
            except Exception as exc:
                delay = retry
                log.error("setting weights FAILED: %s (retrying in %.0fs)", exc, delay)
            self.stop.wait(delay)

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
