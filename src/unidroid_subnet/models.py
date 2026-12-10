# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Domain models and pure parsers: queue jobs, eval configs, evaluation results, and outcomes."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from unidroid_subnet import protocol
from unidroid_subnet.config import normalize_repo_url
from unidroid_subnet.errors import Deferred, Failed

PHASES = ("public", "private")

DEFAULT_CONNECT_WAIT_S = 120  # brain-comm's default for brain.connect_wait_s
MAX_CONNECT_WAIT_S = 3600
_SOCKET_DIR = re.compile(r"^/run/[A-Za-z0-9._-]{1,64}$")
_BENCHMARK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_METRIC_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_FORBIDDEN_METRIC_KEYS = frozenset({"scene", "scenes", "scene_names", "seeds", "tasks", "per_task", "episodes_detail"})

MAX_RESULT_BYTES = 8 * 1024 * 1024
DEFAULT_EVALUATOR_NAME = "isaac-eval"
_SLACK = 1e-9


# ---------------------------------------------------------------- queue jobs

@dataclass(frozen=True)
class BrainRef:
    id: str
    family: str
    image: str
    submission_mode: str
    submission_code: bool
    max_gpu_mem_gb: float | None


@dataclass(frozen=True)
class BundleRef:
    url: str = field(repr=False)
    sha256: str
    size_bytes: int
    agent_yaml_sha256: str
    weights_digest: str


@dataclass(frozen=True)
class BenchmarkRef:
    benchmark_id: str
    sha256: str
    size_bytes: int
    source: str
    visibility: str = ""


@dataclass(frozen=True)
class Job:
    job_id: str
    submission_id: int
    challenge_id: str
    phase: str
    hotkey: str
    hf_repo: str
    commit_sha: str
    hf_token: str | None = field(repr=False)
    brain: BrainRef
    task_repo: str
    eval_repo: str
    eval_config: str
    benchmarks: tuple[BenchmarkRef, ...]
    bundle: BundleRef | None
    payload: dict[str, Any] = field(repr=False)
    task_commit: str = ""
    eval_commit: str = ""
    sandbox_image: str = ""
    manifest_hash: str = ""
    signature: str = field(default="", repr=False)
    config_sha256: str = ""
    deadline: str = ""  # when the job's phase ends (ISO 8601); it moves when an admin edits the schedule


def _str(raw: dict[str, Any], key: str, where: str = "job") -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise Deferred(f"{where} has no '{key}'")
    return value


def needs_grant(job: Job) -> bool:
    """True for a queue entry: it has a bundle but no link to download it yet."""
    return job.bundle is not None and not job.bundle.url


def with_grant(job: Job, grant: object) -> Job:
    """``job`` with the secrets ``fetch`` returned: the miner's token and the bundle link."""
    if not isinstance(grant, dict) or job.bundle is None:
        raise Deferred(f"job {job.job_id}: the fetch response is not usable")
    ref = grant.get("bundle")
    if not isinstance(ref, dict) or not isinstance(ref.get("url"), str) or not ref["url"]:
        raise Deferred(f"job {job.job_id}: the fetch response has no bundle link")
    if grant.get("submission_id") != job.submission_id:
        raise Deferred(f"job {job.job_id}: the fetch response is for another submission")
    for key in ("sha256", "agent_yaml_sha256", "weights_digest"):
        if str(ref.get(key) or "").lower() != getattr(job.bundle, key):
            raise Deferred(f"job {job.job_id}: the fetched bundle's '{key}' differs from the queue's")
    token = grant.get("hf_token")
    return replace(
        job,
        hf_token=token if isinstance(token, str) and token else None,
        bundle=replace(job.bundle, url=ref["url"]),
    )


def parse_job(raw: object) -> Job:
    """Validate one entry of the queue. A malformed job is the platform's problem, so it raises ``Deferred``."""
    if not isinstance(raw, dict):
        raise Deferred("a job is not an object")
    job_id = _str(raw, "job_id")
    submission_id = raw.get("submission_id")
    if isinstance(submission_id, bool) or not isinstance(submission_id, int):
        raise Deferred(f"job {job_id} has no integer 'submission_id'")
    phase = raw.get("phase")
    if phase not in PHASES:
        raise Deferred(f"job {job_id} has an unknown phase")
    brain_raw = raw.get("brain")
    if not isinstance(brain_raw, dict):
        raise Deferred(f"job {job_id} has no brain")
    max_mem = brain_raw.get("max_gpu_mem_gb")
    brain = BrainRef(
        id=str(brain_raw.get("id") or ""),
        family=str(brain_raw.get("family") or raw.get("model_family") or ""),
        image=_str(brain_raw, "image", f"job {job_id} brain"),
        submission_mode=str(brain_raw.get("submission_mode") or "bundle"),
        submission_code=bool(brain_raw.get("submission_code")),
        max_gpu_mem_gb=float(max_mem) if isinstance(max_mem, (int, float)) and not isinstance(max_mem, bool) else None,
    )
    benchmarks = []
    for item in raw.get("benchmarks") or []:
        if not isinstance(item, dict) or not isinstance(item.get("benchmark_id"), str):
            raise Deferred(f"job {job_id} has a malformed benchmark entry")
        size = item.get("size_bytes")
        benchmarks.append(BenchmarkRef(
            benchmark_id=item["benchmark_id"],
            sha256=str(item.get("sha256") or "").lower(),
            size_bytes=int(size) if isinstance(size, int) and not isinstance(size, bool) else 0,
            source=str(item.get("source") or ""),
            visibility=str(item.get("visibility") or ""),
        ))
    bundle = None
    bundle_raw = raw.get("bundle")
    if isinstance(bundle_raw, dict):
        size = bundle_raw.get("size_bytes")
        bundle = BundleRef(
            url=str(bundle_raw.get("url") or ""),
            sha256=str(bundle_raw.get("sha256") or "").lower(),
            size_bytes=int(size) if isinstance(size, int) and not isinstance(size, bool) else 0,
            agent_yaml_sha256=str(bundle_raw.get("agent_yaml_sha256") or "").lower(),
            weights_digest=str(bundle_raw.get("weights_digest") or "").lower(),
        )
    token = raw.get("hf_token")
    payload = raw.get("payload")
    payload_dict = payload if isinstance(payload, dict) else {}
    eval_config = _str(raw, "eval_config")
    raw_cfg_hash = raw.get("config_sha256")
    config_sha256 = (
        raw_cfg_hash.lower()
        if isinstance(raw_cfg_hash, str) and raw_cfg_hash
        else protocol.sha256_hex(eval_config.encode("utf-8"))
    )
    raw_manifest = raw.get("manifest_hash") or payload_dict.get("manifest_hash") or ""
    raw_sig = raw.get("signature")
    return Job(
        job_id=job_id,
        submission_id=submission_id,
        challenge_id=_str(raw, "challenge_id"),
        phase=phase,
        hotkey=_str(raw, "hotkey"),
        hf_repo=_str(raw, "hf_repo"),
        commit_sha=_str(raw, "commit_sha"),
        hf_token=token if isinstance(token, str) and token else None,
        brain=brain,
        task_repo=str(raw.get("task_repo") or ""),
        eval_repo=str(raw.get("eval_repo") or ""),
        eval_config=eval_config,
        benchmarks=tuple(benchmarks),
        bundle=bundle,
        payload=payload_dict,
        task_commit=str(raw.get("task_commit") or ""),
        eval_commit=str(raw.get("eval_commit") or ""),
        sandbox_image=str(raw.get("sandbox_image") or ""),
        manifest_hash=str(raw_manifest).lower() if isinstance(raw_manifest, str) else "",
        signature=raw_sig if isinstance(raw_sig, str) else "",
        config_sha256=config_sha256,
        deadline=str(raw.get("deadline") or ""),
    )


def _job_benchmark_sha256(job: Job) -> str:
    """Digest of the benchmark bundle selected by ``job.eval_config``, when listed in ``job.benchmarks``."""
    try:
        env_id = parse_eval_config(job.eval_config).benchmark_env_id
    except Deferred:
        env_id = ""
    if env_id:
        for bench in job.benchmarks:
            if bench.benchmark_id == env_id and len(bench.sha256) == 64:
                return bench.sha256
    if len(job.benchmarks) == 1 and len(job.benchmarks[0].sha256) == 64:
        return job.benchmarks[0].sha256
    return ""


def environment_attestation(job: Job) -> dict[str, str]:
    """Challenge-environment pins, config, and benchmark digest bound on every result status (PROTOCOL.md section 6)."""
    pairs = (
        ("config_sha256", job.config_sha256),
        ("benchmark_sha256", _job_benchmark_sha256(job)),
        ("task_commit", job.task_commit),
        ("eval_commit", job.eval_commit),
        ("sandbox_image", job.sandbox_image),
        ("brain_image", job.brain.image),
    )
    return {k: v for k, v in pairs if v}


# ---------------------------------------------------------------- eval_config

@dataclass(frozen=True)
class EvalView:
    """Fields the brain/sandbox split reads from ``eval_config`` (mounted unchanged into the sandbox)."""

    benchmark_env_id: str
    socket_dir: str
    connect_wait_s: float


def _positive_int(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


def _positive_float(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def parse_eval_config(text: str) -> EvalView:
    """Read the fields the split depends on. A malformed YAML is the platform's problem (``Deferred``)."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise Deferred(f"eval_config is not valid YAML: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise Deferred("eval_config is not a mapping")
    if data.get("runtime") != "brain":
        raise Deferred("eval_config must set 'runtime: brain'; this validator runs brain evaluations only")
    env_id = data.get("benchmark_env_id")
    if not isinstance(env_id, str) or not _BENCHMARK_ID.match(env_id):
        raise Deferred("eval_config needs a valid 'benchmark_env_id'")
    for key in ("num_episodes", "max_episode_steps", "num_envs"):
        if data.get(key) is not None and not _positive_int(data[key]):
            raise Deferred(f"eval_config {key} must be a positive integer")
    for key in ("max_episode_time_s", "timeout_seconds"):
        if data.get(key) is not None and not _positive_float(data[key]):
            raise Deferred(f"eval_config {key} must be a positive number")
    if data.get("category") is not None and data["category"] not in ("navigation", "manipulation"):
        raise Deferred("eval_config category must be 'navigation' or 'manipulation'")
    brain = data.get("brain")
    if not isinstance(brain, dict):
        raise Deferred("eval_config needs a 'brain' section")
    socket_dir = brain.get("socket_dir")
    if not isinstance(socket_dir, str) or not _SOCKET_DIR.match(socket_dir) or socket_dir.split("/")[-1] in (".", ".."):
        raise Deferred("eval_config brain.socket_dir must be /run/<name>")
    if "step_timeout_s" in brain and not _positive_float(brain["step_timeout_s"]):
        raise Deferred("eval_config brain.step_timeout_s must be a positive number")
    if "open_loop_horizon" in brain and not _positive_int(brain["open_loop_horizon"]):
        raise Deferred("eval_config brain.open_loop_horizon must be a positive integer")
    if "placement" in brain and brain["placement"] not in ("paired", "split"):
        raise Deferred("eval_config brain.placement must be 'paired' or 'split'")
    wait = brain.get("connect_wait_s", DEFAULT_CONNECT_WAIT_S)
    if not _positive_float(wait):
        raise Deferred("eval_config brain.connect_wait_s must be a positive number")
    return EvalView(env_id, socket_dir, min(float(wait), MAX_CONNECT_WAIT_S))


# ---------------------------------------------------------------- evaluation results & outcomes

def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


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


def score_of(evaluation: dict[str, Any]) -> float:
    """The score, a finite number in [0, 1]. Tiny floating-point rounding noise is clamped."""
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


def _evaluator_info(evaluation: dict[str, Any], eval_repo: str, evaluator_version: str) -> dict[str, str]:
    normalized = normalize_repo_url(eval_repo)
    default_name = normalized.rsplit("/", 1)[-1] if normalized else DEFAULT_EVALUATOR_NAME
    raw = evaluation.get("evaluator")
    if isinstance(raw, dict):
        raw_name = raw.get("name")
        raw_ver = raw.get("version")
        name = raw_name.strip()[:120] if isinstance(raw_name, str) and raw_name.strip() else default_name
        ver = raw_ver.strip()[:120] if isinstance(raw_ver, str) and raw_ver.strip() else evaluator_version
        return {"name": name, "version": ver}
    return {"name": default_name, "version": evaluator_version}


def _extract_metrics(evaluation: dict[str, Any]) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {}
    metadata = evaluation.get("metadata")
    if isinstance(metadata, dict):
        rate = metadata.get("success_rate")
        if _is_number(rate) and 0.0 <= float(rate) <= 1.0:
            metrics["success_rate"] = float(rate)
        episodes = metadata.get("total_episodes")
        if _is_number(episodes) and float(episodes) >= 0 and int(episodes) == episodes:
            metrics["episodes"] = int(episodes)
    raw_metrics = evaluation.get("metrics")
    if isinstance(raw_metrics, dict):
        for key, val in raw_metrics.items():
            if not isinstance(key, str) or not _METRIC_KEY.match(key) or key in _FORBIDDEN_METRIC_KEYS:
                continue
            if not _is_number(val):
                continue
            if key == "success_rate":
                if 0.0 <= float(val) <= 1.0:
                    metrics["success_rate"] = float(val)
            elif key in ("episodes", "total_episodes"):
                if float(val) >= 0 and int(val) == val:
                    metrics["episodes"] = int(val)
            else:
                metrics[key] = int(val) if isinstance(val, int) else float(val)
    return metrics


AXES_VERSION = 1
AXIS_KEYS = ("skill", "horizon", "clutter", "scene", "instruction", "layout")
AXIS_LEVEL = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
MAX_AXIS_LEVELS = 16
MIN_AXIS_LEVEL_EPISODES = 5
"""Hard floor on the episodes behind a reported level, whatever ``min_axis_episodes`` the eval config sets."""
MAX_AXES_BYTES = 16 * 1024
_Z95 = 1.959963984540054


def _wilson(successes: int, episodes: int) -> tuple[float, float]:
    p = successes / episodes
    denominator = 1.0 + _Z95 * _Z95 / episodes
    centre = (p + _Z95 * _Z95 / (2.0 * episodes)) / denominator
    margin = _Z95 * math.sqrt(p * (1.0 - p) / episodes + _Z95 * _Z95 / (4.0 * episodes * episodes)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _whole(value: object) -> int | None:
    if _is_number(value) and float(value) >= 0 and int(value) == value:
        return int(value)
    return None


def _axis_stats(raw: object, floor: int) -> dict[str, float | int] | None:
    """One level (or the overall row), recomputed from its counts. None when anything is off."""
    if not isinstance(raw, dict):
        return None
    episodes, successes = _whole(raw.get("episodes")), _whole(raw.get("successes"))
    if episodes is None or successes is None or episodes < floor or successes > episodes:
        return None
    low, high = _wilson(successes, episodes)
    stats: dict[str, float | int] = {
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes,
        "ci_low": low,
        "ci_high": high,
    }
    for key in ("mean_score", "progress"):
        value = raw.get(key)
        if value is None:
            continue
        if not _is_number(value) or not 0.0 <= float(value) <= 1.0 + _SLACK:
            return None
        stats[key] = min(1.0, float(value))
    return stats


def _extract_axes(evaluation: dict[str, Any]) -> dict[str, Any] | None:
    """The per-axis block of ``metadata.axes``, rebuilt from validated counts, or None.

    The block is aggregate-only and informational, so anything unexpected drops all of it and never fails the
    result. Only the known axes are kept, each level is a short slug backed by at least
    ``MIN_AXIS_LEVEL_EPISODES`` episodes, no axis covers more episodes than the run had, and the success rate
    and interval are recomputed from the counts instead of trusted.
    """
    metadata = evaluation.get("metadata")
    raw = metadata.get("axes") if isinstance(metadata, dict) else None
    if not isinstance(raw, dict) or raw.get("version") != AXES_VERSION:
        return None
    min_episodes = _whole(raw.get("min_episodes"))
    if min_episodes is None or min_episodes < 1:
        return None
    floor = max(min_episodes, MIN_AXIS_LEVEL_EPISODES)
    overall = _axis_stats(raw.get("overall"), 1)
    total = _extract_metrics(evaluation).get("episodes")
    if overall is None or (total is not None and overall["episodes"] != total):
        return None
    raw_axes = raw.get("by_axis")
    if not isinstance(raw_axes, dict) or not raw_axes or len(raw_axes) > len(AXIS_KEYS):
        return None
    by_axis: dict[str, dict[str, Any]] = {}
    for axis in AXIS_KEYS:
        if axis not in raw_axes:
            continue
        raw_levels = raw_axes[axis]
        if not isinstance(raw_levels, dict) or not 2 <= len(raw_levels) <= MAX_AXIS_LEVELS:
            return None
        levels: dict[str, Any] = {}
        for level, raw_stats in raw_levels.items():
            stats = _axis_stats(raw_stats, floor)
            if not isinstance(level, str) or not AXIS_LEVEL.match(level) or stats is None:
                return None
            levels[level] = stats
        if sum(stats["episodes"] for stats in levels.values()) > overall["episodes"]:
            return None
        by_axis[axis] = levels
    if set(raw_axes) - set(AXIS_KEYS) or not by_axis:
        return None
    block = {"version": AXES_VERSION, "min_episodes": min_episodes, "overall": overall, "by_axis": by_axis}
    if len(json.dumps(block)) > MAX_AXES_BYTES:
        return None
    return block


def build_results(
    evaluation: dict[str, Any],
    attestation: dict[str, str],
    *,
    evaluator_version: str,
    eval_repo: str = "",
) -> tuple[dict[str, Any], float]:
    """(results, score). Engine-agnostic: supports IsaacLab ``metadata`` and MuJoCo/custom ``metrics``.

    ``results["axes"]`` (success per axis level) is present only when the evaluator reported a valid block."""
    score = score_of(evaluation)
    results: dict[str, Any] = {
        "schema_version": 1,
        "score": score,
        "metrics": _extract_metrics(evaluation),
        "evaluator": _evaluator_info(evaluation, eval_repo, evaluator_version),
        "attestation": dict(attestation),
    }
    axes = _extract_axes(evaluation)
    if axes is not None:
        results["axes"] = axes
    return results, score


def results_digest(results: dict[str, Any]) -> str:
    return protocol.results_sha256(results)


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
    attestation: dict[str, str] | None = field(default=None)
    # The validator's full log of the job (sanitized). Posted for every status; only platform admins can read it.
    log: str | None = field(default=None)
    # The sandbox's output files (sanitized text by name), posted for every status. The platform shows
    # ``summary.txt`` to everyone and the rest to admins only.
    artifacts: dict[str, str] | None = field(default=None)

    def to_json(self) -> dict[str, Any]:
        return {
            "submission_id": self.submission_id,
            "challenge_id": self.challenge_id,
            "phase": self.phase,
            "status": self.status,
            "score": self.score,
            "results": self.results,
            "results_sha256": self.results_sha256,
            "error": self.error,
            "attestation": self.attestation,
            "log": self.log,
            "artifacts": self.artifacts,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Outcome:
        raw_att = data.get("attestation")
        att = {str(k): str(v) for k, v in raw_att.items()} if isinstance(raw_att, dict) else None
        raw_files = data.get("artifacts")
        files = {str(k): v for k, v in raw_files.items() if isinstance(v, str)} if isinstance(raw_files, dict) else None
        return cls(
            int(data["submission_id"]),
            str(data["challenge_id"]),
            str(data["phase"]),
            str(data["status"]),
            data.get("score"),
            data.get("results"),
            data.get("results_sha256"),
            data.get("error"),
            att,
            data["log"] if isinstance(data.get("log"), str) else None,
            files or None,
        )
