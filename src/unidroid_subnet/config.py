# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validator configuration: one YAML file, strictly parsed.

Unknown keys are errors, so a typo cannot silently turn off a safeguard. The file holds no secrets: the
wallet is read from ``~/.bittensor/wallets`` and a miner's Hugging Face token arrives with each job.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MODES = ("full", "weights")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_GITHUB = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$")
DEFAULT_IMAGE_PATTERN = r"^ghcr\.io/unidroid-ai/brain@sha256:[0-9a-f]{64}$"
DEFAULT_SANDBOX_IMAGE_PATTERN = r"^ghcr\.io/unidroid-ai/sandbox-[a-z][a-z0-9-]*@sha256:[0-9a-f]{64}$"


class ConfigError(ValueError):
    pass


def normalize_repo_url(url: object) -> str | None:
    """``https://github.com/<org>/<repo>`` in lower case without ``.git`` or a slash, else None.

    Only that shape is accepted: no other host, scheme, credentials, port, query or path. GitHub names are
    case-insensitive, so the lower-cased form is the key for pins.
    """
    if not isinstance(url, str):
        return None
    match = _GITHUB.match(url.strip())
    if match is None or match.group(2) in (".", ".."):
        return None
    return f"https://github.com/{match.group(1)}/{match.group(2)}".lower()


@dataclass(frozen=True)
class Pins:
    """Commits this validator trusts. The platform stores repository links without a commit."""

    eval_timeout_s: int
    brain_comm_repo: str
    brain_comm_commit: str
    repos: dict[str, str]  # normalized repository URL -> commit

    def commit_for(self, url: object) -> tuple[str, str] | None:
        """(normalized URL, commit) for a repository the job names, or None when it is not pinned."""
        normalized = normalize_repo_url(url)
        if normalized is None or normalized not in self.repos:
            return None
        return normalized, self.repos[normalized]


@dataclass(frozen=True)
class BrainSettings:
    image_pattern: str = DEFAULT_IMAGE_PATTERN
    memory: str = "64g"
    pids_limit: int = 4096
    replicas: int = 1
    check_timeout_s: int = 900
    pull_timeout_s: int = 3600


@dataclass(frozen=True)
class SandboxSettings:
    """The published sandbox image. A tag never runs: ``image`` is ``ghcr.io/unidroid-ai/sandbox-<engine>@sha256:…``."""

    image: str
    image_pattern: str = DEFAULT_SANDBOX_IMAGE_PATTERN
    memory: str = "32g"
    shm_size: str = "8g"
    pids_limit: int = 4096
    network: str = "none"  # change only to a restricted network you operate; the default has no network
    pull_timeout_s: int = 7200


@dataclass(frozen=True)
class RuntimeSettings:
    work_dir: Path
    host_work_dir: Path | None = None  # the Docker host's path of work_dir, when this process is in a container
    gpus: str = "all"  # passed to `docker run --gpus`; for several devices write '"device=0,1"'
    max_weights_gb: float = 100.0
    min_free_gb: float = 200.0
    fetch_attempts: int = 4  # Hugging Face unreachable this many times in a row becomes `unavailable`


@dataclass(frozen=True)
class Config:
    api_url: str
    api_timeout_s: float
    wallet_name: str
    wallet_hotkey: str
    wallet_path: str | None
    network: str
    netuid: int
    mode: str
    poll_interval_s: float
    jobs_limit: int
    weights_interval_s: float
    runtime: RuntimeSettings
    brain: BrainSettings
    sandbox: SandboxSettings
    pins: Pins
    extra: dict[str, Any] = field(default_factory=dict)
    api_key: str | None = field(default=None, repr=False)  # api.key, or UNIDROID_API_KEY

    @property
    def cache_dir(self) -> Path:
        return self.runtime.work_dir / "cache"

    @property
    def jobs_dir(self) -> Path:
        return self.runtime.work_dir / "jobs"


# ---------------------------------------------------------------- parsing

def _take(data: object, where: str, allowed: tuple[str, ...]) -> dict[str, Any]:
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where} must be a mapping")
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {', '.join(map(str, unknown))}")
    return data


def _number(value: object, where: str, *, minimum: float, integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number")
    if integer and int(value) != value:
        raise ConfigError(f"{where} must be a whole number")
    if value < minimum:
        raise ConfigError(f"{where} must be at least {minimum}")
    return int(value) if integer else float(value)


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be a non-empty string")
    return value.strip()


def _commit(value: object, where: str) -> str:
    if not isinstance(value, str) or not _HEX40.match(value):
        raise ConfigError(f"{where} must be a full 40-character lowercase commit sha")
    return value


def parse_pins(data: object) -> Pins:
    raw = _take(data, "pins", ("eval_timeout_s", "brain_comm_repo", "brain_comm_commit", "repos"))
    for required in ("brain_comm_commit", "repos"):
        if required not in raw:
            raise ConfigError(f"pins.{required} is required")
    brain_comm_repo = normalize_repo_url(raw.get("brain_comm_repo", "https://github.com/Unidroid-AI/brain-comm"))
    if brain_comm_repo is None:
        raise ConfigError("pins.brain_comm_repo must be https://github.com/<org>/<repo>")
    repos_raw = raw["repos"]
    if not isinstance(repos_raw, dict) or not repos_raw:
        raise ConfigError("pins.repos must map each task_repo and eval_repo URL to a commit")
    repos: dict[str, str] = {}
    for url, commit in repos_raw.items():
        normalized = normalize_repo_url(url)
        if normalized is None:
            raise ConfigError(f"pins.repos: {url!r} must be https://github.com/<org>/<repo>")
        if normalized in repos:
            raise ConfigError(f"pins.repos: {url!r} is listed twice")
        repos[normalized] = _commit(commit, f"pins.repos[{url}]")
    return Pins(
        eval_timeout_s=int(_number(raw.get("eval_timeout_s", 7200), "pins.eval_timeout_s", minimum=60, integer=True)),
        brain_comm_repo=brain_comm_repo,
        brain_comm_commit=_commit(raw["brain_comm_commit"], "pins.brain_comm_commit"),
        repos=repos,
    )


def parse_config(data: object) -> Config:
    top = _take(data, "config", ("api", "wallet", "chain", "mode", "polling", "weights", "runtime", "brain",
                                 "sandbox", "pins"))
    api = _take(top.get("api"), "api", ("url", "timeout_s", "key"))
    wallet = _take(top.get("wallet"), "wallet", ("name", "hotkey", "path"))
    chain = _take(top.get("chain"), "chain", ("network", "netuid"))
    polling = _take(top.get("polling"), "polling", ("interval_s", "jobs_limit"))
    weights = _take(top.get("weights"), "weights", ("interval_s",))
    runtime = _take(top.get("runtime"), "runtime", ("work_dir", "host_work_dir", "gpus", "max_weights_gb",
                                                    "min_free_gb", "fetch_attempts"))
    brain = _take(top.get("brain"), "brain", ("image_pattern", "memory", "pids_limit", "replicas",
                                              "check_timeout_s", "pull_timeout_s"))
    sandbox = _take(top.get("sandbox"), "sandbox", ("image", "image_pattern", "memory", "shm_size", "pids_limit",
                                                   "network", "pull_timeout_s"))

    mode = top.get("mode", "full")
    if mode not in MODES:
        raise ConfigError(f"mode must be one of {', '.join(MODES)}")
    if "netuid" not in chain:
        raise ConfigError("chain.netuid is required: it must be the subnet the platform serves")
    if "work_dir" not in runtime:
        raise ConfigError("runtime.work_dir is required")
    host_work = runtime.get("host_work_dir")

    pattern = brain.get("image_pattern", DEFAULT_IMAGE_PATTERN)
    try:
        re.compile(pattern)
    except (re.error, TypeError) as exc:
        raise ConfigError(f"brain.image_pattern is not a regular expression: {exc}") from exc
    sandbox_pattern = sandbox.get("image_pattern", DEFAULT_SANDBOX_IMAGE_PATTERN)
    if not isinstance(sandbox_pattern, str) or not sandbox_pattern.strip():
        raise ConfigError("sandbox.image_pattern must be a non-empty string")
    try:
        sandbox_re = re.compile(sandbox_pattern)
    except re.error as exc:
        raise ConfigError(f"sandbox.image_pattern is not a regular expression: {exc}") from exc
    if "image" not in sandbox:
        raise ConfigError("sandbox.image is required")
    sandbox_image = _text(sandbox["image"], "sandbox.image")
    if sandbox_re.fullmatch(sandbox_image) is None:
        raise ConfigError("sandbox.image must be pinned by digest (ghcr.io/unidroid-ai/sandbox-<engine>@sha256:...)")

    return Config(
        api_url=_text(api.get("url", "https://api.unidroid.ai"), "api.url").rstrip("/"),
        api_timeout_s=_number(api.get("timeout_s", 60), "api.timeout_s", minimum=1),
        api_key=_text(api["key"], "api.key") if api.get("key") else None,
        wallet_name=_text(wallet.get("name", "default"), "wallet.name"),
        wallet_hotkey=_text(wallet.get("hotkey", "default"), "wallet.hotkey"),
        wallet_path=_text(wallet["path"], "wallet.path") if wallet.get("path") else None,
        network=_text(chain.get("network", "finney"), "chain.network"),
        netuid=int(_number(chain["netuid"], "chain.netuid", minimum=0, integer=True)),
        mode=mode,
        poll_interval_s=_number(polling.get("interval_s", 60), "polling.interval_s", minimum=5),
        jobs_limit=int(_number(polling.get("jobs_limit", 5), "polling.jobs_limit", minimum=1, integer=True)),
        weights_interval_s=_number(weights.get("interval_s", 1800), "weights.interval_s", minimum=60),
        runtime=RuntimeSettings(
            work_dir=Path(_text(runtime["work_dir"], "runtime.work_dir")),
            host_work_dir=Path(_text(host_work, "runtime.host_work_dir")) if host_work else None,
            gpus=_text(runtime.get("gpus", "all"), "runtime.gpus"),
            max_weights_gb=_number(runtime.get("max_weights_gb", 100.0), "runtime.max_weights_gb", minimum=0.1),
            min_free_gb=_number(runtime.get("min_free_gb", 200.0), "runtime.min_free_gb", minimum=0),
            fetch_attempts=int(_number(runtime.get("fetch_attempts", 4), "runtime.fetch_attempts", minimum=1,
                                       integer=True)),
        ),
        brain=BrainSettings(
            image_pattern=pattern,
            memory=_text(brain.get("memory", "64g"), "brain.memory"),
            pids_limit=int(_number(brain.get("pids_limit", 4096), "brain.pids_limit", minimum=64, integer=True)),
            replicas=int(_number(brain.get("replicas", 1), "brain.replicas", minimum=1, integer=True)),
            check_timeout_s=int(_number(brain.get("check_timeout_s", 900), "brain.check_timeout_s", minimum=30,
                                        integer=True)),
            pull_timeout_s=int(_number(brain.get("pull_timeout_s", 3600), "brain.pull_timeout_s", minimum=60,
                                       integer=True)),
        ),
        sandbox=SandboxSettings(
            image=sandbox_image,
            image_pattern=sandbox_pattern,
            memory=_text(sandbox.get("memory", "32g"), "sandbox.memory"),
            shm_size=_text(sandbox.get("shm_size", "8g"), "sandbox.shm_size"),
            pids_limit=int(_number(sandbox.get("pids_limit", 4096), "sandbox.pids_limit", minimum=64, integer=True)),
            network=_text(sandbox.get("network", "none"), "sandbox.network"),
            pull_timeout_s=int(_number(sandbox.get("pull_timeout_s", 7200), "sandbox.pull_timeout_s", minimum=60,
                                       integer=True)),
        ),
        pins=parse_pins(top.get("pins")),
    )


def load_config(path: str | Path) -> Config:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    return parse_config(data)
