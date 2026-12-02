# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validator configuration: the UNIDROID_* environment variables, which Compose fills from ``.env``.

``parse_config`` rejects unknown keys in the nested form, so a typo cannot silently turn off a safeguard.
The wallet is read from ``~/.bittensor/wallets`` and a miner's Hugging Face token arrives with each job.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from unidroid_subnet.clients.chain import DATASET_RESERVE_DEFAULT

MODES = ("full", "weights")
WORK_DIR_ENV = "UNIDROID_WORK_DIR"
DEFAULT_WORK_DIR = "/var/lib/unidroid-validator"

_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_GITHUB = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$")
DEFAULT_IMAGE_PATTERN = r"^ghcr\.io/unidroid-ai/brain@sha256:[0-9a-f]{64}$"
DEFAULT_SANDBOX_IMAGE_PATTERN = r"^ghcr\.io/unidroid-ai/sandbox-[a-z][a-z0-9-]*@sha256:[0-9a-f]{64}$"
# The egress proxy image is pinned by digest, like the sandbox's. A tag or another repository is refused.
EGRESS_PROXY_IMAGE_PATTERN = r"^ghcr\.io/unidroid-ai/egress-proxy@sha256:[0-9a-f]{64}$"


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
    """Limits on one evaluation. Commits and the sandbox image are not here: each challenge carries its own."""

    eval_timeout_s: int


@dataclass(frozen=True)
class RepoSettings:
    """Which GitHub organisations a challenge may name. Empty: any ``https://github.com/<org>/<repo>``."""

    allowed_orgs: tuple[str, ...] = ()

    def allows(self, normalized_url: str) -> bool:
        if not self.allowed_orgs:
            return True
        return normalized_url.removeprefix("https://github.com/").split("/", 1)[0] in self.allowed_orgs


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
    """Limits for the sandbox. The image is the challenge's: it must match ``image_pattern`` and carry its digest."""

    image_pattern: str = DEFAULT_SANDBOX_IMAGE_PATTERN
    memory: str = "32g"
    shm_size: str = "8g"
    pids_limit: int = 4096
    network: str = "none"  # change only to a restricted network you operate; the default has no network
    pull_timeout_s: int = 7200
    # With ``network`` left at "none" and an image here, the sandbox reaches only the hosts the platform lists, through
    # a proxy this validator starts for each evaluation (engine/egress.py). Empty keeps the sandbox offline.
    egress_proxy_image: str = ""
    egress_uplink: str = "bridge"  # the Docker network the proxy reaches the internet through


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
    repos: RepoSettings
    pins: Pins
    extra: dict[str, Any] = field(default_factory=dict)
    api_key: str | None = field(default=None, repr=False)  # api.key
    # Share of miner emission for the dataset lane, as configured. The weights clamp it to 0.50-0.70, and the lane
    # exists only on networks that have a vault hotkey pinned in clients/chain.py (VAULT_HOTKEYS).
    dataset_reserve: float = DATASET_RESERVE_DEFAULT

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


def _reserve(value: object) -> float:
    """A fraction in [0, 1]. The weights clamp it to the allowed band, so 0.9 is read as the upper bound."""
    number = _number(value, "weights.dataset_reserve", minimum=0.0)
    if number > 1.0:
        raise ConfigError("weights.dataset_reserve is a fraction of miner emission, between 0 and 1")
    return number


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be a non-empty string")
    return value.strip()


def is_commit(value: object) -> bool:
    """A full 40-character lowercase commit SHA. A branch, tag or short SHA is not a pin."""
    return isinstance(value, str) and _HEX40.match(value) is not None


def parse_pins(data: object) -> Pins:
    raw = _take(data, "pins", ("eval_timeout_s",))
    return Pins(eval_timeout_s=int(_number(raw.get("eval_timeout_s", 7200), "pins.eval_timeout_s", minimum=60,
                                           integer=True)))


def parse_repos(data: object) -> RepoSettings:
    raw = _take(data, "repos", ("allowed_orgs",))
    orgs = raw.get("allowed_orgs") or []
    if not isinstance(orgs, list) or not all(isinstance(o, str) and o.strip() for o in orgs):
        raise ConfigError("repos.allowed_orgs must be a list of GitHub organisation names")
    return RepoSettings(allowed_orgs=tuple(sorted({o.strip().lower() for o in orgs})))


# The environment is the only configuration. Each setting is UNIDROID_<SECTION>_<KEY>: UNIDROID_API_KEY,
# UNIDROID_CHAIN_NETUID, UNIDROID_SANDBOX_NETWORK, ... Exceptions: UNIDROID_MODE is `mode`, UNIDROID_WORK_DIR is
# `runtime.work_dir` (Compose also mounts it) and UNIDROID_REPOS_ALLOWED_ORGS is a comma-separated list.
_ENV_SETTINGS: dict[str, dict[str, type]] = {
    "api": {"url": str, "timeout_s": float, "key": str},
    "wallet": {"name": str, "hotkey": str, "path": str},
    "chain": {"network": str, "netuid": int},
    "polling": {"interval_s": float, "jobs_limit": int},
    "weights": {"interval_s": float, "dataset_reserve": float},
    "runtime": {"host_work_dir": str, "gpus": str, "max_weights_gb": float, "min_free_gb": float,
                "fetch_attempts": int},
    "brain": {"image_pattern": str, "memory": str, "pids_limit": int, "replicas": int, "check_timeout_s": int,
              "pull_timeout_s": int},
    "sandbox": {"image_pattern": str, "memory": str, "shm_size": str, "pids_limit": int, "network": str,
                "pull_timeout_s": int, "egress_proxy_image": str, "egress_uplink": str},
    "pins": {"eval_timeout_s": int},
}


def settings_from_env(env: Mapping[str, str]) -> dict[str, Any]:
    """The nested settings that the UNIDROID_* variables in ``env`` give. Unset or blank variables are skipped."""
    merged: dict[str, Any] = {}

    def put(section: str | None, key: str, value: object) -> None:
        target = merged if section is None else merged.setdefault(section, {})
        target[key] = value

    if (mode := (env.get("UNIDROID_MODE") or "").strip()):
        put(None, "mode", mode)
    if (work_dir := (env.get(WORK_DIR_ENV) or "").strip()):
        put("runtime", "work_dir", work_dir)
    for section, keys in _ENV_SETTINGS.items():
        for key, kind in keys.items():
            name = f"UNIDROID_{section}_{key}".upper()
            raw = (env.get(name) or "").strip()
            if not raw:
                continue
            try:
                value: object = raw if kind is str else (int(raw) if kind is int else float(raw))
            except ValueError:
                raise ConfigError(f"{name} must be a {'whole number' if kind is int else 'number'}") from None
            put(section, key, value)
    if (orgs := (env.get("UNIDROID_REPOS_ALLOWED_ORGS") or "").strip()):
        put("repos", "allowed_orgs", [o.strip() for o in orgs.split(",") if o.strip()])
    return merged

def parse_config(data: object) -> Config:
    top = _take(data, "config", ("api", "wallet", "chain", "mode", "polling", "weights", "runtime", "brain",
                                 "sandbox", "repos", "pins"))
    api = _take(top.get("api"), "api", ("url", "timeout_s", "key"))
    wallet = _take(top.get("wallet"), "wallet", ("name", "hotkey", "path"))
    chain = _take(top.get("chain"), "chain", ("network", "netuid"))
    polling = _take(top.get("polling"), "polling", ("interval_s", "jobs_limit"))
    weights = _take(top.get("weights"), "weights", ("interval_s", "dataset_reserve"))
    runtime = _take(top.get("runtime"), "runtime", ("work_dir", "host_work_dir", "gpus", "max_weights_gb",
                                                    "min_free_gb", "fetch_attempts"))
    brain = _take(top.get("brain"), "brain", ("image_pattern", "memory", "pids_limit", "replicas",
                                              "check_timeout_s", "pull_timeout_s"))
    sandbox = _take(top.get("sandbox"), "sandbox", ("image_pattern", "memory", "shm_size", "pids_limit",
                                                   "network", "pull_timeout_s", "egress_proxy_image",
                                                   "egress_uplink"))

    mode = top.get("mode", "full")
    if mode not in MODES:
        raise ConfigError(f"mode must be one of {', '.join(MODES)}")
    if "netuid" not in chain:
        raise ConfigError("chain.netuid is required: it must be the subnet the platform serves")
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
        re.compile(sandbox_pattern)
    except re.error as exc:
        raise ConfigError(f"sandbox.image_pattern is not a regular expression: {exc}") from exc
    uplink = _text(sandbox.get("egress_uplink", "bridge"), "sandbox.egress_uplink")
    if uplink in ("host", "none") or uplink.startswith("container:"):
        raise ConfigError("sandbox.egress_uplink must be a Docker network the proxy can reach the internet through")
    egress_image = str(sandbox.get("egress_proxy_image") or "").strip()
    if egress_image and re.fullmatch(EGRESS_PROXY_IMAGE_PATTERN, egress_image) is None:
        raise ConfigError("sandbox.egress_proxy_image must be ghcr.io/unidroid-ai/egress-proxy@sha256:<digest>")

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
        dataset_reserve=_reserve(weights.get("dataset_reserve", DATASET_RESERVE_DEFAULT)),
        runtime=RuntimeSettings(
            work_dir=Path(_text(runtime.get("work_dir", DEFAULT_WORK_DIR), "runtime.work_dir")),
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
            image_pattern=sandbox_pattern,
            memory=_text(sandbox.get("memory", "32g"), "sandbox.memory"),
            shm_size=_text(sandbox.get("shm_size", "8g"), "sandbox.shm_size"),
            pids_limit=int(_number(sandbox.get("pids_limit", 4096), "sandbox.pids_limit", minimum=64, integer=True)),
            network=_text(sandbox.get("network", "none"), "sandbox.network"),
            pull_timeout_s=int(_number(sandbox.get("pull_timeout_s", 7200), "sandbox.pull_timeout_s", minimum=60,
                                       integer=True)),
            egress_proxy_image=egress_image,
            egress_uplink=uplink,
        ),
        repos=parse_repos(top.get("repos")),
        pins=parse_pins(top.get("pins")),
    )


def load_config(env: Mapping[str, str] | None = None) -> Config:
    """The configuration from the UNIDROID_* environment variables (Compose passes `.env` in)."""
    return parse_config(settings_from_env(os.environ if env is None else env))
