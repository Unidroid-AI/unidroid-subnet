# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import pytest

from unidroid_subnet import config
from unidroid_subnet.config import ConfigError, load_config, normalize_repo_url, parse_config

TASK = "https://github.com/Unidroid-AI/task-franka-tabletop"
EVAL = "https://github.com/Unidroid-AI/isaac-eval"
SANDBOX_IMAGE = "ghcr.io/unidroid-ai/sandbox-isaaclab@sha256:" + "0" * 64


def minimal(**overrides):
    data = {
        "chain": {"netuid": 49},
        "runtime": {"work_dir": "/var/lib/unidroid"},
    }
    data.update(overrides)
    return data


def test_a_minimal_config_gets_safe_defaults():
    cfg = parse_config(minimal())
    assert cfg.mode == "full" and cfg.netuid == 49 and cfg.network == "finney"
    assert cfg.api_url == "https://api.unidroid.ai"
    assert cfg.sandbox.network == "none" and cfg.brain.replicas == 1
    assert cfg.runtime.work_dir == Path("/var/lib/unidroid") and cfg.runtime.host_work_dir is None
    assert cfg.pins.eval_timeout_s == 7200 and cfg.runtime.min_free_gb == 200
    assert cfg.cache_dir == Path("/var/lib/unidroid/cache") and cfg.jobs_dir == Path("/var/lib/unidroid/jobs")


def test_env_alone_configures_the_validator():
    env = {"UNIDROID_CHAIN_NETUID": "49", "UNIDROID_API_KEY": " k ", "UNIDROID_WALLET_NAME": "val",
           "UNIDROID_MODE": "weights", "UNIDROID_RUNTIME_GPUS": '"device=0,1"', "UNIDROID_WORK_DIR": "/mnt/disk/v",
           "UNIDROID_RUNTIME_MIN_FREE_GB": "50.5", "UNIDROID_BRAIN_REPLICAS": "2", "UNIDROID_SANDBOX_NETWORK": "r",
           "UNIDROID_REPOS_ALLOWED_ORGS": "Unidroid-AI, other", "UNIDROID_WALLET_HOTKEY": "  "}
    cfg = load_config(env)
    assert cfg.netuid == 49 and cfg.api_key == "k" and cfg.wallet_name == "val" and cfg.mode == "weights"
    assert cfg.wallet_hotkey == "default"  # blank means unset
    assert cfg.runtime.gpus == '"device=0,1"' and cfg.runtime.min_free_gb == 50.5 and cfg.brain.replicas == 2
    assert cfg.runtime.work_dir == Path("/mnt/disk/v") and cfg.cache_dir == Path("/mnt/disk/v/cache")
    assert cfg.sandbox.network == "r" and cfg.repos.allowed_orgs == ("other", "unidroid-ai")


def test_load_config_reads_the_process_environment_and_defaults_the_work_dir(monkeypatch):
    monkeypatch.setenv("UNIDROID_CHAIN_NETUID", "49")
    cfg = load_config()
    assert cfg.netuid == 49 and cfg.runtime.work_dir == Path("/var/lib/unidroid-validator")


def test_the_dataset_reserve_defaults_to_sixty_percent_and_reads_from_env():
    assert parse_config(minimal()).dataset_reserve == 0.6
    cfg = load_config({"UNIDROID_CHAIN_NETUID": "49", "UNIDROID_WEIGHTS_DATASET_RESERVE": "0.5"})
    assert cfg.dataset_reserve == 0.5


@pytest.mark.parametrize("value", ["1.5", "-0.1"])
def test_a_dataset_reserve_that_is_not_a_fraction_is_an_error(value):
    with pytest.raises(ConfigError):
        load_config({"UNIDROID_CHAIN_NETUID": "49", "UNIDROID_WEIGHTS_DATASET_RESERVE": value})


def test_the_subnet_is_required():
    with pytest.raises(ConfigError, match="chain.netuid is required"):
        load_config({})


@pytest.mark.parametrize("name, message", [("UNIDROID_CHAIN_NETUID", "whole number"),
                                           ("UNIDROID_RUNTIME_MIN_FREE_GB", "number"),
                                           ("UNIDROID_BRAIN_REPLICAS", "whole number")])
def test_a_bad_number_names_the_variable(name, message):
    with pytest.raises(ConfigError, match=f"{name} must be a {message}"):
        load_config({"UNIDROID_CHAIN_NETUID": "49", name: "forty"})


def test_a_value_the_parser_refuses_is_still_an_error():
    with pytest.raises(ConfigError, match="mode must be one of"):
        load_config({"UNIDROID_CHAIN_NETUID": "49", "UNIDROID_MODE": "both"})
    with pytest.raises(ConfigError, match="at least"):
        load_config({"UNIDROID_CHAIN_NETUID": "49", "UNIDROID_POLLING_INTERVAL_S": "1"})

def test_the_default_image_pattern_requires_a_digest():
    import re

    pattern = re.compile(parse_config(minimal()).brain.image_pattern)
    assert pattern.match("ghcr.io/unidroid-ai/brain@sha256:" + "a" * 64)
    assert not pattern.match("ghcr.io/unidroid-ai/brain:latest")
    assert not pattern.match("ghcr.io/evil/brain@sha256:" + "a" * 64)
    assert not pattern.match("ghcr.io/unidroid-ai/brain@sha256:" + "a" * 63)


@pytest.mark.parametrize(
    "section, key",
    [(None, "bogus"), ("api", "bogus"), ("wallet", "bogus"), ("chain", "bogus"), ("polling", "bogus"),
     ("weights", "bogus"), ("runtime", "bogus"), ("brain", "bogus"), ("sandbox", "bogus"), ("pins", "bogus"),
     ("repos", "bogus")],
)
def test_unknown_keys_are_errors_at_every_level(section, key):
    data = minimal()
    if section is None:
        data[key] = 1
    else:
        data.setdefault(section, {})[key] = 1
    with pytest.raises(ConfigError, match="unknown key"):
        parse_config(data)


def test_required_settings():
    with pytest.raises(ConfigError, match="chain.netuid"):
        parse_config(minimal(chain={}))
    assert parse_config(minimal(pins=None)).pins.eval_timeout_s == 7200  # nothing challenge-specific is required


def test_challenge_specific_settings_are_gone_from_the_config():
    """Commits and the sandbox image come from the challenge. An old config that sets them is told so, loudly."""
    with pytest.raises(ConfigError, match="unknown key.*image"):
        parse_config(minimal(sandbox={"image": SANDBOX_IMAGE}))
    for key in ("repos", "brain_comm_commit", "brain_comm_repo"):
        with pytest.raises(ConfigError, match=f"unknown key.*{key}"):
            parse_config(minimal(pins={key: {}}))


@pytest.mark.parametrize("value", ["main", "A" * 40, "1" * 39, "1" * 41, 12, None, "../../etc"])
def test_only_a_full_lowercase_commit_is_a_commit(value):
    assert not config.is_commit(value)
    assert config.is_commit("0123456789abcdef" * 2 + "01234567")


@pytest.mark.parametrize("url", ["http://github.com/a/b", "https://gitlab.com/a/b", "https://github.com/a",
                                 "https://user@github.com/a/b", "https://github.com/a/b/tree/main", "git@github.com:a/b",
                                 "https://github.com/a/b?x=1", "https://github.com/a/..", 5, None])
def test_only_plain_github_repositories_are_accepted(url):
    assert normalize_repo_url(url) is None


def test_repository_urls_are_normalized():
    for url in ("https://github.com/Unidroid-AI/isaac-eval", "https://github.com/unidroid-ai/isaac-eval.git",
                "https://github.com/UNIDROID-AI/isaac-eval/", " https://github.com/Unidroid-AI/isaac-eval "):
        assert normalize_repo_url(url) == "https://github.com/unidroid-ai/isaac-eval"


def test_the_repository_allowlist_matches_any_spelling_of_the_organisation():
    open_ = parse_config(minimal()).repos
    assert open_.allowed_orgs == () and open_.allows("https://github.com/anyone/anything")
    limited = parse_config(minimal(repos={"allowed_orgs": ["Unidroid-AI"]})).repos
    assert limited.allowed_orgs == ("unidroid-ai",)
    assert limited.allows(normalize_repo_url(TASK)) and limited.allows(normalize_repo_url(EVAL))
    assert not limited.allows("https://github.com/evil/isaac-eval")
    for bad in ("unidroid-ai", [""], [5]):
        with pytest.raises(ConfigError, match="allowed_orgs"):
            parse_config(minimal(repos={"allowed_orgs": bad}))


def test_modes_and_numbers_are_validated():
    assert parse_config(minimal(mode="weights")).mode == "weights"
    with pytest.raises(ConfigError, match="mode"):
        parse_config(minimal(mode="both"))
    with pytest.raises(ConfigError, match="at least"):
        parse_config(minimal(polling={"interval_s": 1}))
    with pytest.raises(ConfigError, match="must be a number"):
        parse_config(minimal(polling={"interval_s": True}))
    with pytest.raises(ConfigError, match="whole number"):
        parse_config(minimal(chain={"netuid": 1.5}))
    with pytest.raises(ConfigError, match="at least"):
        parse_config(minimal(chain={"netuid": -1}))
    with pytest.raises(ConfigError, match="mapping"):
        parse_config(minimal(brain=["x"]))


def test_a_bad_image_pattern_is_an_error():
    with pytest.raises(ConfigError, match="regular expression"):
        parse_config(minimal(brain={"image_pattern": "("}))
    with pytest.raises(ConfigError, match="regular expression"):
        parse_config(minimal(sandbox={"image_pattern": "("}))


def test_the_sandbox_image_pattern_is_the_allowlist_for_challenge_images():
    import re

    cfg = parse_config(minimal())
    assert cfg.sandbox.image_pattern == config.DEFAULT_SANDBOX_IMAGE_PATTERN
    pattern = re.compile(cfg.sandbox.image_pattern)
    for image in ("ghcr.io/unidroid-ai/sandbox-mujoco@sha256:" + "a" * 64, SANDBOX_IMAGE):
        assert pattern.fullmatch(image)
    for image in ("unidroid-sandbox:isaacsim6.1-lab3.0", "ghcr.io/unidroid-ai/sandbox-isaaclab:latest",
                  "ghcr.io/unidroid-ai/sandbox@sha256:" + "a" * 64, "ghcr.io/evil/sandbox-mujoco@sha256:" + "a" * 64,
                  "ghcr.io/unidroid-ai/sandbox-IsaacLab@sha256:" + "a" * 64,
                  "ghcr.io/unidroid-ai/sandbox-isaaclab@sha256:" + "a" * 63):
        assert not pattern.fullmatch(image), image


def test_host_work_dir_and_overrides():
    cfg = parse_config(minimal(runtime={"work_dir": "/work", "host_work_dir": "/srv/work", "gpus": '"device=0,1"'},
                               brain={"replicas": 2}, sandbox={"network": "unidroid-restricted"}))
    assert cfg.runtime.host_work_dir == Path("/srv/work") and cfg.runtime.gpus == '"device=0,1"'
    assert cfg.brain.replicas == 2 and cfg.sandbox.network == "unidroid-restricted"


ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


def _example_env():
    """The variables .env.example sets, as Compose reads them (inline comments after a space are dropped)."""
    env = {}
    for line in ENV_EXAMPLE.read_text().splitlines():
        line = line.split(" #", 1)[0].strip()
        if line and not line.startswith("#"):
            name, _, value = line.partition("=")
            env[name] = value
    return env


def test_the_shipped_env_example_loads_and_keeps_the_safe_defaults():
    cfg = load_config(_example_env())
    assert cfg.mode == "full" and cfg.sandbox.network == "none" and not cfg.repos.allowed_orgs
    assert cfg.brain.image_pattern == config.DEFAULT_IMAGE_PATTERN
    assert cfg.runtime.host_work_dir is None and cfg.runtime.work_dir == Path("/var/lib/unidroid-validator")


def test_every_variable_in_the_env_example_is_a_known_setting():
    known = {f"UNIDROID_{s}_{k}".upper() for s, keys in config._ENV_SETTINGS.items() for k in keys}
    known |= {"UNIDROID_WORK_DIR", "UNIDROID_MODE", "UNIDROID_REPOS_ALLOWED_ORGS"}
    text = ENV_EXAMPLE.read_text()
    for line in text.splitlines():
        name = line.lstrip("# ").partition("=")[0]
        if name.startswith("UNIDROID_") and "=" in line:
            assert name in known, name
