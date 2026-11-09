# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import pytest
import yaml

from unidroid_subnet import config
from unidroid_subnet.config import ConfigError, load_config, normalize_repo_url, parse_config

TASK = "https://github.com/Unidroid-AI/task-franka-tabletop"
EVAL = "https://github.com/Unidroid-AI/isaac-eval"
SANDBOX_IMAGE = "ghcr.io/unidroid-ai/sandbox-isaaclab@sha256:" + "0" * 64


def minimal(**overrides):
    data = {
        "chain": {"netuid": 49},
        "runtime": {"work_dir": "/var/lib/unidroid"},
        "sandbox": {"image": SANDBOX_IMAGE},
        "pins": {"brain_comm_commit": "1" * 40, "repos": {TASK: "2" * 40, EVAL: "3" * 40}},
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
     ("weights", "bogus"), ("runtime", "bogus"), ("brain", "bogus"), ("sandbox", "bogus"), ("pins", "bogus")],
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
    with pytest.raises(ConfigError, match="runtime.work_dir"):
        parse_config(minimal(runtime={}))
    with pytest.raises(ConfigError, match="pins.repos"):
        parse_config(minimal(pins={"brain_comm_commit": "1" * 40}))
    with pytest.raises(ConfigError, match="pins.brain_comm_commit"):
        parse_config(minimal(pins={"repos": {TASK: "2" * 40}}))


@pytest.mark.parametrize("commit", ["main", "A" * 40, "1" * 39, "1" * 41, 12, None])
def test_pins_need_a_full_lowercase_commit(commit):
    data = minimal()
    data["pins"]["repos"][TASK] = commit
    with pytest.raises(ConfigError, match="40-character"):
        parse_config(data)


@pytest.mark.parametrize("url", ["http://github.com/a/b", "https://gitlab.com/a/b", "https://github.com/a",
                                 "https://user@github.com/a/b", "https://github.com/a/b/tree/main", "git@github.com:a/b",
                                 "https://github.com/a/b?x=1", "https://github.com/a/..", 5, None])
def test_only_plain_github_repositories_are_accepted(url):
    assert normalize_repo_url(url) is None
    data = minimal()
    data["pins"]["repos"] = {url: "2" * 40} if isinstance(url, str) else {"x": "2" * 40}
    with pytest.raises(ConfigError):
        parse_config(data)


def test_repository_urls_are_normalized():
    for url in ("https://github.com/Unidroid-AI/isaac-eval", "https://github.com/unidroid-ai/isaac-eval.git",
                "https://github.com/UNIDROID-AI/isaac-eval/", " https://github.com/Unidroid-AI/isaac-eval "):
        assert normalize_repo_url(url) == "https://github.com/unidroid-ai/isaac-eval"


def test_pins_find_a_repository_whatever_its_spelling():
    pins = parse_config(minimal()).pins
    assert pins.commit_for("https://github.com/unidroid-ai/TASK-franka-tabletop.git") == (
        "https://github.com/unidroid-ai/task-franka-tabletop", "2" * 40)
    assert pins.commit_for("https://github.com/unidroid-ai/other") is None
    assert pins.commit_for("https://evil.example/unidroid-ai/isaac-eval") is None
    assert pins.commit_for(None) is None


def test_two_spellings_of_one_repository_are_a_conflict():
    data = minimal()
    data["pins"]["repos"] = {TASK: "2" * 40, TASK.lower() + ".git": "3" * 40}
    with pytest.raises(ConfigError, match="listed twice"):
        parse_config(data)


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
        parse_config(minimal(sandbox={"image": SANDBOX_IMAGE, "image_pattern": "("}))


def test_the_sandbox_image_must_be_a_published_digest():
    cfg = parse_config(minimal())
    assert cfg.sandbox.image == SANDBOX_IMAGE
    assert cfg.sandbox.image_pattern == config.DEFAULT_SANDBOX_IMAGE_PATTERN
    with pytest.raises(ConfigError, match="sandbox.image is required"):
        parse_config(minimal(sandbox={}))
    for image in ("ghcr.io/unidroid-ai/sandbox-mujoco@sha256:" + "a" * 64,
                  "ghcr.io/unidroid-ai/sandbox-isaaclab@sha256:" + "b" * 64):
        assert parse_config(minimal(sandbox={"image": image})).sandbox.image == image
    for image in ("unidroid-sandbox:isaacsim6.1-lab3.0", "ghcr.io/unidroid-ai/sandbox-isaaclab:latest",
                  "ghcr.io/unidroid-ai/sandbox@sha256:" + "a" * 64, "ghcr.io/evil/sandbox-mujoco@sha256:" + "a" * 64,
                  "ghcr.io/unidroid-ai/sandbox-IsaacLab@sha256:" + "a" * 64,
                  "ghcr.io/unidroid-ai/sandbox-isaaclab@sha256:" + "a" * 63):
        with pytest.raises(ConfigError, match="pinned by digest"):
            parse_config(minimal(sandbox={"image": image}))


def test_host_work_dir_and_overrides():
    cfg = parse_config(minimal(runtime={"work_dir": "/work", "host_work_dir": "/srv/work", "gpus": '"device=0,1"'},
                               brain={"replicas": 2}, sandbox={"image": SANDBOX_IMAGE, "network": "unidroid-restricted"}))
    assert cfg.runtime.host_work_dir == Path("/srv/work") and cfg.runtime.gpus == '"device=0,1"'
    assert cfg.brain.replicas == 2 and cfg.sandbox.network == "unidroid-restricted"


def test_load_config_reads_a_file(tmp_path):
    path = tmp_path / "v.yaml"
    path.write_text(yaml.safe_dump(minimal()))
    assert load_config(path).netuid == 49
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")
    path.write_text("a: [unclosed")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(path)
    path.write_text("- a list\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(path)


CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def test_the_shipped_example_config_parses_and_keeps_the_safe_defaults():
    cfg = load_config(CONFIG_DIR / "validator.example.yaml")
    assert cfg.mode == "full" and cfg.sandbox.network == "none" and cfg.pins.repos
    assert cfg.brain.image_pattern == config.DEFAULT_IMAGE_PATTERN
    assert cfg.runtime.host_work_dir is None


def test_the_shipped_weights_only_example_parses():
    cfg = load_config(CONFIG_DIR / "validator-weights.example.yaml")
    assert cfg.mode == "weights"


def test_every_default_in_the_example_matches_the_code():
    """The example says "values shown are the defaults": they must be."""
    shown = load_config(CONFIG_DIR / "validator.example.yaml")
    bare = parse_config(minimal())
    for section in ("brain", "sandbox"):
        assert getattr(shown, section) == getattr(bare, section), section
    assert (shown.api_timeout_s, shown.poll_interval_s, shown.jobs_limit, shown.weights_interval_s) == (
        bare.api_timeout_s, bare.poll_interval_s, bare.jobs_limit, bare.weights_interval_s)
    for field in ("gpus", "max_weights_gb", "min_free_gb", "fetch_attempts"):
        assert getattr(shown.runtime, field) == getattr(bare.runtime, field), field
    assert shown.pins.eval_timeout_s == bare.pins.eval_timeout_s and shown.network == bare.network
