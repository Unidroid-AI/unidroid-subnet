# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import logging
import signal
from types import SimpleNamespace

import pytest
import yaml
from helpers import FakeApi, make_config

from unidroid_subnet import __main__ as cli
from unidroid_subnet.chain import ChainError
from unidroid_subnet.validator import StartupError


class FakeChain:
    def __init__(self):
        self.set = []
        self.error = None

    def hotkey_uids(self):
        if self.error:
            raise self.error
        return {"5Leader": 1, "5Podium": 2}

    def set_weights(self, vector):
        self.set.append(vector)


class FakeValidator:
    def __init__(self):
        self.api = FakeApi()
        self.api.targets_response = {
            "leader_share": 0.1, "leaders": [{"challenge_id": "c", "hotkey": "5Leader"}],
            "reward": {"challenge_id": "c", "podium": [{"place": 1, "hotkey": "5Podium", "share": 1, "published": True}]}}
        self.chain = FakeChain()
        self.signer = SimpleNamespace(ss58="5Me")
        self.events = []

    def startup(self):
        self.events.append("startup")

    def run(self):
        self.events.append("run")


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "validator.yaml"
    path.write_text(yaml.safe_dump({
        "chain": {"netuid": 49}, "runtime": {"work_dir": str(tmp_path / "work")},
        "sandbox": {"image": "ghcr.io/unidroid-ai/sandbox-isaaclab@sha256:" + "e" * 64},
        "pins": {"brain_comm_commit": "1" * 40, "repos": {"https://github.com/Unidroid-AI/isaac-eval": "2" * 40}}}))
    return path


@pytest.fixture
def fake(monkeypatch):
    validator = FakeValidator()
    monkeypatch.setattr(cli, "build", lambda cfg: validator)
    return validator


def invoke(*argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(list(argv))
    return exc.value.code


def test_check_runs_startup_and_reports_what_it_verified(config_file, fake, capsys):
    assert invoke("--config", str(config_file), "check") == 0
    assert fake.events == ["startup"]
    out = capsys.readouterr().out
    assert out.startswith("ok:") and "subnet 49 on finney" in out and "hotkey 5Me" in out


def test_run_hands_over_to_the_validator(config_file, fake):
    assert invoke("--config", str(config_file), "run") == 0
    assert fake.events == ["run"]


def test_weights_is_a_dry_run_unless_applied(config_file, fake, capsys):
    assert invoke("--config", str(config_file), "weights") == 0
    out = capsys.readouterr().out
    assert "uid 2: 0.900000" in out and "dry run" in out and fake.chain.set == []


def test_weights_apply_sets_them(config_file, fake, capsys):
    assert invoke("--config", str(config_file), "weights", "--apply") == 0
    assert len(fake.chain.set) == 1 and fake.chain.set[0][2] == pytest.approx(0.9)
    assert "weights set" in capsys.readouterr().out


def test_weights_reports_a_chain_problem_and_sets_nothing(config_file, fake, capsys):
    fake.chain.error = ChainError("rpc down")
    assert invoke("--config", str(config_file), "weights", "--apply") == 1
    assert "rpc down" in capsys.readouterr().err and fake.chain.set == []


def test_weights_reports_malformed_targets(config_file, fake, capsys):
    fake.api.targets_response = {"leader_share": 9}
    assert invoke("--config", str(config_file), "weights") == 1
    assert "leader_share" in capsys.readouterr().err


def test_a_bad_config_is_a_clean_error_not_a_traceback(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("chain: {netuid: 1, bogus: 2}\n")
    assert invoke("--config", str(bad), "check") == 1
    assert "unknown key" in capsys.readouterr().err


def test_a_missing_config_is_a_clean_error(tmp_path, capsys):
    assert invoke("--config", str(tmp_path / "nope.yaml"), "check") == 1
    assert "cannot read" in capsys.readouterr().err


def test_a_startup_problem_is_a_clean_error(config_file, monkeypatch, capsys):
    class Failing(FakeValidator):
        def startup(self):
            raise StartupError("sandbox image 'x' not found")

    monkeypatch.setattr(cli, "build", lambda cfg: Failing())
    assert invoke("--config", str(config_file), "check") == 1
    assert "sandbox image" in capsys.readouterr().err


def test_the_config_path_can_come_from_the_environment(config_file, fake, monkeypatch):
    monkeypatch.setenv(cli.CONFIG_ENV, str(config_file))
    assert invoke("check") == 0


def test_a_command_is_required(capsys):
    assert invoke() == 2


def test_version_is_printed(capsys):
    assert invoke("--version") == 0
    assert capsys.readouterr().out.strip()


def test_sigterm_becomes_a_clean_exit_so_containers_are_removed(config_file, monkeypatch):
    handlers = {}
    monkeypatch.setattr(cli.signal, "signal", lambda num, handler: handlers.__setitem__(num, handler))
    monkeypatch.setattr(cli, "build", lambda cfg: FakeValidator())
    cli.cmd_run(make_config(config_file.parent / "work"))
    with pytest.raises(SystemExit) as exc:
        handlers[signal.SIGTERM](signal.SIGTERM, None)
    assert exc.value.code == 0


def test_logging_keeps_download_links_out_of_the_log():
    cli.setup_logging("debug")
    for name in ("httpx", "httpcore", "huggingface_hub", "urllib3"):
        assert logging.getLogger(name).level == logging.WARNING, f"{name} would log presigned URLs"
