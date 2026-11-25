# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import json
import subprocess
from types import SimpleNamespace

import pytest

from unidroid_subnet.engine.runtime import Docker, DockerError, DockerTimeout


class Script:
    """A subprocess.run stand-in: returns canned results in order and records what it was asked."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        item = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(item, BaseException):
            raise item
        return item


def done(code=0, out="", err=""):
    return SimpleNamespace(returncode=code, stdout=out, stderr=err)


def docker(*results):
    script = Script(*(results or (done(),)))
    return Docker("docker", run=script), script


def test_commands_are_a_plain_argument_list_with_captured_text_output():
    d, script = docker(done(0, "out", "err"))
    result = d.run(["ps", "-a"], timeout=5)
    cmd, kwargs = script.calls[0]
    assert cmd == ["docker", "ps", "-a"] and kwargs["capture_output"] and kwargs["text"] and kwargs["timeout"] == 5
    assert "shell" not in kwargs and kwargs["check"] is False
    assert (result.returncode, result.stdout, result.stderr) == (0, "out", "err")


def test_none_output_becomes_empty_text():
    d, _ = docker(SimpleNamespace(returncode=1, stdout=None, stderr=None))
    assert d.run(["x"]).stdout == "" and d.run(["x"]).stderr == ""


def test_a_timeout_is_a_docker_timeout():
    d, _ = docker(subprocess.TimeoutExpired("docker", 5))
    with pytest.raises(DockerTimeout, match="run timed out"):
        d.run(["run", "x"], timeout=5)


def test_a_missing_binary_is_a_docker_error():
    d, _ = docker(FileNotFoundError("docker"))
    with pytest.raises(DockerError, match="could not be run"):
        d.run(["info"])


def test_a_docker_timeout_is_also_a_docker_error():
    assert issubclass(DockerTimeout, DockerError)


def test_info_fails_when_the_daemon_is_unreachable():
    d, _ = docker(done(1, "", "Cannot connect to the Docker daemon"))
    with pytest.raises(DockerError, match="not reachable"):
        d.info()
    d, _ = docker(done(0, "27.0.1"))
    d.info()


def test_image_present_follows_the_exit_code():
    assert docker(done(0))[0].image_present("img") is True
    assert docker(done(1))[0].image_present("img") is False


def test_repo_digests_are_parsed():
    digests = ["ghcr.io/unidroid-ai/brain@sha256:" + "a" * 64]
    assert docker(done(0, json.dumps(digests) + "\n"))[0].image_repo_digests("img") == digests


@pytest.mark.parametrize("result", [done(1), done(0, "not json"), done(0, '{"a": 1}'), done(0, "")])
def test_unusable_repo_digests_are_an_empty_list(result):
    assert docker(result)[0].image_repo_digests("img") == []


def test_a_failed_pull_has_a_short_single_line_reason():
    d, _ = docker(done(1, "", "Error response\nfrom daemon: " + "denied " * 200))
    with pytest.raises(DockerError) as exc:
        d.pull("img", timeout=10)
    assert "\n" not in str(exc.value) and len(str(exc.value)) < 400 and "denied" in str(exc.value)
    docker(done(0))[0].pull("img", timeout=10)


@pytest.mark.parametrize("out, expected", [
    ("running 0 false\n", {"status": "running", "exit_code": 0, "oom": False}),
    ("exited 137 true", {"status": "exited", "exit_code": 137, "oom": True}),
    ("exited -1 false", {"status": "exited", "exit_code": -1, "oom": False}),
])
def test_container_state_is_parsed(out, expected):
    assert docker(done(0, out))[0].state("c") == expected


@pytest.mark.parametrize("result", [done(1, "", "No such object"), done(0, "garbage"), done(0, "")])
def test_a_missing_or_unreadable_container_has_no_state(result):
    assert docker(result)[0].state("c") is None


def test_logs_are_returned_only_on_success():
    assert docker(done(0, "line\n", "warn\n"))[0].logs("c", 5) == "line\nwarn\n"
    assert docker(done(1, "x", "y"))[0].logs("c") == ""
    d, script = docker(done(0))
    d.logs("c", 7)
    assert script.calls[0][0] == ["docker", "logs", "--tail", "7", "c"]


def test_containers_are_found_by_name_prefix():
    d, script = docker(done(0, "unidroid-brain-1\nunidroid-brain-2\nxunidroid-brain-3\n\n"))
    assert d.names_with_prefix("unidroid-brain-") == ["unidroid-brain-1", "unidroid-brain-2"]
    assert "name=^unidroid-brain-" in script.calls[0][0]
    assert docker(done(1))[0].names_with_prefix("x") == []


def test_remove_forces_and_never_raises():
    d, script = docker(done(0))
    d.remove("c")
    assert script.calls[0][0] == ["docker", "rm", "-f", "c"]
    docker(DockerError("down"))[0].remove("c")
    d, _ = docker(subprocess.TimeoutExpired("docker", 60))
    d.remove("c")
