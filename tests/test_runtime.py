# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import itertools
import json
import os
import stat
import sys
from pathlib import Path

import pytest
from helpers import EVAL_YAML, IMAGE, SANDBOX_IMAGE, FakeClock, FakeDocker, make_config, mount_source

from unidroid_subnet.engine import runtime
from unidroid_subnet.engine.runtime import (
    BrainRuntime,
    DockerError,
    DockerTimeout,
    EvalInputs,
    PathMap,
    Result,
    parse_eval_config,
)
from unidroid_subnet.errors import Deferred, Failed, PinError

# ------------------------------------------------------------------ eval config


def test_the_eval_config_fields_the_split_needs():
    view = parse_eval_config(EVAL_YAML)
    assert (view.benchmark_env_id, view.socket_dir, view.connect_wait_s) == ("franka-tabletop-v13", "/run/brain", 900)


def test_connect_wait_has_a_default_and_a_ceiling():
    base = "runtime: brain\nbenchmark_env_id: b\nbrain:\n  socket_dir: /run/brain\n"
    assert parse_eval_config(base).connect_wait_s == runtime.DEFAULT_CONNECT_WAIT_S
    assert parse_eval_config(base + "  connect_wait_s: 999999\n").connect_wait_s == runtime.MAX_CONNECT_WAIT_S


@pytest.mark.parametrize(
    "text",
    [
        "{not yaml",
        "- a list",
        "runtime: direct\nbenchmark_env_id: b\nbrain: {socket_dir: /run/brain}",
        "runtime: brain\nbrain: {socket_dir: /run/brain}",
        "runtime: brain\nbenchmark_env_id: ../x\nbrain: {socket_dir: /run/brain}",
        "runtime: brain\nbenchmark_env_id: b",
        "runtime: brain\nbenchmark_env_id: b\nbrain: {socket_dir: /etc}",
        "runtime: brain\nbenchmark_env_id: b\nbrain: {socket_dir: /run/a/b}",
        "runtime: brain\nbenchmark_env_id: b\nbrain: {socket_dir: '/run/..'}",
        "runtime: brain\nbenchmark_env_id: b\nbrain: {socket_dir: /run/brain, connect_wait_s: -1}",
        "runtime: brain\nbenchmark_env_id: b\nbrain: {socket_dir: /run/brain, connect_wait_s: true}",
        "runtime: brain\nbenchmark_env_id: b\nbrain: {socket_dir: /run/brain, placement: shared}",
        "runtime: brain\nbenchmark_env_id: b\nbrain: {socket_dir: /run/brain, step_timeout_s: 0}",
        "runtime: brain\nbenchmark_env_id: b\nbrain: {socket_dir: /run/brain, open_loop_horizon: 0}",
        "runtime: brain\nbenchmark_env_id: b\ncategory: invalid\nbrain: {socket_dir: /run/brain}",
    ],
)
def test_a_bad_eval_config_is_deferred_not_blamed_on_the_miner(text):
    with pytest.raises(Deferred):
        parse_eval_config(text)


# ------------------------------------------------------------------ host paths


def test_paths_are_used_as_they_are_without_a_host_mapping(tmp_path):
    paths = PathMap(tmp_path, None)
    assert paths.host(tmp_path / "jobs" / "1") == str((tmp_path / "jobs" / "1").resolve())


def test_paths_are_translated_when_the_validator_runs_in_a_container(tmp_path):
    paths = PathMap(tmp_path, Path("/srv/unidroid"))
    assert Path(paths.host(tmp_path / "jobs" / "1")) == Path("/srv/unidroid") / "jobs" / "1"
    assert Path(paths.host(tmp_path)) == Path("/srv/unidroid")


def test_a_path_outside_the_work_directory_is_refused(tmp_path):
    with pytest.raises(Deferred, match="outside"):
        PathMap(tmp_path / "work", None).host(tmp_path / "elsewhere")


# ------------------------------------------------------------------ the isolation flags


@pytest.fixture
def cfg(tmp_path):
    return make_config(tmp_path / "work")


def pairs(args):
    return list(itertools.pairwise(args))


def flat(args):
    return " ".join(args)


def test_check_runs_in_the_brain_image_with_no_network_and_a_read_only_submission(cfg):
    cmd = runtime.check_command(cfg, IMAGE, "/h/sub", "/h/cache")
    assert ("--network", "none") in pairs(cmd) and "--read-only" in cmd
    assert ("--cap-drop", "ALL") in pairs(cmd) and ("--security-opt", "no-new-privileges") in pairs(cmd)
    assert "/h/sub:/submission:ro" in cmd and "--gpus" not in cmd
    assert cmd[cmd.index(IMAGE):] == [IMAGE, "brain-comm", "check", "--submission", "/submission"]


def test_the_brain_has_a_gpu_but_no_network_benchmark_or_write_access_to_the_submission(cfg):
    cmd = runtime.brain_command(cfg, "unidroid-brain-x", IMAGE, "/h/sub", "/h/run", "/h/cache", "/run/brain")
    assert ("--network", "none") in pairs(cmd) and ("--gpus", "all") in pairs(cmd) and "--read-only" in cmd
    assert ("--cap-drop", "ALL") in pairs(cmd) and ("--pids-limit", "4096") in pairs(cmd)
    assert "/h/sub:/submission:ro" in cmd and "/h/run:/run/brain" in cmd and "/h/cache:/cache" in cmd
    assert "benchmark" not in flat(cmd) and "/src/" not in flat(cmd) and "/out" not in flat(cmd)
    assert cmd[cmd.index(IMAGE):][:3] == [IMAGE, "brain-comm", "serve"]


def sandbox(cfg, **kw):
    args = dict(image=SANDBOX_IMAGE, benchmark_id="franka-tabletop-v13", socket_dir="/run/brain", sockets="/h/run", config_dir="/h/config",
                out_dir="/h/out", task="/h/task", evaluator="/h/eval", benchmark="/h/bench")
    args.update(kw)
    return runtime.sandbox_command(cfg, "unidroid-sandbox-x", **args)


def test_the_sandbox_has_the_benchmark_and_no_miner_code(cfg):
    cmd = sandbox(cfg)
    assert "/h/bench:/benchmark/franka-tabletop-v13:ro" in cmd
    assert all(src in cmd for src in ("/h/task:/src/task:ro", "/h/eval:/src/eval:ro"))
    assert "brain-comm" not in flat(cmd), "brain-comm is part of the sandbox image, not a mount"
    assert "/submission" not in flat(cmd) and "weights" not in flat(cmd)
    assert cmd[-1] == SANDBOX_IMAGE


def test_the_sandbox_has_no_network_and_only_one_capability(cfg):
    cmd = sandbox(cfg)
    assert ("--network", "none") in pairs(cmd)
    assert ("--cap-drop", "ALL") in pairs(cmd) and ("--cap-add", "DAC_READ_SEARCH") in pairs(cmd)
    assert sum(a == "--cap-add" for a in cmd) == 1


def test_the_sandbox_network_can_be_a_restricted_network_the_operator_runs(tmp_path):
    cfg = make_config(tmp_path / "work", sandbox={"network": "unidroid-restricted"})
    assert ("--network", "unidroid-restricted") in pairs(sandbox(cfg))


@pytest.mark.parametrize("build", [
    lambda cfg: runtime.check_command(cfg, IMAGE, "/s", "/c"),
    lambda cfg: runtime.brain_command(cfg, "n", IMAGE, "/s", "/r", "/c", "/run/brain"),
    lambda cfg: sandbox(cfg),
])
def test_no_container_is_privileged_or_gets_the_docker_socket_or_a_token(cfg, build):
    cmd = build(cfg)
    for flag in ("--privileged", "--pid", "--ipc", "--userns", "--uts", "--device", "--volumes-from", "--env-file"):
        assert flag not in cmd  # exact tokens: "--pids-limit" is a different, wanted flag
    text = flat(cmd)
    for forbidden in ("docker.sock", "hf_", "HF_TOKEN", "--network host", "SYS_ADMIN", "seccomp=unconfined"):
        assert forbidden not in text
    assert ("--network", "host") not in pairs(cmd)


def test_the_validators_environment_is_never_passed_through(cfg):
    for cmd in (runtime.check_command(cfg, IMAGE, "/s", "/c"), sandbox(cfg)):
        assert "--env-file" not in cmd
        assert all(cmd[i + 1].split("=")[0] in {"ACCEPT_EULA", "PRIVACY_CONSENT", "NVIDIA_DRIVER_CAPABILITIES",
                                                  "CUDA_MODULE_LOADING", "UNIDROID_BENCHMARK_ID", "UNIDROID_EVAL_TIMEOUT",
                                                  "GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0"}
                   for i, a in enumerate(cmd[:-1]) if a == "-e")


def test_gpus_setting_is_passed_through(tmp_path):
    cfg = make_config(tmp_path / "work", runtime={"gpus": '"device=1"'})
    assert ("--gpus", '"device=1"') in pairs(runtime.brain_command(cfg, "n", IMAGE, "/s", "/r", "/c", "/run/brain"))
    assert ("--gpus", '"device=1"') in pairs(sandbox(cfg))


# ------------------------------------------------------------------ the runtime


class Env:
    """A runtime wired to a FakeDocker, with all the directories a job needs."""

    def __init__(self, tmp_path, **sections):
        self.work = tmp_path / "work"
        self.cfg = make_config(self.work, **sections)
        self.docker = FakeDocker()
        self.clock = FakeClock()
        self.rt = BrainRuntime(self.docker, self.cfg, PathMap(self.work, None), sleep=self.clock.sleep, clock=self.clock)
        job_dir = self.work / "jobs" / "7-abc"
        self.submission = job_dir / "submission"
        (self.submission / "brain").mkdir(parents=True)
        (self.submission / "brain" / "policy.py").write_text("x")
        dirs = {n: self.work / "cache" / n for n in ("task", "eval", "bench")}
        for path in dirs.values():
            path.mkdir(parents=True)
        self.inputs = EvalInputs(
            label="7-abc", job_dir=job_dir, submission=self.submission, eval_config=EVAL_YAML,
            view=parse_eval_config(EVAL_YAML), brain_image=IMAGE, task=dirs["task"], evaluator=dirs["eval"],
            benchmark=dirs["bench"],
            sandbox_image=SANDBOX_IMAGE)

    def commands(self, word):
        return [c for c in self.docker.calls if word in c]


@pytest.fixture
def env(tmp_path, monkeypatch):
    # lstat on a regular file stands in for a socket (Windows cannot create one); _is_socket has its own test.
    monkeypatch.setattr(BrainRuntime, "_is_socket", staticmethod(lambda path: Path(path).is_file()))
    return Env(tmp_path)


def test_a_good_job_returns_the_result_and_removes_both_containers(env):
    result = env.rt.evaluate(env.inputs)
    assert json.loads(result.read_text())["score"] == 0.5
    assert set(env.docker.removed) == {"unidroid-brain-7-abc", "unidroid-sandbox-7-abc"}


def test_the_stages_run_in_order_check_then_brain_then_sandbox(env):
    env.rt.evaluate(env.inputs)
    kinds = ["check" if "check" in c else "brain" if "-d" in c else "sandbox" for c in env.docker.calls]
    assert kinds == ["check", "brain", "sandbox"]


def test_the_eval_config_is_mounted_unchanged_and_read_only(env):
    env.rt.evaluate(env.inputs)
    sandbox_call = env.docker.calls[-1]
    config = mount_source(sandbox_call, "/config")
    assert (config / "eval.yaml").read_text() == EVAL_YAML
    assert any(a.endswith(":/config:ro") for a in sandbox_call)


def test_the_submission_is_made_readable_for_a_container_with_no_capabilities(env):
    (env.submission / "brain" / "policy.py").chmod(0o600)
    env.rt.evaluate(env.inputs)
    if os.name == "posix":
        assert stat.S_IMODE((env.submission / "brain" / "policy.py").stat().st_mode) == 0o644
        assert stat.S_IMODE((env.submission / "brain").stat().st_mode) == 0o755


def test_check_refusal_is_the_miners_failure_with_the_checks_own_errors_and_nothing_starts(env):
    env.docker.check = Result(1, json.dumps({"ok": False, "errors": ["entry class not found", "bad weights"]}), "")
    with pytest.raises(Failed, match="entry class not found; bad weights"):
        env.rt.evaluate(env.inputs)
    assert not env.commands("-d") and len(env.docker.calls) == 1
    assert set(env.docker.removed) == {"unidroid-brain-7-abc", "unidroid-sandbox-7-abc"}


def test_check_output_that_is_not_json_still_fails_with_a_sanitized_tail(env):
    env.docker.check = Result(1, "", f"Traceback at {env.work}/jobs/x token hf_{'a' * 30}")
    with pytest.raises(Failed) as exc:
        env.rt.evaluate(env.inputs)
    assert "hf_" not in exc.value.reason


@pytest.mark.parametrize("code", [125, 126, 127])
def test_docker_failing_to_run_the_check_is_deferred(env, code):
    env.docker.check = Result(code, "", "docker: error")
    with pytest.raises(Deferred):
        env.rt.evaluate(env.inputs)


def test_a_check_that_hangs_is_deferred(env):
    env.docker.check = DockerTimeout("check timed out")
    with pytest.raises(Deferred, match="did not finish"):
        env.rt.evaluate(env.inputs)


def test_docker_being_down_is_deferred(env):
    env.docker.check = DockerError("docker could not be run")
    with pytest.raises(Deferred):
        env.rt.evaluate(env.inputs)


def test_a_brain_that_cannot_start_is_deferred(env):
    env.docker.start = Result(125, "", "no space left on device")
    with pytest.raises(Deferred, match="could not start"):
        env.rt.evaluate(env.inputs)
    assert not env.commands("--name") or all("unidroid-sandbox-7-abc" not in c for c in env.docker.calls)


def test_a_brain_that_exits_before_serving_is_the_miners_failure(env):
    env.docker.create_sockets = False
    env.docker.brain_state = {"status": "exited", "exit_code": 1, "oom": False}
    env.docker.logs_text = f"Traceback ...\nImportError: no module at {env.work}/jobs/x"
    with pytest.raises(Failed, match="exited with code 1 before serving") as exc:
        env.rt.evaluate(env.inputs)
    assert str(env.work) not in exc.value.reason and "ImportError" in exc.value.reason
    assert not any("unidroid-sandbox-7-abc" in c for c in env.docker.calls), "the sandbox never starts"


def test_a_brain_out_of_memory_says_so(env):
    env.docker.create_sockets = False
    env.docker.brain_state = {"status": "exited", "exit_code": 137, "oom": True}
    with pytest.raises(Failed, match="out of memory"):
        env.rt.evaluate(env.inputs)


def test_a_brain_that_vanishes_is_the_miners_failure(env):
    env.docker.create_sockets = False
    env.docker.brain_state = None
    env.docker.state = lambda name: None
    with pytest.raises(Failed, match="before serving"):
        env.rt.evaluate(env.inputs)


def test_a_brain_that_never_opens_its_socket_times_out(env):
    env.docker.create_sockets = False
    with pytest.raises(Failed, match="brain_timeout.*900 s"):
        env.rt.evaluate(env.inputs)
    assert env.clock.now >= 900


def test_extra_files_in_the_shared_socket_directory_are_refused(env):
    def start(args):
        sockets = mount_source(args, "/run/brain")
        (sockets / "brain-0.sock").write_text("")
        (sockets / "payload").write_text("not a socket")
        return Result(0, "id", "")

    env.docker.start = start
    env.docker.create_sockets = False
    with pytest.raises(Failed, match="other than its socket"):
        env.rt.evaluate(env.inputs)
    assert not any("unidroid-sandbox-7-abc" in c for c in env.docker.calls)


def test_several_replicas_must_all_open_a_socket(tmp_path, monkeypatch):
    monkeypatch.setattr(BrainRuntime, "_is_socket", staticmethod(lambda path: Path(path).is_file()))
    env = Env(tmp_path, brain={"replicas": 2})
    with pytest.raises(Failed, match="brain_timeout"):  # FakeDocker opens only brain-0
        env.rt.evaluate(env.inputs)


def test_the_sandbox_running_past_its_time_is_an_evaluation_timeout_and_is_killed(env):
    env.docker.sandbox = DockerTimeout("sandbox timed out")
    with pytest.raises(Failed, match="evaluation_timeout.*600 s"):
        env.rt.evaluate(env.inputs)
    assert "unidroid-sandbox-7-abc" in env.docker.removed


def test_the_sandbox_gets_the_timeout_plus_a_grace_period(env):
    seen = {}
    original = env.docker.run

    def run(args, *, timeout=None):
        if "unidroid-sandbox-7-abc" in args:
            seen["timeout"] = timeout
        return original(args, timeout=timeout)

    env.docker.run = run
    env.rt.evaluate(env.inputs)
    assert seen["timeout"] == 600 + runtime.SANDBOX_GRACE_S


def test_a_valid_result_counts_even_if_the_sandbox_exits_badly_afterward(env):
    def sandbox(args):
        env.docker.write_result(args, score=0.8)
        return Result(1, "", "Isaac crashed on shutdown")

    env.docker.sandbox = sandbox
    assert json.loads(env.rt.evaluate(env.inputs).read_text())["score"] == 0.8


def test_docker_failing_to_run_the_sandbox_is_deferred(env):
    env.docker.sandbox = Result(125, "", "could not select device driver")
    with pytest.raises(Deferred, match="sandbox"):
        env.rt.evaluate(env.inputs)


def test_a_docker_error_running_the_sandbox_is_deferred(env):
    env.docker.sandbox = DockerError("docker went away")
    with pytest.raises(Deferred):
        env.rt.evaluate(env.inputs)


@pytest.mark.parametrize("stage", ["gpu", "install", "config"])
def test_a_sandbox_that_could_not_start_is_the_validators_problem(env, stage):
    def sandbox(args):
        (mount_source(args, "/out") / "sandbox_status.json").write_text(json.dumps({"stage": stage, "code": 3}))
        return Result(3, "", "")

    env.docker.sandbox = sandbox
    with pytest.raises(Deferred, match=f"{stage}: 3"):
        env.rt.evaluate(env.inputs)


def test_a_brain_that_died_during_the_evaluation_is_the_miners_failure(env):
    def sandbox(args):
        env.docker.brain_state = {"status": "exited", "exit_code": 139, "oom": False}
        return Result(1, "", "")

    env.docker.sandbox = sandbox
    with pytest.raises(Failed, match="exited with code 139"):
        env.rt.evaluate(env.inputs)


def test_no_result_and_nothing_else_is_evaluation_failed_with_the_exit_code(env):
    def sandbox(args):
        (mount_source(args, "/out") / "sandbox_status.json").write_text(json.dumps({"stage": "eval", "exit_code": 2}))
        return Result(2, "", "")

    env.docker.sandbox = sandbox
    with pytest.raises(Failed, match=r"evaluation_failed.*\(exit 2\)"):
        env.rt.evaluate(env.inputs)


def test_an_unreadable_status_file_is_ignored(env):
    def sandbox(args):
        (mount_source(args, "/out") / "sandbox_status.json").write_text("{broken")
        return Result(1, "", "")

    env.docker.sandbox = sandbox
    with pytest.raises(Failed, match="evaluation_failed"):
        env.rt.evaluate(env.inputs)


def test_containers_are_removed_even_when_something_unexpected_happens(env):
    env.docker.sandbox = RuntimeError("bug")
    with pytest.raises(RuntimeError):
        env.rt.evaluate(env.inputs)
    assert set(env.docker.removed) == {"unidroid-brain-7-abc", "unidroid-sandbox-7-abc"}


@pytest.mark.skipif(sys.platform == "win32", reason="needs a real Unix socket")
def test_only_a_real_socket_counts_as_a_socket(tmp_path):
    import socket

    real = tmp_path / "real.sock"
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(real))
    try:
        assert BrainRuntime._is_socket(real)
        regular = tmp_path / "file"
        regular.write_text("")
        link = tmp_path / "link.sock"
        link.symlink_to(real)
        assert not BrainRuntime._is_socket(regular) and not BrainRuntime._is_socket(link)
        assert not BrainRuntime._is_socket(tmp_path / "missing")
    finally:
        server.close()


# ------------------------------------------------------------------ the brain image


def test_ensure_image_requires_a_digest(env):
    for tag in ("ghcr.io/unidroid-ai/brain:latest", "ghcr.io/other/brain@sha256:" + "d" * 64, "brain"):
        with pytest.raises(Deferred, match="not pinned by digest"):
            env.rt.ensure_image(tag)


def test_ensure_image_pulls_only_when_absent_and_checks_the_digest(env):
    env.rt.ensure_image(IMAGE)
    assert not env.commands("pull") and ["pull", IMAGE] not in env.docker.calls
    env.docker.present = False
    env.rt.ensure_image(IMAGE)
    assert ["pull", IMAGE] in env.docker.calls


def test_a_local_image_without_the_pinned_digest_is_refused(env):
    env.docker.digests = ["ghcr.io/unidroid-ai/brain@sha256:" + "f" * 64]
    with pytest.raises(Deferred, match="pinned digest"):
        env.rt.ensure_image(IMAGE)
    env.docker.digests = []
    with pytest.raises(Deferred, match="pinned digest"):
        env.rt.ensure_image(IMAGE)


def test_a_failed_pull_is_deferred(env):
    env.docker.present = False
    env.docker.pull_error = DockerError("docker pull failed: denied")
    with pytest.raises(Deferred, match="denied"):
        env.rt.ensure_image(IMAGE)


# ------------------------------------------------------------------ the sandbox image


def test_ensure_sandbox_image_only_takes_what_the_pattern_allows(env):
    for bad in ("ghcr.io/unidroid-ai/sandbox-isaaclab:latest", "ghcr.io/evil/sandbox-mujoco@sha256:" + "a" * 64,
                "ghcr.io/unidroid-ai/sandbox-isaaclab@sha256:" + "a" * 63, ""):
        with pytest.raises(PinError, match="not allowed"):
            env.rt.ensure_sandbox_image(bad)
    assert not env.docker.calls


def test_ensure_sandbox_image_pulls_only_when_absent_and_checks_the_digest(env):
    env.rt.ensure_sandbox_image(SANDBOX_IMAGE)
    assert ["pull", SANDBOX_IMAGE] not in env.docker.calls
    env.docker.present = False
    env.rt.ensure_sandbox_image(SANDBOX_IMAGE)
    assert ["pull", SANDBOX_IMAGE] in env.docker.calls
    other = "ghcr.io/unidroid-ai/sandbox-mujoco@sha256:" + "9" * 64  # another challenge, another sandbox
    env.docker.present = False
    env.rt.ensure_sandbox_image(other)
    assert ["pull", other] in env.docker.calls
    env.docker.digests = ["ghcr.io/unidroid-ai/sandbox-mujoco@sha256:" + "f" * 64]
    with pytest.raises(Deferred, match="pinned digest"):
        env.rt.ensure_sandbox_image(other)
    env.docker.digests = None
    env.docker.pull_error = DockerError("docker pull failed: denied")
    env.docker.present = False
    with pytest.raises(Deferred, match="denied"):
        env.rt.ensure_sandbox_image(other)


def test_the_sandbox_pattern_is_the_operators_allowlist(tmp_path):
    local = Env(tmp_path, sandbox={"image_pattern": r"^ghcr\.io/unidroid-ai/sandbox-mujoco@sha256:[0-9a-f]{64}$"})
    with pytest.raises(PinError):
        local.rt.ensure_sandbox_image(SANDBOX_IMAGE)
    local.rt.ensure_sandbox_image("ghcr.io/unidroid-ai/sandbox-mujoco@sha256:" + "1" * 64)


# ------------------------------------------------------------------ cleanup


def test_remove_tree_deletes_a_directory(env, tmp_path):
    target = env.work / "jobs" / "gone"
    (target / "a").mkdir(parents=True)
    env.rt.remove_tree(target)
    assert not target.exists() and not env.docker.calls


def test_remove_tree_falls_back_to_docker_for_root_owned_files(env, monkeypatch):
    import shutil

    target = env.work / "jobs" / "rootowned"
    target.mkdir(parents=True)
    real = shutil.rmtree
    attempts = []

    def fake_rmtree(path, ignore_errors=False):
        attempts.append(path)
        if len(attempts) == 1:
            return  # the first attempt cannot delete root-owned files
        real(path, ignore_errors=ignore_errors)

    env.rt.ensure_sandbox_image(SANDBOX_IMAGE)  # the image the last job ran in is what scrubs
    monkeypatch.setattr(shutil, "rmtree", fake_rmtree)
    env.rt.remove_tree(target)
    scrub = env.docker.calls[0]
    assert SANDBOX_IMAGE in scrub
    assert "rm" in scrub and "--network" in scrub and "none" in scrub and f"{target.resolve()}:/job" in scrub
    assert not target.exists()


def test_remove_tree_never_raises(env, monkeypatch):
    import shutil

    target = env.work / "jobs" / "stuck"
    target.mkdir(parents=True)
    env.rt.ensure_sandbox_image(SANDBOX_IMAGE)
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)
    env.docker.scrub = DockerError("docker down")
    env.rt.remove_tree(target)  # must not raise
    assert target.exists()


def test_gpus_none_omits_gpu_flag_for_cpu_validators(tmp_path):
    cfg = make_config(tmp_path / "work", runtime={"gpus": "none"})
    assert "--gpus" not in runtime.brain_command(cfg, "n", IMAGE, "/s", "/r", "/c", "/run/brain")
    assert "--gpus" not in sandbox(cfg)


def test_remove_tree_discovers_local_scrub_image_at_startup(env, monkeypatch):
    import shutil

    target = env.work / "jobs" / "startup-leftover"
    target.mkdir(parents=True)
    env.docker.local_images = [SANDBOX_IMAGE]
    real = shutil.rmtree
    calls = []

    def fake_rmtree(path, ignore_errors=False):
        calls.append(path)
        if len(calls) == 1:
            return
        real(path, ignore_errors=ignore_errors)

    monkeypatch.setattr(shutil, "rmtree", fake_rmtree)
    env.rt.remove_tree(target)
    assert any(SANDBOX_IMAGE in c for c in env.docker.calls)
    assert not target.exists()
