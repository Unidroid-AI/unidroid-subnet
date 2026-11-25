# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Containers: the Docker CLI, and the brain/sandbox split that runs on it.

The CLI is used instead of an SDK so every command is a plain argument list that tests can read. Two containers
share one GPU and one socket directory. The brain runs the miner's code and never sees the benchmark; the sandbox
runs isaac-eval and never sees miner code.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from .config import Config
from .errors import Deferred, Failed, PinError, sanitize

# ---------------------------------------------------------------- the Docker CLI

log = logging.getLogger(__name__)

Runner = Callable[..., subprocess.CompletedProcess]


class DockerError(Exception):
    """Docker could not run the command (daemon down, binary missing, timeout). Never a miner's fault."""


class DockerTimeout(DockerError):
    pass


@dataclass(frozen=True)
class Result:
    returncode: int
    stdout: str
    stderr: str


class Docker:
    def __init__(self, exe: str = "docker", *, run: Runner = subprocess.run):
        self.exe = exe
        self._run = run

    def run(self, args: list[str], *, timeout: float | None = None) -> Result:
        """``docker <args>``. Raises ``DockerError`` when docker cannot be run and ``DockerTimeout`` on timeout."""
        try:
            done = self._run([self.exe, *args], capture_output=True, text=True, timeout=timeout, check=False,
                             errors="replace")
        except subprocess.TimeoutExpired as exc:
            raise DockerTimeout(f"docker {args[0]} timed out after {timeout}s") from exc
        except OSError as exc:
            raise DockerError(f"docker could not be run: {exc}") from exc
        return Result(done.returncode, done.stdout or "", done.stderr or "")

    def info(self) -> None:
        result = self.run(["info", "--format", "{{.ServerVersion}}"], timeout=60)
        if result.returncode != 0:
            raise DockerError("the Docker daemon is not reachable (is the socket mounted?)")

    def image_present(self, ref: str) -> bool:
        return self.run(["image", "inspect", ref], timeout=60).returncode == 0

    def image_repo_digests(self, ref: str) -> list[str]:
        result = self.run(["image", "inspect", "--format", "{{json .RepoDigests}}", ref], timeout=60)
        if result.returncode != 0:
            return []
        try:
            digests = json.loads(result.stdout.strip() or "[]")
        except ValueError:
            return []
        return [str(d) for d in digests] if isinstance(digests, list) else []

    def pull(self, ref: str, *, timeout: float) -> None:
        result = self.run(["pull", ref], timeout=timeout)
        if result.returncode != 0:
            raise DockerError(f"docker pull {ref} failed: {' '.join((result.stderr or result.stdout).split())[:300]}")

    def state(self, name: str) -> dict | None:
        """``{"status", "exit_code", "oom"}`` of a container, or None when it does not exist."""
        result = self.run(["inspect", "--format",
                           "{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}", name], timeout=60)
        if result.returncode != 0:
            return None
        parts = result.stdout.split()
        if len(parts) != 3:
            return None
        return {"status": parts[0], "exit_code": int(parts[1]) if parts[1].lstrip("-").isdigit() else -1,
                "oom": parts[2] == "true"}

    def logs(self, name: str, tail: int = 40) -> str:
        result = self.run(["logs", "--tail", str(tail), name], timeout=60)
        return (result.stdout + result.stderr) if result.returncode == 0 else ""

    def names_with_prefix(self, prefix: str) -> list[str]:
        """Names of every container (running or not) whose name starts with ``prefix``."""
        result = self.run(["ps", "-a", "--filter", f"name=^{prefix}", "--format", "{{.Names}}"], timeout=60)
        if result.returncode != 0:
            return []
        return [line.strip() for line in result.stdout.splitlines() if line.strip().startswith(prefix)]

    def remove(self, name: str) -> None:
        """Force-remove a container. Best effort: cleanup must never raise over the real outcome."""
        try:
            self.run(["rm", "-f", name], timeout=60)
        except DockerError:
            log.warning("could not remove container %s", name)


RESULT_FILE = "evaluation_result.json"
STATUS_FILE = "sandbox_status.json"
DEFAULT_CONNECT_WAIT_S = 120  # isaac-eval's default for brain.connect_wait_s
MAX_CONNECT_WAIT_S = 3600
SANDBOX_GRACE_S = 300  # on top of eval_timeout_s before the container is killed
_SOCKET_DIR = re.compile(r"^/run/[A-Za-z0-9_-]+$")
_BENCHMARK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
# Docker's own exit codes for "could not run the container" (125 daemon error, 126 not executable, 127 not found).
_DOCKER_FAILED = (125, 126, 127)


# ---------------------------------------------------------------- the eval config

@dataclass(frozen=True)
class EvalView:
    """What this validator needs from the job's ``eval_config`` (an isaac-eval YAML, mounted unchanged)."""

    benchmark_env_id: str
    socket_dir: str
    connect_wait_s: float


def parse_eval_config(text: str) -> EvalView:
    """Read the fields the split depends on. The platform does not parse the YAML, so a bad one is ``Deferred``."""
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
    brain = data.get("brain")
    if not isinstance(brain, dict):
        raise Deferred("eval_config needs a 'brain' section")
    socket_dir = brain.get("socket_dir")
    if not isinstance(socket_dir, str) or not _SOCKET_DIR.match(socket_dir):
        raise Deferred("eval_config brain.socket_dir must be /run/<name>")
    wait = brain.get("connect_wait_s", DEFAULT_CONNECT_WAIT_S)
    if isinstance(wait, bool) or not isinstance(wait, (int, float)) or wait <= 0:
        raise Deferred("eval_config brain.connect_wait_s must be a positive number")
    return EvalView(env_id, socket_dir, min(float(wait), MAX_CONNECT_WAIT_S))


# ---------------------------------------------------------------- paths for Docker-in-Docker

class PathMap:
    """Mount sources are paths on the Docker host. When the validator runs in a container, ``work_dir`` is mounted
    from ``host_work_dir``, so a path under it is translated; otherwise paths are used as they are."""

    def __init__(self, work_dir: Path, host_work_dir: Path | None):
        self.work_dir = work_dir.resolve()
        self.host_work_dir = host_work_dir

    def host(self, path: Path) -> str:
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(self.work_dir)
        except ValueError as exc:
            raise Deferred(f"{path} is outside the validator work directory") from exc
        if self.host_work_dir is None:
            return str(resolved)
        return str(Path(self.host_work_dir) / relative)


# ---------------------------------------------------------------- command builders

def _hardening(memory: str, pids: int) -> list[str]:
    return ["--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--memory", memory,
            "--memory-swap", memory, "--pids-limit", str(pids)]


def check_command(cfg: Config, image: str, submission: str, brain_cache: str) -> list[str]:
    """``brain-comm check`` in the brain image: no network, read-only root and ``/submission``, no capabilities."""
    return [
        "run", "--rm", "--network", "none", "--read-only", *_hardening(cfg.brain.memory, cfg.brain.pids_limit),
        "--tmpfs", "/tmp:rw,nosuid,size=1g", "--tmpfs", "/root:rw,nosuid,size=256m",
        "-v", f"{submission}:/submission:ro", "-v", f"{brain_cache}:/cache",
        image, "brain-comm", "check", "--submission", "/submission",
    ]


def brain_command(cfg: Config, name: str, image: str, submission: str, sockets: str, brain_cache: str,
                  socket_dir: str) -> list[str]:
    """``brain-comm serve``: GPU, no network, read-only root and ``/submission``, no capabilities.

    ``/cache`` (the JIT compilation cache) is a directory made for this job alone, so one job cannot leave a
    poisoned cache for the next.
    """
    return [
        "run", "-d", "--name", name, "--network", "none", "--gpus", cfg.runtime.gpus, "--read-only",
        *_hardening(cfg.brain.memory, cfg.brain.pids_limit),
        "--log-opt", "max-size=20m", "--log-opt", "max-file=1",
        "--tmpfs", "/tmp:rw,nosuid,size=1g", "--tmpfs", "/root:rw,nosuid,size=256m",
        "-v", f"{submission}:/submission:ro", "-v", f"{sockets}:{socket_dir}", "-v", f"{brain_cache}:/cache",
        image, "brain-comm", "serve", "--replicas", str(cfg.brain.replicas),
        "--socket-dir", socket_dir, "--submission", "/submission",
    ]


def sandbox_command(cfg: Config, name: str, *, image: str, benchmark_id: str, socket_dir: str, sockets: str, config_dir: str,
                    out_dir: str, task: str, evaluator: str, comm: str, benchmark: str) -> list[str]:
    """Isaac Sim/Lab and ``isaac-eval``: GPU, the private benchmark, pinned sources read-only, no miner code.

    ``image`` is the challenge's published digest (``ghcr.io/unidroid-ai/sandbox-<engine>@sha256:…``). The entrypoint in that
    image installs the mounted task package and brain-comm offline and runs the mounted isaac-eval.

    ``DAC_READ_SEARCH`` is the one capability kept, because Isaac Sim resolves symlinks inside its own install.
    """
    return [
        "run", "--rm", "--name", name, "--network", cfg.sandbox.network, "--gpus", cfg.runtime.gpus,
        "--cap-drop", "ALL", "--cap-add", "DAC_READ_SEARCH", "--security-opt", "no-new-privileges",
        "--memory", cfg.sandbox.memory, "--memory-swap", cfg.sandbox.memory, "--shm-size", cfg.sandbox.shm_size,
        "--pids-limit", str(cfg.sandbox.pids_limit),
        "--log-opt", "max-size=20m", "--log-opt", "max-file=1",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=4g", "--tmpfs", "/var/tmp:rw,noexec,nosuid,size=1g",
        "-e", "ACCEPT_EULA=Y", "-e", "PRIVACY_CONSENT=Y", "-e", "NVIDIA_DRIVER_CAPABILITIES=all",
        "-e", "CUDA_MODULE_LOADING=LAZY",
        "-e", f"UNIDROID_BENCHMARK_ID={benchmark_id}", "-e", f"UNIDROID_EVAL_TIMEOUT={cfg.pins.eval_timeout_s}",
        "-e", "GIT_CONFIG_COUNT=1", "-e", "GIT_CONFIG_KEY_0=safe.directory", "-e", "GIT_CONFIG_VALUE_0=*",
        "-v", f"{sockets}:{socket_dir}",
        "-v", f"{task}:/src/task:ro", "-v", f"{evaluator}:/src/eval:ro", "-v", f"{comm}:/src/brain-comm:ro",
        "-v", f"{benchmark}:/benchmark/{benchmark_id}:ro",
        "-v", f"{config_dir}:/config:ro", "-v", f"{out_dir}:/out",
        image,
    ]


# ---------------------------------------------------------------- the runtime

@dataclass(frozen=True)
class EvalInputs:
    label: str  # unique per run, used in container names
    job_dir: Path
    submission: Path
    eval_config: str
    view: EvalView
    brain_image: str
    task: Path
    evaluator: Path
    comm: Path
    benchmark: Path
    sandbox_image: str


def _open_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o777)  # root in a container without CAP_DAC_OVERRIDE needs the mode bits to write here
    return path


def make_readable(root: Path) -> None:
    """The submission is mounted read-only into a container whose root has no capabilities: every directory must be
    traversable and every file readable by others, whatever umask the downloads were written under."""
    for path in [root, *root.rglob("*")]:
        if path.is_symlink():
            continue
        path.chmod(0o755 if path.is_dir() else 0o644)


class BrainRuntime:
    def __init__(self, docker: Docker, cfg: Config, paths: PathMap, *, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.docker = docker
        self.cfg = cfg
        self.paths = paths
        self._sleep = sleep
        self._clock = clock
        self._scrub_image: str | None = None  # the last sandbox image used, for `rm` in remove_tree

    # ---- image

    def ensure_image(self, image: str) -> None:
        """Pull the brain image only when it is absent, then require that it carries the pinned digest."""
        if not re.match(self.cfg.brain.image_pattern, image):
            raise Deferred("the brain image is not pinned by digest (ghcr.io/unidroid-ai/brain@sha256:...)")
        digest = image.split("@", 1)[-1]
        try:
            if not self.docker.image_present(image):
                self.docker.pull(image, timeout=self.cfg.brain.pull_timeout_s)
            if not any(d.endswith(digest) for d in self.docker.image_repo_digests(image)):
                raise Deferred(f"the local brain image does not carry the pinned digest {digest[:19]}")
        except DockerError as exc:
            raise Deferred(str(exc)) from exc

    def ensure_sandbox_image(self, image: str) -> None:
        """Pull the challenge's sandbox image only when it is absent, then require that it carries the digest.

        The image must match ``sandbox.image_pattern``: that allowlist is the validator's only say in which
        sandbox a challenge may run."""
        if re.fullmatch(self.cfg.sandbox.image_pattern, image) is None:
            raise PinError("the sandbox image is not allowed by sandbox.image_pattern "
                             "(ghcr.io/unidroid-ai/sandbox-<engine>@sha256:...)")
        digest = image.split("@", 1)[-1]
        try:
            if not self.docker.image_present(image):
                log.info("pulling sandbox image %s", image)
                self.docker.pull(image, timeout=self.cfg.sandbox.pull_timeout_s)
            if not any(d.endswith(digest) for d in self.docker.image_repo_digests(image)):
                raise Deferred(f"the local sandbox image does not carry the pinned digest {digest[:19]}")
        except DockerError as exc:
            raise Deferred(str(exc)) from exc
        self._scrub_image = image

    # ---- the pieces

    def _check(self, inp: EvalInputs, cache_dir: Path) -> None:
        cmd = check_command(self.cfg, inp.brain_image, self.paths.host(inp.submission), self.paths.host(cache_dir))
        try:
            result = self.docker.run(cmd, timeout=self.cfg.brain.check_timeout_s)
        except DockerTimeout as exc:
            raise Deferred("brain-comm check did not finish in time") from exc
        except DockerError as exc:
            raise Deferred(str(exc)) from exc
        if result.returncode == 0:
            return
        if result.returncode in _DOCKER_FAILED:
            raise Deferred(f"docker could not run brain-comm check (exit {result.returncode})")
        errors: list[str] = []
        try:
            data = json.loads(result.stdout.strip().splitlines()[-1])
            errors = [str(e) for e in data.get("errors", [])] if isinstance(data, dict) else []
        except (ValueError, IndexError):
            pass
        detail = "; ".join(errors[:8]) if errors else sanitize(result.stderr or result.stdout, limit=300)
        raise Failed(f"brain-comm check failed: {detail or 'exit ' + str(result.returncode)}")

    def _start_brain(self, name: str, inp: EvalInputs, sockets: Path, cache_dir: Path) -> None:
        cmd = brain_command(self.cfg, name, inp.brain_image, self.paths.host(inp.submission),
                            self.paths.host(sockets), self.paths.host(cache_dir), inp.view.socket_dir)
        try:
            result = self.docker.run(cmd, timeout=120)
        except DockerError as exc:
            raise Deferred(str(exc)) from exc
        if result.returncode != 0:
            raise Deferred(f"the brain container could not start: {sanitize(result.stderr or result.stdout, limit=300)}")

    @staticmethod
    def _is_socket(path: Path) -> bool:
        try:
            return stat.S_ISSOCK(os.lstat(path).st_mode)  # lstat: a symlink is not a socket
        except OSError:
            return False

    def _brain_failure(self, name: str, state: dict) -> Failed:
        tail = sanitize(self.docker.logs(name, 20), paths=[str(self.paths.work_dir)], limit=500)
        if state.get("oom"):
            return Failed("the brain ran out of memory" + (f": {tail}" if tail else ""))
        return Failed(f"the brain exited with code {state.get('exit_code')} before serving" + (f": {tail}" if tail else ""))

    def _wait_for_sockets(self, name: str, sockets: Path, view: EvalView) -> None:
        wanted = {f"brain-{i}.sock" for i in range(self.cfg.brain.replicas)}
        deadline = self._clock() + view.connect_wait_s
        while True:
            state = self.docker.state(name)
            if state is None or state["status"] not in ("running", "created", "restarting"):
                raise self._brain_failure(name, state or {"exit_code": "unknown"})
            if all(self._is_socket(sockets / n) for n in wanted):
                break
            if self._clock() >= deadline:
                raise Failed(f"brain_timeout: the brain did not open its socket within {int(view.connect_wait_s)} s")
            self._sleep(1.0)
        extra = sorted(p.name for p in sockets.iterdir() if p.name not in wanted)
        if extra:  # the directory is shared with the sandbox; only the sockets belong there
            raise Failed("the brain wrote files other than its socket to the shared socket directory")

    def _run_sandbox(self, name: str, inp: EvalInputs, sockets: Path, config_dir: Path, out_dir: Path) -> bool:
        """Run the sandbox to completion. Returns True when it had to be killed for running past its time."""
        cmd = sandbox_command(
            self.cfg, name, image=inp.sandbox_image, benchmark_id=inp.view.benchmark_env_id, socket_dir=inp.view.socket_dir,
            sockets=self.paths.host(sockets), config_dir=self.paths.host(config_dir), out_dir=self.paths.host(out_dir),
            task=self.paths.host(inp.task), evaluator=self.paths.host(inp.evaluator), comm=self.paths.host(inp.comm),
            benchmark=self.paths.host(inp.benchmark))
        try:
            result = self.docker.run(cmd, timeout=self.cfg.pins.eval_timeout_s + SANDBOX_GRACE_S)
        except DockerTimeout:
            self.docker.remove(name)
            return True
        except DockerError as exc:
            raise Deferred(str(exc)) from exc
        if result.returncode in _DOCKER_FAILED and not (out_dir / RESULT_FILE).is_file():
            raise Deferred(f"docker could not run the sandbox (exit {result.returncode})")
        return False

    # ---- cleanup

    def remove_tree(self, path: Path) -> None:
        """Delete a job directory. Containers run as root, so files they wrote may not belong to this user; those are
        removed from inside a container. Never raises: a leftover directory must not change a job's outcome."""
        import shutil

        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return
        if self._scrub_image is None:
            log.warning("job directory %s is still on disk and no sandbox image is known to remove it", path)
            return
        try:
            self.docker.run(["run", "--rm", "--network", "none", "--cap-drop", "ALL",
                             "--security-opt", "no-new-privileges", "--entrypoint", "rm",
                             "-v", f"{self.paths.host(path)}:/job", self._scrub_image, "-rf", "--", "/job"],
                            timeout=600)
        except (DockerError, Deferred):
            log.warning("could not scrub %s with docker", path)
        shutil.rmtree(path, ignore_errors=True)
        if path.exists():
            log.warning("job directory %s is still on disk", path)

    # ---- the whole job

    def evaluate(self, inp: EvalInputs) -> Path:
        """Check the submission, serve it, run the evaluation, and return the path of ``evaluation_result.json``.

        Containers are always removed. Raises ``Failed`` or ``Deferred``.
        """
        brain_name = f"unidroid-brain-{inp.label}"
        sandbox_name = f"unidroid-sandbox-{inp.label}"
        sockets = _open_dir(inp.job_dir / "run")
        cache_dir = _open_dir(inp.job_dir / "brain-cache")
        config_dir = _open_dir(inp.job_dir / "config")
        out_dir = _open_dir(inp.job_dir / "out")
        (config_dir / "eval.yaml").write_bytes(inp.eval_config.encode("utf-8"))
        (config_dir / "eval.yaml").chmod(0o644)
        make_readable(inp.submission)
        try:
            self._check(inp, cache_dir)
            self._start_brain(brain_name, inp, sockets, cache_dir)
            self._wait_for_sockets(brain_name, sockets, inp.view)
            timed_out = self._run_sandbox(sandbox_name, inp, sockets, config_dir, out_dir)
            result = out_dir / RESULT_FILE
            if result.is_file():
                return result  # a valid result is scored even if Isaac exited badly afterward
            raise self._no_result(brain_name, out_dir, timed_out)
        finally:
            self.docker.remove(sandbox_name)
            self.docker.remove(brain_name)

    def _no_result(self, brain_name: str, out_dir: Path, timed_out: bool) -> Exception:
        status: dict = {}
        try:
            status = json.loads((out_dir / STATUS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        if status.get("stage") in ("gpu", "install"):
            return Deferred(f"the sandbox could not start ({status.get('stage')}: {status.get('code')})")
        state = self.docker.state(brain_name)
        if state is not None and state["status"] not in ("running", "created", "restarting"):
            return self._brain_failure(brain_name, state)
        if timed_out:
            return Failed(f"evaluation_timeout: the evaluation did not finish in {self.cfg.pins.eval_timeout_s} s")
        code = status.get("exit_code")
        return Failed("evaluation_failed: the evaluation ended without a result"
                      + (f" (exit {code})" if isinstance(code, int) else ""))
