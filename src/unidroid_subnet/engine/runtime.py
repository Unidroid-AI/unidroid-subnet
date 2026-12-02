# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Containers: the Docker CLI, and the isolated two-container brain/sandbox split that runs on it."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from unidroid_subnet.config import EGRESS_PROXY_IMAGE_PATTERN, Config
from unidroid_subnet.engine.egress import Egress, EgressSession, denied_targets, refused_hosts, target_host
from unidroid_subnet.errors import Deferred, Failed, PinError, sanitize
from unidroid_subnet.joblog import JobLog
from unidroid_subnet.models import (  # noqa: F401 - re-exported for callers/tests
    DEFAULT_CONNECT_WAIT_S,
    MAX_CONNECT_WAIT_S,
    EvalView,
    parse_eval_config,
)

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
        try:
            done = self._run(
                [self.exe, *args], capture_output=True, text=True, timeout=timeout, check=False, errors="replace"
            )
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

    def image_labels(self, ref: str) -> dict[str, str]:
        """The image's labels. Raises ``DockerError`` when the image cannot be inspected."""
        result = self.run(["image", "inspect", "--format", "{{json .Config.Labels}}", ref], timeout=60)
        if result.returncode != 0:
            raise DockerError(f"docker could not inspect {ref}")
        try:
            labels = json.loads(result.stdout.strip() or "null")
        except ValueError:
            return {}
        return {str(k): str(v) for k, v in labels.items()} if isinstance(labels, dict) else {}

    def local_digest_refs(self) -> list[str]:
        result = self.run(["image", "ls", "--digests", "--format", "{{.Repository}}@{{.Digest}}"], timeout=60)
        if result.returncode != 0:
            return []
        return [line.strip() for line in result.stdout.splitlines() if "@sha256:" in line]

    def pull(self, ref: str, *, timeout: float) -> None:
        result = self.run(["pull", ref], timeout=timeout)
        if result.returncode != 0:
            raise DockerError(f"docker pull {ref} failed: {' '.join((result.stderr or result.stdout).split())[:300]}")

    def state(self, name: str) -> dict[str, object] | None:
        result = self.run(
            ["inspect", "--format", "{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}", name], timeout=60
        )
        if result.returncode != 0:
            return None
        parts = result.stdout.split()
        if len(parts) != 3:
            return None
        return {
            "status": parts[0],
            "exit_code": int(parts[1]) if parts[1].lstrip("-").isdigit() else -1,
            "oom": parts[2] == "true",
        }

    def logs(self, name: str, tail: int = 40) -> str:
        result = self.run(["logs", "--tail", str(tail), name], timeout=60)
        return (result.stdout + result.stderr) if result.returncode == 0 else ""

    def names_with_prefix(self, prefix: str) -> list[str]:
        result = self.run(["ps", "-a", "--filter", f"name=^{prefix}", "--format", "{{.Names}}"], timeout=60)
        if result.returncode != 0:
            return []
        return [line.strip() for line in result.stdout.splitlines() if line.strip().startswith(prefix)]

    def remove(self, name: str) -> None:
        try:
            self.run(["rm", "-f", name], timeout=60)
        except DockerError:
            log.warning("could not remove container %s", name)

    def networks_with_prefix(self, prefix: str) -> list[str]:
        result = self.run(["network", "ls", "--filter", f"name=^{prefix}", "--format", "{{.Name}}"], timeout=60)
        if result.returncode != 0:
            return []
        return [line.strip() for line in result.stdout.splitlines() if line.strip().startswith(prefix)]

    def remove_network(self, name: str) -> None:
        try:
            self.run(["network", "rm", name], timeout=60)
        except DockerError:
            log.warning("could not remove network %s", name)


PROTOCOL_LABEL = "ai.unidroid.brain-comm.protocol"
RESULT_FILES = ("evaluation_result.json", "results.json")
RESULT_FILE = RESULT_FILES[0]
STATUS_FILE = "sandbox_status.json"
SANDBOX_GRACE_S = 300
BRAIN_LOG_LINES = 3000  # of the brain's own output kept in the job log
SANDBOX_LOG_LINES = 5000
SANDBOX_SECTION_LIMIT = 80_000
_DOCKER_FAILED = (125, 126, 127)


# ---------------------------------------------------------------- paths for Docker-in-Docker

class PathMap:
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
    return [
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--memory", memory,
        "--memory-swap", memory,
        "--pids-limit", str(pids),
    ]


def _gpu_flags(cfg: Config) -> list[str]:
    gpus = cfg.runtime.gpus.strip()
    return [] if not gpus or gpus.lower() == "none" else ["--gpus", gpus]


def check_command(cfg: Config, image: str, submission: str, brain_cache: str) -> list[str]:
    return [
        "run", "--rm", "--network", "none", "--read-only", *_hardening(cfg.brain.memory, cfg.brain.pids_limit),
        "--tmpfs", "/tmp:rw,nosuid,size=1g", "--tmpfs", "/root:rw,nosuid,size=256m",
        "-v", f"{submission}:/submission:ro", "-v", f"{brain_cache}:/cache",
        image, "brain-comm", "check", "--submission", "/submission",
    ]


def brain_command(
    cfg: Config,
    name: str,
    image: str,
    submission: str,
    sockets: str,
    brain_cache: str,
    socket_dir: str,
) -> list[str]:
    return [
        "run", "-d", "--name", name, "--network", "none", *_gpu_flags(cfg), "--read-only",
        *_hardening(cfg.brain.memory, cfg.brain.pids_limit),
        "--log-opt", "max-size=20m", "--log-opt", "max-file=1",
        "--tmpfs", "/tmp:rw,nosuid,size=1g", "--tmpfs", "/root:rw,nosuid,size=256m",
        "-v", f"{submission}:/submission:ro", "-v", f"{sockets}:{socket_dir}", "-v", f"{brain_cache}:/cache",
        image, "brain-comm", "serve", "--replicas", str(cfg.brain.replicas),
        "--socket-dir", socket_dir, "--submission", "/submission",
    ]


def sandbox_command(
    cfg: Config,
    name: str,
    *,
    image: str,
    benchmark_id: str,
    socket_dir: str,
    sockets: str,
    config_dir: str,
    out_dir: str,
    task: str,
    evaluator: str,
    benchmark: str,
    network: str | None = None,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """``network`` and ``env`` come from an egress session (engine/egress.py): the private network whose only
    neighbour is the egress proxy, and the proxy variables. Without them the sandbox uses ``sandbox.network``."""
    extra_env = [part for key, value in sorted((env or {}).items()) for part in ("-e", f"{key}={value}")]
    return [
        "run", "--rm", "--name", name, "--network", network or cfg.sandbox.network, *_gpu_flags(cfg),
        "--cap-drop", "ALL", "--cap-add", "DAC_READ_SEARCH", "--security-opt", "no-new-privileges",
        "--memory", cfg.sandbox.memory, "--memory-swap", cfg.sandbox.memory, "--shm-size", cfg.sandbox.shm_size,
        "--pids-limit", str(cfg.sandbox.pids_limit),
        "--log-opt", "max-size=20m", "--log-opt", "max-file=1",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=4g", "--tmpfs", "/var/tmp:rw,noexec,nosuid,size=1g",
        "-e", "ACCEPT_EULA=Y", "-e", "PRIVACY_CONSENT=Y", "-e", "NVIDIA_DRIVER_CAPABILITIES=all",
        "-e", "CUDA_MODULE_LOADING=LAZY",
        "-e", f"UNIDROID_BENCHMARK_ID={benchmark_id}", "-e", f"UNIDROID_EVAL_TIMEOUT={cfg.pins.eval_timeout_s}",
        "-e", "GIT_CONFIG_COUNT=1", "-e", "GIT_CONFIG_KEY_0=safe.directory", "-e", "GIT_CONFIG_VALUE_0=*",
        *extra_env,
        "-v", f"{sockets}:{socket_dir}",
        "-v", f"{task}:/src/task:ro", "-v", f"{evaluator}:/src/eval:ro",
        "-v", f"{benchmark}:/benchmark/{benchmark_id}:ro",
        "-v", f"{config_dir}:/config:ro", "-v", f"{out_dir}:/out",
        image,
    ]


# ---------------------------------------------------------------- the runtime

@dataclass(frozen=True)
class EvalInputs:
    label: str
    job_dir: Path
    submission: Path
    eval_config: str
    view: EvalView
    brain_image: str
    task: Path
    evaluator: Path
    benchmark: Path
    sandbox_image: str
    log: JobLog | None = None  # the job's full log; container output is recorded here when given
    egress: tuple[str, ...] = ()  # hosts (the platform's allowlist) the sandbox may reach; empty means no network
    # Hosts an admin chose to ignore: still refused, but a refusal of one never defers the job.
    egress_ignored: tuple[str, ...] = ()
    # The proxy image for this evaluation, named by the platform. Empty means no proxy, so no network.
    egress_image: str = ""
    # Called with the ``(host, kind)`` pairs the proxy refused, to tell the platform. Best effort: it must not raise,
    # and if it does the job carries on.
    report_refused: Callable[[list[tuple[str, str]]], None] | None = None


def _open_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o777)
    return path


def make_readable(root: Path) -> None:
    for path in [root, *root.rglob("*")]:
        if path.is_symlink():
            continue
        path.chmod(0o755 if path.is_dir() else 0o644)


def _find_result_file(out_dir: Path) -> Path | None:
    for name in RESULT_FILES:
        candidate = out_dir / name
        if candidate.is_file():
            return candidate
    return None


class BrainRuntime:
    def __init__(
        self,
        docker: Docker,
        cfg: Config,
        paths: PathMap,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.docker = docker
        self.cfg = cfg
        self.paths = paths
        self._sleep = sleep
        self._clock = clock
        self._scrub_image: str | None = None
        self.egress = Egress(docker, cfg, paths.host, sleep=sleep, clock=clock)

    def ensure_egress_image(self, image: str) -> None:
        """The egress proxy image is present and carries the pinned digest. Anything else is the validator's problem."""
        if re.fullmatch(EGRESS_PROXY_IMAGE_PATTERN, image) is None:
            raise PinError("the egress proxy image is not pinned by digest (ghcr.io/unidroid-ai/egress-proxy@sha256:...)")
        digest = image.split("@", 1)[-1]
        try:
            if not self.docker.image_present(image):
                log.info("pulling egress proxy image %s", image)
                self.docker.pull(image, timeout=self.cfg.sandbox.pull_timeout_s)
            if not any(d.endswith(digest) for d in self.docker.image_repo_digests(image)):
                raise Deferred(f"the local egress proxy image does not carry the pinned digest {digest[:19]}")
        except DockerError as exc:
            raise Deferred(str(exc)) from exc

    def ensure_image(self, image: str) -> None:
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
        if self._scrub_image is None:
            self._scrub_image = image

    def ensure_sandbox_image(self, image: str) -> None:
        if re.fullmatch(self.cfg.sandbox.image_pattern, image) is None:
            raise PinError(
                "the sandbox image is not allowed by sandbox.image_pattern "
                "(ghcr.io/unidroid-ai/sandbox-<engine>@sha256:...)"
            )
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

    def check_protocols(self, sandbox_image: str, brain_image: str) -> None:
        """The sandbox is brain-comm's client and the brain image its server; they must speak one protocol.

        Both images carry ``ai.unidroid.brain-comm.protocol``. An image without it, or two that differ, is a
        challenge pin problem, so it is deferred and never posted as the miner's failure.
        """
        try:
            found = {
                "sandbox": self.docker.image_labels(sandbox_image).get(PROTOCOL_LABEL, ""),
                "brain": self.docker.image_labels(brain_image).get(PROTOCOL_LABEL, ""),
            }
        except DockerError as exc:
            raise Deferred(str(exc)) from exc
        for what, value in found.items():
            if not value:
                raise PinError(f"the {what} image has no {PROTOCOL_LABEL} label: it was not built with brain-comm baked in")
        if found["sandbox"] != found["brain"]:
            raise PinError(
                f"the sandbox image speaks brain-comm protocol {found['sandbox']} and the brain image "
                f"{found['brain']}: the challenge needs a sandbox and a brain built for the same protocol"
            )

    def _resolve_scrub_image(self) -> str | None:
        if self._scrub_image is not None:
            return self._scrub_image
        if not hasattr(self.docker, "local_digest_refs"):
            return None
        try:
            candidates = self.docker.local_digest_refs()
        except DockerError:
            return None
        for ref in candidates:
            if re.fullmatch(self.cfg.sandbox.image_pattern, ref) or re.match(self.cfg.brain.image_pattern, ref):
                self._scrub_image = ref
                return ref
        return None

    def _check(self, inp: EvalInputs, cache_dir: Path) -> None:
        cmd = check_command(self.cfg, inp.brain_image, self.paths.host(inp.submission), self.paths.host(cache_dir))
        try:
            result = self.docker.run(cmd, timeout=self.cfg.brain.check_timeout_s)
        except DockerTimeout as exc:
            self._note(inp, f"brain-comm check did not finish in {self.cfg.brain.check_timeout_s} s (deferred)")
            raise Deferred("brain-comm check did not finish in time") from exc
        except DockerError as exc:
            self._note(inp, f"brain-comm check could not run: {exc}")
            raise Deferred(str(exc)) from exc
        self._section(inp, f"brain-comm check (exit {result.returncode})", result.stdout + result.stderr)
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
        cmd = brain_command(
            self.cfg,
            name,
            inp.brain_image,
            self.paths.host(inp.submission),
            self.paths.host(sockets),
            self.paths.host(cache_dir),
            inp.view.socket_dir,
        )
        try:
            result = self.docker.run(cmd, timeout=120)
        except DockerError as exc:
            self._note(inp, f"the brain container could not be started: {exc}")
            raise Deferred(str(exc)) from exc
        if result.returncode != 0:
            self._section(inp, f"docker run of the brain (exit {result.returncode})", result.stdout + result.stderr)
            raise Deferred(f"the brain container could not start: {sanitize(result.stderr or result.stdout, limit=300)}")
        self._note(inp, "the brain container started")

    @staticmethod
    def _is_socket(path: Path) -> bool:
        try:
            return stat.S_ISSOCK(os.lstat(path).st_mode)
        except OSError:
            return False

    def _brain_failure(self, name: str, state: dict[str, object]) -> Failed:
        tail = sanitize(self.docker.logs(name, 20), paths=[str(self.paths.work_dir)], limit=500)
        if state.get("oom"):
            return Failed("the brain ran out of memory" + (f": {tail}" if tail else ""))
        return Failed(
            f"the brain exited with code {state.get('exit_code')} before serving" + (f": {tail}" if tail else "")
        )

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
        if extra:
            raise Failed("the brain wrote files other than its socket to the shared socket directory")

    def _start_egress(self, inp: EvalInputs) -> EgressSession | None:
        """The proxy and private network for this sandbox, or None for ``sandbox.network`` (default: no network).

        None when no host is allowed, when no proxy image is configured, or when the operator runs the sandbox on a
        network of their own. A proxy that cannot start defers the job; the sandbox never gets a wider network.
        """
        cfg = self.cfg.sandbox
        if not inp.egress or not inp.egress_image or cfg.network != "none":
            return None
        self._note(inp, "stage: start the egress proxy")
        return self.egress.start(inp.label, inp.job_dir, list(inp.egress), inp.egress_image,
                                 lambda text: self._note(inp, text))

    def _egress_report(self, inp: EvalInputs, session: EgressSession | None) -> list[str]:
        """The proxy's log goes into the job log. Returns the ``host:port`` targets it refused."""
        if session is None:
            return []
        try:
            proxy_log = self.egress.logs(session)
        except Exception as exc:
            self._note(inp, f"could not read the egress proxy log: {type(exc).__name__}")
            return []
        denied = denied_targets(proxy_log)
        self._section(inp, "egress proxy log", proxy_log, limit=SANDBOX_SECTION_LIMIT)
        if denied:
            self._note(inp, f"the egress proxy refused: {', '.join(denied)}")
        refused = refused_hosts(proxy_log)
        if refused and inp.report_refused is not None:
            try:
                inp.report_refused(refused)
            except Exception as exc:  # telling the platform is a courtesy: never let it change the job's outcome
                self._note(inp, f"could not report the refused hosts to the platform: {type(exc).__name__}")
        ignored = set(inp.egress_ignored)
        actionable = [t for t in denied if target_host(t) not in ignored]
        if len(actionable) != len(denied):
            self._note(inp, "refusals the platform marked as ignored do not defer the job: "
                       + ", ".join(t for t in denied if t not in actionable))
        return actionable

    def _run_sandbox(self, name: str, inp: EvalInputs, sockets: Path, config_dir: Path, out_dir: Path,
                     session: EgressSession | None = None) -> bool:
        cmd = sandbox_command(
            self.cfg,
            name,
            image=inp.sandbox_image,
            benchmark_id=inp.view.benchmark_env_id,
            socket_dir=inp.view.socket_dir,
            sockets=self.paths.host(sockets),
            config_dir=self.paths.host(config_dir),
            out_dir=self.paths.host(out_dir),
            task=self.paths.host(inp.task),
            evaluator=self.paths.host(inp.evaluator),
            benchmark=self.paths.host(inp.benchmark),
            network=session.network if session is not None else None,
            env=session.env if session is not None else None,
        )
        try:
            result = self.docker.run(cmd, timeout=self.cfg.pins.eval_timeout_s + SANDBOX_GRACE_S)
        except DockerTimeout:
            self._note(inp, f"the sandbox did not finish in {self.cfg.pins.eval_timeout_s + SANDBOX_GRACE_S} s")
            self._section(inp, "sandbox output until the timeout", self._container_logs(name, SANDBOX_LOG_LINES))
            self.docker.remove(name)
            return True
        except DockerError as exc:
            self._note(inp, f"the sandbox could not be run: {exc}")
            raise Deferred(str(exc)) from exc
        self._section(inp, f"sandbox output (exit {result.returncode})", result.stdout + result.stderr,
                      limit=SANDBOX_SECTION_LIMIT)
        if result.returncode in _DOCKER_FAILED and _find_result_file(out_dir) is None:
            raise Deferred(f"docker could not run the sandbox (exit {result.returncode})")
        return False

    def remove_tree(self, path: Path) -> None:
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return
        scrub_image = self._resolve_scrub_image()
        if scrub_image is None:
            log.warning("job directory %s is still on disk and no local image is known to remove it", path)
            return
        try:
            self.docker.run(
                [
                    "run", "--rm", "--network", "none", "--cap-drop", "ALL",
                    "--security-opt", "no-new-privileges", "--entrypoint", "rm",
                    "-v", f"{self.paths.host(path)}:/job", scrub_image, "-rf", "--", "/job",
                ],
                timeout=600,
            )
        except (DockerError, Deferred):
            log.warning("could not scrub %s with docker", path)
        shutil.rmtree(path, ignore_errors=True)
        if path.exists():
            log.warning("job directory %s is still on disk", path)

    def evaluate(self, inp: EvalInputs) -> Path:
        brain_name = f"unidroid-brain-{inp.label}"
        sandbox_name = f"unidroid-sandbox-{inp.label}"
        sockets = _open_dir(inp.job_dir / "run")
        cache_dir = _open_dir(inp.job_dir / "brain-cache")
        config_dir = _open_dir(inp.job_dir / "config")
        out_dir = _open_dir(inp.job_dir / "out")
        (config_dir / "eval.yaml").write_bytes(inp.eval_config.encode("utf-8"))
        (config_dir / "eval.yaml").chmod(0o644)
        make_readable(inp.submission)
        session: EgressSession | None = None
        try:
            self._note(inp, "stage: brain-comm check")
            self._check(inp, cache_dir)
            self._note(inp, "stage: start the brain")
            self._start_brain(brain_name, inp, sockets, cache_dir)
            self._wait_for_sockets(brain_name, sockets, inp.view)
            session = self._start_egress(inp)
            self._note(inp, "the brain serves its socket; stage: run the sandbox")
            timed_out = self._run_sandbox(sandbox_name, inp, sockets, config_dir, out_dir, session)
            result = _find_result_file(out_dir)
            denied = self._egress_report(inp, session)
            if result is not None:
                self._note(inp, f"the sandbox wrote {result.name} ({result.stat().st_size} bytes)")
                return result
            failure = self._no_result(brain_name, out_dir, timed_out)
            if denied and isinstance(failure, Failed) and str(failure).startswith("evaluation_failed"):
                # The sandbox died with no cause of its own (the brain is up, no timeout) and the proxy refused
                # something: most likely the benchmark needs a host the platform has not listed. Not the miner's doing.
                raise Deferred(
                    "the sandbox ended without a result after the egress proxy refused "
                    + ", ".join(denied[:8]) + "; an admin may have to allow the host(s) it needs "
                    "(Admin, Sandbox egress, Requested hosts)",
                    retry_after_s=900,
                )
            raise failure
        finally:
            self._record_end(inp, brain_name, out_dir)
            self.docker.remove(sandbox_name)
            if session is not None:
                self.egress.stop(session)
            self.docker.remove(brain_name)

    # ---- the job's full log (admins read it). Recording never raises: it must not hide the real outcome.

    @staticmethod
    def _note(inp: EvalInputs, text: str) -> None:
        if inp.log is not None:
            inp.log.note(text)

    @staticmethod
    def _section(inp: EvalInputs, title: str, text: str, *, limit: int | None = None) -> None:
        if inp.log is not None:
            inp.log.section(title, text, **({} if limit is None else {"limit": limit}))

    def _container_logs(self, name: str, lines: int) -> str:
        try:
            return self.docker.logs(name, lines)
        except DockerError as exc:
            return f"(could not read the container logs: {exc})"

    def _record_end(self, inp: EvalInputs, brain_name: str, out_dir: Path) -> None:
        """Before the containers are removed: the brain's own output and how both ended."""
        if inp.log is None:
            return
        try:
            state = self.docker.state(brain_name)
            inp.log.note(f"brain container at the end: {state if state is not None else 'not found'}")
            inp.log.section("brain container logs", self._container_logs(brain_name, BRAIN_LOG_LINES))
            files = sorted(p.name for p in out_dir.iterdir()) if out_dir.is_dir() else []
            inp.log.note(f"files in the sandbox output directory: {', '.join(files) or '(none)'}")
            status = out_dir / STATUS_FILE
            if status.is_file():
                inp.log.section(STATUS_FILE, status.read_text(encoding="utf-8", errors="replace"), limit=8_000)
        except Exception as exc:  # recording must not hide how the job really ended
            inp.log.note(f"could not record the end of the job: {type(exc).__name__}")

    def _no_result(self, brain_name: str, out_dir: Path, timed_out: bool) -> Exception:
        status: dict[str, object] = {}
        try:
            status = json.loads((out_dir / STATUS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        if status.get("stage") in ("gpu", "install", "config"):
            return Deferred(f"the sandbox could not start ({status.get('stage')}: {status.get('code')})")
        state = self.docker.state(brain_name)
        if state is not None and state["status"] not in ("running", "created", "restarting"):
            return self._brain_failure(brain_name, state)
        if timed_out:
            return Failed(f"evaluation_timeout: the evaluation did not finish in {self.cfg.pins.eval_timeout_s} s")
        code = status.get("exit_code")
        return Failed(
            "evaluation_failed: the evaluation ended without a result"
            + (f" (exit {code})" if isinstance(code, int) else "")
        )
