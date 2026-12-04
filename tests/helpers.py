# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared test helpers: a platform-identical bundle ZIP, a signer, and fakes for Docker, Hugging Face and the API."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import sr25519

from unidroid_subnet import protocol

VECTORS = json.loads((Path(__file__).parent / "protocol_vectors.json").read_text(encoding="utf-8"))
MINER_KEYPAIR = sr25519.pair_from_seed(bytes.fromhex(VECTORS["seed_hex"]))
MINER_HOTKEY = VECTORS["ss58"]

HEX_A = "a" * 40
HEX_B = "b" * 40
HEX_C = "c" * 40
IMAGE = "ghcr.io/unidroid-ai/brain@sha256:" + "d" * 64
SANDBOX_IMAGE = "ghcr.io/unidroid-ai/sandbox-isaaclab@sha256:" + "e" * 64
TASK_REPO = "https://github.com/Unidroid-AI/task-franka-tabletop"
EVAL_REPO = "https://github.com/Unidroid-AI/isaac-eval"
PROTOCOL = "1.0"
COMMIT = "0123456789abcdef0123456789abcdef01234567"

EVAL_YAML = """\
runtime: brain
task_type: manipulation
benchmark_env_id: franka-tabletop-v13
brain:
  socket_dir: /run/brain
  step_timeout_s: 60
  open_loop_horizon: 8
  connect_wait_s: 900
  placement: paired
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def zip_bytes(files: dict[str, bytes], *, deflate: bool = False, extra: dict | None = None) -> bytes:
    """The deterministic archive of PROTOCOL.md section 4: sorted, stored, 1980 timestamp, mode 0644."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for path, data in sorted(files.items()):
            info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED if deflate else zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            for key, value in (extra or {}).get(path, {}).items():
                setattr(info, key, value)
            zf.writestr(info, data)
    return buf.getvalue()


def agent_yaml(weights: dict[str, str]) -> bytes:
    lines = ["entry: policy:Brain", "horizon: 15", "action_dim: 8", "weights:"]
    lines += [f"  {path}: {digest}" for path, digest in sorted(weights.items())]
    return ("\n".join(lines) + "\n").encode()


def weights_digest(weights: dict[str, str]) -> str:
    lines = "".join(f"{p}:{d}\n" for p, d in sorted(weights.items()))
    return sha256(lines.encode())


class Submission:
    """A consistent miner submission: bundle bytes, weights files, and every signed hash."""

    def __init__(self, weight_files: dict[str, bytes] | None = None):
        self.weight_files = weight_files or {"model.safetensors": b"weights-bytes", "config.json": b'{"a": 1}'}
        self.declared = {p: sha256(d) for p, d in self.weight_files.items()}
        self.agent_yaml = agent_yaml(self.declared)
        self.files = {
            "agent.yaml": self.agent_yaml,
            "brain/policy.py": b"class Brain:\n    pass\n",
            "train/README.md": b"how it was trained\n",
        }
        self.zip = zip_bytes(self.files)
        entries = [(p, d) for p, d in self.declared.items()] + [(".gitattributes", "abc")]
        self.manifest_hash = protocol.manifest_hash(entries)

    @property
    def bundle(self) -> dict:
        return {
            "url": "https://files.example/bundle.zip?X-Sig=SECRET",
            "sha256": sha256(self.zip),
            "size_bytes": len(self.zip),
            "agent_yaml_sha256": sha256(self.agent_yaml),
            "weights_digest": weights_digest(self.declared),
        }


def sign_miner_payload(payload: dict) -> str:
    return sr25519.sign(MINER_KEYPAIR, protocol.canonical_json(payload)).hex()


def make_job(sub: Submission | None = None, **overrides) -> dict:
    sub = sub or Submission()
    job = {
        "job_id": "7:private",
        "submission_id": 7,
        "challenge_id": "pi05-tabletop-s1",
        "model_family": "pi0.5",
        "brain": {
            "id": "pi0.5-v0",
            "family": "pi0.5",
            "model_type": "vla",
            "image": IMAGE,
            "max_gpu_mem_gb": 24,
            "submission_code": False,
            "submission_mode": "bundle",
        },
        "phase": "private",
        "hotkey": MINER_HOTKEY,
        "hf_repo": "alice/pi05",
        "commit_sha": COMMIT,
        "manifest_hash": sub.manifest_hash,
        "hf_token": "hf_" + "x" * 30,
        "payload": {"type": "unidroid.submission"},
        "signature": "",
        "task_repo": TASK_REPO,
        "eval_repo": EVAL_REPO,
        "eval_config": EVAL_YAML,
        "config_sha256": sha256(EVAL_YAML.encode("utf-8")),
        "task_commit": HEX_B,
        "eval_commit": HEX_C,
        "sandbox_image": SANDBOX_IMAGE,
        "benchmarks": [{"benchmark_id": "franka-tabletop-v13", "sha256": "e" * 64, "size_bytes": 10, "source": "hosted"}],
        "deadline": "2026-11-10T00:00:00Z",
        "bundle": sub.bundle,
    }
    if "eval_config" in overrides and "config_sha256" not in overrides and isinstance(overrides["eval_config"], str):
        job["config_sha256"] = sha256(overrides["eval_config"].encode("utf-8"))
    job.update(overrides)
    if "signature" not in overrides and isinstance(job.get("payload"), dict):
        job["signature"] = sign_miner_payload(job["payload"])
    return job


class FakeSigner:
    ss58 = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"

    def __init__(self):
        self.signed: list[bytes] = []

    def sign(self, message: bytes) -> str:
        self.signed.append(message)
        return hashlib.sha512(message).hexdigest()


class FakeHf:
    """Stands in for ``HfClient``: serves the weights of a ``Submission``."""

    def __init__(
        self,
        sub: Submission,
        *,
        sha: str = COMMIT,
        error: Exception | None = None,
        extra_files: dict[str, bytes] | None = None,
        snapshot=None,
    ):
        from unidroid_subnet.clients import hf as real

        self.real = real
        self.sub = sub
        self.sha = sha
        self.error = error
        self.extra = extra_files or {}
        self.snapshot = snapshot
        self.calls: list[str] = []

    def valid_sha(self, value):
        return self.real.valid_sha(value)

    def resolve(self, repo, sha, token):
        self.calls.append("resolve")
        if self.error:
            raise self.error
        if self.snapshot is not None:
            return self.snapshot
        files = [
            self.real.RepoFile(p, hashlib.sha256(d).hexdigest(), len(d), True)
            for p, d in self.sub.weight_files.items()
        ]
        files.append(self.real.RepoFile(".gitattributes", "abc", 10, False))
        return self.real.Snapshot(repo, self.sha, tuple(files))

    def precheck(self, snapshot, commit_sha, declared, *, max_weights_gb, expected_manifest_hash=""):
        return self.real.precheck(
            snapshot,
            commit_sha,
            declared,
            max_weights_gb=max_weights_gb,
            expected_manifest_hash=expected_manifest_hash,
        )

    def download(self, repo, sha, token, dest, *, cache_dir=None):
        self.calls.append("download")
        dest.mkdir(parents=True, exist_ok=True)
        for path, data in {**self.sub.weight_files, **self.extra}.items():
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        (dest / ".gitattributes").write_text("*.safetensors filter=lfs\n")
        (dest / ".cache").mkdir(exist_ok=True)
        (dest / ".cache" / "x").write_text("cache")


class FakeApi:
    """Stands in for ``Api``: serves bundle bytes by URL and records posts."""

    def __init__(self, downloads: dict[str, bytes] | None = None):
        self.downloads = downloads or {}
        self.posted: list[dict] = []
        self.post_error: Exception | None = None
        self.jobs_response: list[dict] = []
        self.fetch_calls: list[int] = []
        self.fetch_error: Exception | None = None
        self.targets_response: dict = {}
        self.platform_response: dict = {"netuid": 131, "network": "finney"}
        self.benchmark_calls: list[str] = []
        self.egress_response: dict = {"hosts": [], "digest": "", "port": 443}
        self.egress_error: Exception | None = None
        self.egress_calls = 0
        self.refused_reports: list[tuple[list, str | None]] = []
        self.refused_error: Exception | None = None

    def report_refused(self, refused, job=None):
        if self.refused_error is not None:
            raise self.refused_error
        self.refused_reports.append((list(refused), job))
        return {"recorded": len(refused), "skipped": 0}

    def egress(self):
        self.egress_calls += 1
        if self.egress_error is not None:
            raise self.egress_error
        return self.egress_response

    def download_to(self, url, target, *, max_bytes, expected_bytes=0, refresh=None):
        from unidroid_subnet.clients.api import ApiError

        base = url.split("?")[0]
        data = self.downloads.get(url) if url in self.downloads else self.downloads.get(base)
        if data is None:
            raise ApiError(403, "the download link was refused or has expired")
        if len(data) > max_bytes:
            raise ApiError(0, "too large")
        target.write_bytes(data)
        return sha256(data), len(data)

    def benchmark_download(self, benchmark_id):
        self.benchmark_calls.append(benchmark_id)
        return {
            "url": "https://files.example/bench.zip",
            "sha256": "e" * 64,
            "size_bytes": 10,
            "benchmark_id": benchmark_id,
        }

    def post_result(self, payload, signature, results, error, *, attestation=None, log=None, artifacts=None):
        if self.post_error is not None:
            raise self.post_error
        entry = {"payload": payload, "signature": signature, "results": results, "error": error}
        if attestation is not None:
            entry["attestation"] = attestation
        if log is not None:
            entry["log"] = log
        if artifacts is not None:
            entry["artifacts"] = artifacts
        self.posted.append(entry)
        return {"evaluation_id": 1, "status": payload["status"], "stake": 0.0}

    def queue(self, limit):
        done = {(p["payload"]["submission_id"], p["payload"]["phase"]) for p in self.posted}
        listed = [
            j
            for j in self.jobs_response
            if not isinstance(j, dict) or (j.get("submission_id"), j.get("phase")) not in done
        ][:limit]
        out = []
        for job in listed:
            if isinstance(job, dict):
                job = {k: v for k, v in job.items() if k != "hf_token"}
                if isinstance(job.get("bundle"), dict):
                    job["bundle"] = {k: v for k, v in job["bundle"].items() if k != "url"}
            out.append(job)
        return out

    def fetch(self, submission_id):
        from unidroid_subnet.clients.api import ApiError

        self.fetch_calls.append(submission_id)
        if self.fetch_error is not None:
            raise self.fetch_error
        for job in self.jobs_response:
            if isinstance(job, dict) and job.get("submission_id") == submission_id:
                return {"submission_id": submission_id, "hf_token": job.get("hf_token"), "bundle": job.get("bundle")}
        raise ApiError(404, "submission not found")

    def weight_targets(self):
        return self.targets_response

    def platform(self):
        return self.platform_response


def completed(returncode=0, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


# ---------------------------------------------------------------- config, Docker and runtime fakes

def make_config(work_dir: Path, **sections):
    from unidroid_subnet.config import parse_config

    data = {
        "chain": {"netuid": 131},
        "runtime": {"work_dir": str(work_dir), "min_free_gb": 0},
        "pins": {"eval_timeout_s": 600},
    }
    for key, value in sections.items():
        data[key] = {**data.get(key, {}), **value} if isinstance(value, dict) else value
    return parse_config(data)


def mount_source(args: list[str], container_path: str) -> Path | None:
    for i, arg in enumerate(args[:-1]):
        if arg == "-v":
            host, separator, container = args[i + 1].partition(":/")
            if separator and "/" + container.split(":")[0] == container_path:
                return Path(host)
    return None


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeDocker:
    def __init__(self, work_hash: str | None = None):
        from unidroid_subnet.engine.runtime import Result

        self.Result = Result
        self.calls: list[list[str]] = []
        self.removed: list[str] = []
        self.check = Result(0, '{"ok": true}', "")
        self.start = Result(0, "container-id", "")
        self.sandbox = self.write_result
        self.create_sockets = True
        self.brain_state = {"status": "running", "exit_code": 0, "oom": False}
        self.logs_text = ""
        self.present = True
        self.pull_error = None
        self.digests = None
        self.local_images: list[str] = []
        self.scrub = Result(0, "", "")
        self.leftovers: list[str] = []
        self.info_error = None
        # Both images carry brain-comm's protocol label, as the published ones do.
        self.labels: dict[str, dict[str, str]] = {}
        self.labels_error = None
        # The egress proxy (engine/egress.py): "network create/connect" and "run -d unidroid-egress-*" results, the
        # state `docker inspect` reports for the proxy, and its log.
        self.network_create = Result(0, "net-id", "")
        self.network_connect = Result(0, "", "")
        self.proxy_start = Result(0, "proxy-id", "")
        self.proxy_inspect = Result(0, "running healthy", "")
        self.proxy_log = ""
        self.leftover_networks: list[str] = []
        self.removed_networks: list[str] = []

    def networks_with_prefix(self, prefix):
        return [n for n in self.leftover_networks if n.startswith(prefix)]

    def remove_network(self, name):
        self.removed_networks.append(name)

    def image_labels(self, ref):
        if self.labels_error:
            raise self.labels_error
        return self.labels.get(ref, {"ai.unidroid.brain-comm.protocol": PROTOCOL})

    def write_result(self, args, score=0.5):
        out = mount_source(args, "/out")
        (out / "evaluation_result.json").write_text(
            json.dumps({"score": score, "metadata": {"success_rate": score, "total_episodes": 10}})
        )
        return self.Result(0, "", "")

    def _behave(self, behaviour, args):
        if isinstance(behaviour, BaseException):
            raise behaviour
        return behaviour(args) if callable(behaviour) else behaviour

    def run(self, args, *, timeout=None):
        self.calls.append(list(args))
        if "--entrypoint" in args and "rm" in args:
            return self._behave(self.scrub, args)
        if "check" in args and "brain-comm" in args:
            return self._behave(self.check, args)
        if args[:2] == ["network", "create"]:
            return self._behave(self.network_create, args)
        if args[:2] == ["network", "connect"]:
            return self._behave(self.network_connect, args)
        if args[:2] == ["network", "rm"]:
            self.removed_networks.append(args[-1])
            return self.Result(0, "", "")
        if args[:1] == ["inspect"]:
            return self._behave(self.proxy_inspect, args)
        if args[:1] == ["logs"]:
            return self.Result(0, self.proxy_log, "")
        if "-d" in args and any(a.startswith("unidroid-egress-") for a in args):
            return self._behave(self.proxy_start, args)
        if "-d" in args:
            result = self._behave(self.start, args)
            if result.returncode == 0 and self.create_sockets:
                sockets = mount_source(args, "/run/brain")
                (sockets / "brain-0.sock").write_text("")
            return result
        return self._behave(self.sandbox, args)

    def info(self):
        if self.info_error:
            raise self.info_error

    def image_present(self, ref):
        return self.present

    def image_repo_digests(self, ref):
        if self.digests is None:
            return [ref] if isinstance(ref, str) and "@" in ref else []
        return self.digests

    def local_digest_refs(self):
        return list(self.local_images)

    def pull(self, ref, *, timeout):
        self.calls.append(["pull", ref])
        if self.pull_error:
            raise self.pull_error
        self.present = True

    def state(self, name):
        if name in self.removed:
            return None
        return self.brain_state if name.startswith("unidroid-brain-") else {"status": "exited", "exit_code": 0, "oom": False}

    def logs(self, name, tail=40):
        return self.logs_text

    def names_with_prefix(self, prefix):
        return [n for n in self.leftovers if n.startswith(prefix)]

    def remove(self, name):
        self.removed.append(name)
