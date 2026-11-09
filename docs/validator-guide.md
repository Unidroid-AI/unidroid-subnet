# Validator guide

How to run the Unidroid validator. The README explains what it does; this explains how to operate it.

## 1. Requirements

| | |
|---|---|
| OS | Linux with Docker Engine |
| GPU | NVIDIA, with the driver and the NVIDIA container toolkit (`docker run --gpus all nvidia-smi` must work). The brain and the sandbox share it. |
| Disk | At least `runtime.min_free_gb` (default 200 GB) free in the work directory: benchmarks, pinned repositories, and each job's weights (up to `runtime.max_weights_gb`) |
| Network | The API, GitHub (pinned repositories), Hugging Face, `ghcr.io` (brain and sandbox images), and the chain endpoint. The brain and the sandbox have none. |
| Wallet | A hotkey registered on the subnet, with a validator permit. Only the hotkey is read; the coldkey is never loaded. |

Use a machine dedicated to validating. The validator controls the host's Docker through the socket, which is root on
that host (see Security).

## 2. Set up

1. **Configuration.** `cp .env.example .env` and set `UNIDROID_WORK_DIR` (an absolute path). `cp
   config/validator.example.yaml config/validator.yaml` and set at least `chain.netuid`, `wallet.name`,
   `wallet.hotkey`, `runtime.work_dir` (the same path as `UNIDROID_WORK_DIR`), `pins`, and `sandbox.image`.
2. **Pins.** For every challenge you evaluate, list its `task_repo` and `eval_repo` under `pins.repos` with a full
   40-character commit you have reviewed, and set `pins.brain_comm_commit`. The platform gives only links, so this is
   how you choose the code that runs next to the private benchmark. A job whose repository is not listed waits, and
   the log says which one to add:

   ```
   job 12:private deferred (attempt 1, retry in 300 s): task_repo 'https://github.com/...' has no commit in pins.repos
   ```

   GitHub names are case-insensitive; `https://github.com/Org/Repo.git` and `…/org/repo` are the same pin.
3. **Sandbox image.** Set `sandbox.image` to the digest of the engine and version this validator should run,
   published by [unidroid-sandbox](https://github.com/Unidroid-AI/unidroid-sandbox). Isaac Lab 6.1 / 3.0 is
   `ghcr.io/unidroid-ai/sandbox-isaaclab@sha256:…`. MuJoCo 4.0.0 is `ghcr.io/unidroid-ai/sandbox-mujoco@sha256:…`.
   A tag is refused. The validator pulls it on startup when it is not already local. The run uses the pinned
   checkout mounted into the container, never a copy baked into the image. When a pin needs a dependency the image
   does not have, publish a new digest of that engine and point `sandbox.image` at it.
4. **Check.** `docker compose run --rm validator check` prints `ok: …` or the reason it cannot run. It verifies the
   config, that the platform reports the same subnet as `chain.netuid`, that Docker answers, that the sandbox image
   is pinned by digest and present (pulling it if needed), and that git is installed.
5. **Look at the weights before setting them.** `docker compose run --rm validator weights` prints the vector the
   validator would set and changes nothing. Add `--apply` to set it once by hand.
6. **Run.** `docker compose up -d validator`, then `docker compose logs -f validator`.

Without Docker Compose: `pip install .`, then `unidroid-validator --config config/validator.yaml check` and `run`. Run
it under a supervisor that sends SIGTERM and waits (the validator removes its containers on SIGTERM), and set
`runtime.host_work_dir` only if `work_dir` is a mount of a different host path.

## 3. What happens to a job

The validator polls for jobs, takes the first one that is ready, and finishes it before polling again (a job's bundle
link lasts about ten minutes and an evaluation can take hours, so a queue of links would expire).

1. Parse the eval config; find the benchmark it names (`benchmark_env_id`) among the job's benchmarks.
2. Check free disk. Check out the pinned task, isaac-eval and brain-comm repositories. Download and verify the
   benchmark (only the one the config names). Check the brain image. **All of this comes before the miner's files are
   touched**, so a validator that is not ready never downloads their weights or holds their token.
3. Download the bundle and require its sha256; extract it under the bundle rules; require `agent.yaml` to hash to
   `agent_yaml_sha256` and its `weights:` map to give `weights_digest`.
4. List the Hugging Face commit with the miner's token, compare it to `agent.yaml` before downloading, download it,
   drop what Hugging Face adds (`.cache/`, `.gitattributes`, an undeclared README), and hash every file.
5. `brain-comm check` in the brain image (no network, read-only).
6. Start the brain (`brain-comm serve`) and wait for `brain-<i>.sock` in the shared socket directory.
7. Start the sandbox. It installs the pinned task package and brain-comm offline, runs isaac-eval against the brain
   sockets with the private benchmark, and writes `evaluation_result.json`.
8. Build `results` (score, `success_rate`, `episodes`, attestation), sign the payload, post it.
9. Remove both containers and the job directory, in every case.

The attestation holds only hashes this validator checked itself: `commit_sha`, `bundle_sha256`,
`agent_yaml_sha256` and `weights_digest`.

## 4. Reading the log

A job that is **deferred** never reaches the miner. Common reasons and what to do:

| Log says | Meaning | Do |
|---|---|---|
| `has no commit in pins.repos` | the job names a repository you have not pinned | review it, add the pin, restart (the config is read once, at start-up) |
| `not pinned by digest` | the challenge's brain image is a tag, or outside `brain.image_pattern` | nothing on your side: report it to the subnet owner |
| `eval_config must set 'runtime: brain'` / `needs a valid 'benchmark_env_id'` / `brain.socket_dir must be /run/<name>` | the challenge's eval config is not one this validator can run | report it to the subnet owner |
| `only N GB free` | the work directory is nearly full | free space, or lower `runtime.min_free_gb` knowingly |
| `docker could not be run` / `docker pull … failed` / `the Docker daemon is not reachable` | Docker is down or the image cannot be pulled | fix Docker; check access to `ghcr.io` |
| `docker could not run the sandbox (exit 125)` / `the sandbox could not start (gpu: 3)` | no GPU in the container | check `docker run --gpus all … nvidia-smi` |
| `the sandbox could not start (install: 4)` | the pinned task package could not be installed offline | the task needs a dependency the published image lacks, or the pinned commit is not installable. A new dependency needs a new sandbox digest |
| `git fetch failed` / `fetched X, expected Y` | the pinned commit cannot be fetched | check the commit exists on GitHub; check network |
| `benchmark …` | the benchmark download, hash or archive was refused | usually transient; if it repeats, report it |
| `job … differs from the miner's signed payload` / `incomplete bundle record` | the platform's record is inconsistent | report it to the subnet owner |
| `bundle download … the download link was refused or has expired` | the link expired before the download | nothing: the next poll brings a new one |

Deferred jobs are retried after 5, 15, 30, then every 60 minutes. A job that crashes the validator's own code is
deferred the same way, with a stack trace in the log.

**Failed** and **unavailable** results are posted with their reason. The reasons you will see most: `sha256 differs`,
`brain-comm check failed: …`, `the brain exited with code N before serving`, `brain_timeout`, `evaluation_timeout`,
`evaluation_failed`, `… was not found`/`access … was refused` (Hugging Face).

## 5. Operations

* **Work directory.** `jobs/` holds one directory per running job and is emptied at the end of each job and at start-up;
  `cache/` holds benchmarks (by sha256) and pinned checkouts (by commit); `outbox/` holds results not yet accepted.
  Leave `outbox/` alone: it is what keeps a failed post from costing an evaluation. Delete old entries under `cache/`
  to reclaim space; they are fetched again when needed.
* **Updating a pin.** Edit `pins.repos`. If isaac-eval's dependencies changed, set `sandbox.image` to the new
  published digest. Restart. Deferral timers are in memory, so after a restart every waiting job is tried again
  at once, with the new pins.
* **A validator that died mid-job** leaves containers named `unidroid-brain-*` and `unidroid-sandbox-*` and a job
  directory; start-up removes them.
* **Shutting down.** SIGTERM removes the running job's containers and exits; the job is evaluated again next time.
  `docker compose stop` waits up to 120 s for that.
* **Weights.** Set every `weights.interval_s` (default 30 minutes) on their own thread, so a long evaluation never delays
  them. A failure is logged and retried in 5 minutes. `weights` prints the current vector at any time.

## 6. Security

What the design relies on, and what it does not cover.

* **Two containers, one boundary.** The miner's code runs only in the brain container: no network, no capabilities
  (`--cap-drop ALL`, `no-new-privileges`), read-only root and `/submission`, memory, swap and process limits, a
  per-job `/cache`. It receives no environment from the validator. The private benchmark and the evaluator are in the
  sandbox, which runs no miner code. They meet only on a Unix socket, which carries the brain's actions and the
  simulator's observations, and the shared directory must hold nothing but the sockets (checked).
* **The GPU is shared** by both containers. A GPU-level attack on the driver is outside this design; it is the same
  exposure any shared-GPU evaluation has.
* **The Docker socket** gives the validator container root on the host. Compromise of the validator process is
  compromise of the host. Dedicate the machine, keep the wallet's hotkey as the only key on it, and keep `docker.sock`
  off every other container (the brain and the sandbox never get it).
* **Downloads from the miner.** The ZIP is parsed under strict rules with a second path check at write time. The
  Hugging Face files are written by `huggingface_hub` and then must match `agent.yaml` hash for hash, with no hidden
  files and no symlinks. Nothing from either is executed on the host; it runs only inside the brain container.
* **Secrets.** The miner's Hugging Face token is used for the listing and the download and for nothing else; the
  validator's own `HF_TOKEN` is not used. The token and the bundle link are held in memory, never written to the
  outbox or a log, and scrubbed from errors. HTTP client loggers are set to WARNING because they would print signed
  links.
* **Pinned code.** The task package and isaac-eval run with the private benchmark, so the pin is a trust decision:
  review a commit before pinning it. The sandbox image is the same kind of decision, made once for every validator:
  only a digest of `ghcr.io/unidroid-ai/sandbox-<engine>` runs, and the digest selects the version.
* **What this does not defend against:** a brain that plays the evaluation (that is the benchmark's job), a bug in
  Docker's isolation, or a pinned repository that is malicious.

## 7. Limits of what has been verified

The test suite runs without Docker, a GPU, or a chain node. It covers the protocol (against the platform's reference
vectors and a real platform-built ZIP), the bundle and weight rules, every outcome of the brain/sandbox split with a
scripted Docker, the pinned checkouts with real git, and the chain adapters against a fake of the SDK calls they
make. The sandbox entrypoint is tested in the unidroid-sandbox repository. It has **not** run an evaluation on
Isaac Sim, pulled the sandbox image, started a real container, or set weights on a real chain. Do a first run on
the test network or with `weights` (dry run) and a single test job before trusting a new setup, and read the
sandbox's first output.
