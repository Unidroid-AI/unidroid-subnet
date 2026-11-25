# unidroid-subnet

The Unidroid validator. It scores miners' brain submissions and sets chain weights.

A miner submits a **bundle** (a ZIP with `agent.yaml`, `brain/`, `train/`) and **weights** on Hugging Face. The
validator rebuilds the submission from those two parts, checks every hash the miner signed, runs the brain against
the private benchmark, and posts a signed score. Separately, it turns the platform's weight targets and the
metagraph into one weight vector and sets it on chain.

```
                 ┌──────────────────────── validator (holds the hotkey, no miner code) ───────────────────────┐
 Unidroid API ──▶│ job ─▶ fetch bundle + weights ─▶ check hashes ─▶ brain-comm check ─▶ post signed result    │──▶ API
                 └───────────────────────────────────────────────┬────────────────────────────────────────────┘
                                                                 │ Docker socket
                      ┌──────────────────────────────────────────┴──────────────────────────────┐
                      │ shared GPU, shared /run/<name>/brain-<i>.sock                            │
              ┌───────▼────────┐                                                        ┌───────▼─────────┐
              │ brain          │ ◀──────────── actions / observations over the socket ─▶│ sandbox         │
              │ miner code     │                                                        │ Isaac Sim + Lab │
              │ NO network     │                                                        │ isaac-eval      │
              │ read-only /sub │                                                        │ private benchmark│
              └────────────────┘                                                        │ NO miner code   │
                                                                                        └─────────────────┘
```

The miner's code and the private benchmark never share a container.

## What a job ends as

| Outcome | When | Posted |
|---|---|---|
| `scored` | the evaluation produced a score | score, `results`, attestation |
| `failed` | the submission is wrong: a hash or rule differs, `brain-comm check` refuses it, the brain crashes or never opens its socket, the evaluation times out or yields no valid score | a short reason the miner can act on |
| `unavailable` | the model cannot be downloaded at the signed commit (repo, commit or token gone), or Hugging Face stayed unreachable for several tries | a short reason |
| *deferred* | the problem is on this validator or the platform: a repository with no pin, an image that is a tag, a bad eval config, Docker, GPU, disk, git or benchmark trouble, an expired link | **nothing**. The job is retried later (5, 15, 30, then 60 minutes) |

A miner is blamed only for what their submission causes. The error text a miner sees never carries a token, a signed
URL, a host path or anything from the private benchmark.

## Quick start

Requires Linux, Docker with the NVIDIA container toolkit, a GPU, Python 3.11+ (only to run it outside Docker), and a
registered validator hotkey.

```bash
cp .env.example .env                                   # set UNIDROID_WORK_DIR
cp config/validator.example.yaml config/validator.yaml # set api.key, wallet (and netuid)
docker compose run --rm validator check                # config, platform subnet, Docker, git
docker compose up -d validator
```

There is nothing challenge-specific to configure. Each challenge carries its own pins: the commits of the task
package, the evaluator and brain-comm, and a digest of `ghcr.io/unidroid-ai/sandbox-<engine>` published from the
unidroid-sandbox repository (`sandbox-isaaclab`, `sandbox-mujoco`, and further versions of each). The validator
fetches those commits and pulls that image on demand. It does not build the image, and a new challenge needs no
change to this file or a restart.

Commands (`unidroid-validator`, or `docker compose run --rm validator …`):

| Command | What it does |
|---|---|
| `check` | Validates the config, that the platform serves `chain.netuid`, Docker and git. Changes nothing else. |
| `run` | Evaluates jobs and sets weights. |
| `weights` | Prints the weight vector from the live targets and metagraph. Add `--apply` to set it. |

## What it trusts and what it does not

* **Repositories.** The challenge pins `task_commit`, `eval_commit` and `brain_comm_commit` (full SHAs), so every
  validator runs the same code. There is no "latest" and no per-validator pin. A checkout is verified to be exactly
  that commit before every use and mounted read-only. `repos.allowed_orgs` (optional) limits which GitHub
  organisations a challenge may name.
* **API key and hotkey.** `api.key` in `config/validator.yaml` (keep that file private) authorises reading the queue of
  submissions to evaluate, which carries no secret. It is sent only for that request. Everything that releases a
  secret is signed with the hotkey: fetching one submission (the miner's token and bundle link) and downloading the
  benchmark. A result is not signed as a request; its payload is.
* **Brain images** must be pinned by digest and match `brain.image_pattern`. A tag never runs.
* **The sandbox image** is the challenge's `sandbox_image`. It must match `sandbox.image_pattern`
  (`ghcr.io/unidroid-ai/sandbox-<engine>@sha256:…`) and the pulled image must carry that digest. A tag never runs. The
  digest selects the engine and the version, so every validator runs the same sandbox for a challenge.
* **Missing or disallowed pins.** A job whose challenge lacks a pin, names a malformed commit, or names a repository
  or image this validator does not allow is posted as `failed` with a reason that names the challenge. The platform
  also withholds unpinned challenges from the queue, so this is a second line of defence.
* **The brain container** has no network, a read-only root and a read-only `/submission`, no capabilities, memory and
  process limits, and a per-job `/cache`. It never sees the benchmark, the miner's token or this process's environment.
* **The sandbox** has no network and no miner code. It installs the pinned task package and brain-comm offline from
  read-only mounts and runs isaac-eval from the pinned checkout.
* **The submission** is checked twice: by the platform when it was uploaded, and again here, by the same rules,
  before anything is extracted. The ZIP is read without trusting its headers and written with plain permissions.
* **Secrets** (the miner's Hugging Face token and bundle link) live in memory only, are passed explicitly per job (the
  validator's own `HF_TOKEN` is never used), and are scrubbed from every error text and log line.
* **Results** are kept on disk until the platform accepts or refuses them, so a failed post never costs a repeated
  evaluation. Signatures are made at post time, so a retry carries a fresh timestamp.

## Layout

```
src/unidroid_subnet/
  protocol.py     canonical JSON, hashes, request and result payloads (PROTOCOL.md)
  errors.py       scored, failed, unavailable, deferred
  config.py       the validator config
  yaml_min.py     the agent.yaml parser, copied from brain-comm
  api.py          the platform: the queue, signed fetches, and the job they describe
  submission.py   the bundle rules, the Hugging Face weights, and /submission
  sources.py      the private benchmark and the pinned git checkouts
  runtime.py      the Docker CLI and the brain/sandbox split
  validator.py    one job, the outbox, and the loops that post scores and set weights
  chain.py        the hotkey, the metagraph, and the weight vector
docker/           the validator image. The sandbox image is published by unidroid-sandbox
config/           example configs
tests/            protocol vectors and the test suite
```

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest
```

The tests need neither Docker, a GPU nor a chain node. They check the code against the platform's reference vectors
(`tests/protocol_vectors.json`), the bundle rules against a real platform-built ZIP, the isolation flags of every
container, every outcome of the brain/sandbox split with a scripted Docker, and the pinned checkouts with real git.
The sandbox entrypoint is tested in unidroid-sandbox. Tests that need git skip when it is missing.

## License

BSD-3-Clause.
