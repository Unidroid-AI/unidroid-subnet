# unidroid-subnet

The Unidroid validator. It scores miners' brain submissions and sets chain weights.

A miner submits a **bundle** (a deterministic stored ZIP with `agent.yaml`, `brain/`, `train/`) and **weights** on
Hugging Face. The validator verifies the miner's sr25519 signature, rebuilds `/submission` from those two parts,
verifies every signed hash (`bundle_sha256`, `agent_yaml_sha256`, `weights_digest`, `commit_sha`, `manifest_hash`),
runs the brain against the benchmark in an isolated two-container split, and posts a signed result with an 11-key
cryptographic attestation. Separately, it turns the platform's weight targets and the metagraph into one weight vector
and sets it on chain.

```
                 ┌──────────────────────── validator (holds the hotkey, no miner code) ───────────────────────┐
 Unidroid API ──▶│ job ─▶ verify sig + hashes ─▶ brain-comm check ─▶ brain/sandbox ─▶ post attested result   │──▶ API
                 └───────────────────────────────────────────────┬────────────────────────────────────────────┘
                                                                 │ Docker socket
                      ┌──────────────────────────────────────────┴──────────────────────────────┐
                      │ shared GPU (or CPU), shared /run/<name>/brain-<i>.sock                  │
              ┌───────▼────────┐                                                        ┌───────▼─────────┐
              │ brain          │ ◀──────────── actions / observations over the socket ─▶│ sandbox         │
              │ miner code     │                                                        │ IsaacLab/MuJoCo │
              │ NO network     │                                                        │ pinned eval_repo│
              │ read-only /sub │                                                        │ benchmark       │
              └────────────────┘                                                        │ NO miner code   │
                                                                                        └─────────────────┘
```

The miner's code and the benchmark never share a container.

## What a job ends as

| Outcome | When | Posted |
|---|---|---|
| `scored` | the evaluation produced a valid score in `[0, 1]` | score, `results` (with 11-key `attestation`) |
| `failed` | the submission is wrong: invalid miner signature, hash or bundle rule mismatch, `brain-comm check` refusal, brain crash or socket timeout, evaluation timeout or invalid result | short sanitized reason + 6-key environment `attestation` |
| `unavailable` | the model cannot be downloaded at the signed commit (repo, commit or token gone), or Hugging Face stayed unreachable across `runtime.fetch_attempts` tries | short sanitized reason + 6-key environment `attestation` |
| *deferred* | the problem is on this validator or the challenge's platform pins/allowlist (`PinError`, bad `eval_config`, Docker/GPU/disk/git/benchmark trouble, expired presigned link) | **nothing**. Retried with bounded backoff (5, 15, 30, then 60 minutes) |

A miner is blamed only for what their submission causes. Missing challenge pins or local allowlist
mismatches (`repos.allowed_orgs`, `sandbox.image_pattern`) raise `PinError` (a `Deferred` subclass) and never post
`failed` against miners.

## Quick start

Requires Linux, Docker (with the NVIDIA container toolkit when `runtime.gpus` is not `"none"`), and a registered
validator hotkey.

```bash
cp .env.example .env                                   # set work dir, API key, wallet, netuid
docker compose run --rm validator check                # config, platform subnet, Docker, git
docker compose up -d validator
```

## Configuration

`.env` is the only configuration file; Compose passes it into the container. A setting named `section.key` in this
document is the variable `UNIDROID_<SECTION>_<KEY>` (`runtime.gpus` is `UNIDROID_RUNTIME_GPUS`). Only the first four
are needed; the rest have defaults. An unset or blank variable uses the default; a malformed number stops startup.

| Variable | Default | Meaning |
|---|---|---|
| `UNIDROID_WORK_DIR` | `/var/lib/unidroid-validator` | jobs, cache, outbox. Compose mounts it at the same path |
| `UNIDROID_API_KEY` | none | Unidroid API key (needed in `full` mode) |
| `UNIDROID_CHAIN_NETUID` | none (required) | the subnet the platform serves |
| `UNIDROID_WALLET_NAME`, `UNIDROID_WALLET_HOTKEY` | `default` | wallet in `~/.bittensor/wallets` |
| `UNIDROID_MODE` | `full` | `weights` sets weights only |
| `UNIDROID_API_URL`, `UNIDROID_API_TIMEOUT_S` | `https://api.unidroid.ai`, `60` | |
| `UNIDROID_CHAIN_NETWORK` | `finney` | |
| `UNIDROID_POLLING_INTERVAL_S`, `UNIDROID_POLLING_JOBS_LIMIT` | `60`, `5` | |
| `UNIDROID_WEIGHTS_INTERVAL_S` | `1800` | |
| `UNIDROID_RUNTIME_GPUS` | `all` | for several devices write `"device=0,1"` with the quotes |
| `UNIDROID_RUNTIME_MAX_WEIGHTS_GB`, `UNIDROID_RUNTIME_MIN_FREE_GB`, `UNIDROID_RUNTIME_FETCH_ATTEMPTS` | `100`, `200`, `4` | |
| `UNIDROID_RUNTIME_HOST_WORK_DIR` | unset | only when the process path and the Docker host path differ; not with the Compose mount |
| `UNIDROID_BRAIN_IMAGE_PATTERN`, `_MEMORY`, `_PIDS_LIMIT`, `_REPLICAS`, `_CHECK_TIMEOUT_S`, `_PULL_TIMEOUT_S` | digest-pinned `ghcr.io/unidroid-ai/brain`, `64g`, `4096`, `1`, `900`, `3600` | |
| `UNIDROID_SANDBOX_IMAGE_PATTERN`, `_MEMORY`, `_SHM_SIZE`, `_PIDS_LIMIT`, `_NETWORK`, `_PULL_TIMEOUT_S` | digest-pinned `ghcr.io/unidroid-ai/sandbox-<engine>`, `32g`, `8g`, `4096`, `none`, `7200` | |
| `UNIDROID_REPOS_ALLOWED_ORGS` | any | comma-separated GitHub organisations a challenge may name |
| `UNIDROID_PINS_EVAL_TIMEOUT_S` | `7200` | |

Commands (`unidroid-validator`, or `docker compose run --rm validator …`):

| Command | What it does |
|---|---|
| `check` | Validates the config, that the platform serves `chain.netuid`, Docker and git. Changes nothing else. |
| `run` | Evaluates jobs and sets weights (`mode: full`), or sets weights only (`mode: weights`). |
| `weights` | Prints the weight vector from the live targets and metagraph. Add `--apply` to set it. |

## Layout

```
src/unidroid_subnet/
  __main__.py     CLI: check / run / weights
  protocol.py     canonical JSON, SS58, sr25519 verification, manifest/weights hashes, payloads (PROTOCOL.md)
  errors.py       Failed, Unavailable, Deferred, PinError, TransientFetch, secret/path sanitizer
  config.py       validator settings from the UNIDROID_* environment
  models.py       Job, EvalView, Outcome, engine-agnostic build_results, environment_attestation
  yaml_min.py     minimal agent.yaml parser, identical to brain-comm
  clients/        talks to the outside world
    api.py          HTTP client, hotkey request signing, parallel HTTP Range downloads with URL refresh
    hf.py           injectable HfClient with manifest_hash precheck and isolated per-job download cache
    chain.py        Bittensor wallet hotkey signer, metagraph, and weight-setting client
  storage/        local files and durable state
    archive.py      single-pass safe ZIP inspection and extraction for miner bundles and benchmarks
    caches.py       private-evicting BenchmarkCache and shallow commit-pinned RepoCache with LRU pruning
    outbox.py       durable Outbox with stale-pin/config eviction and bounded backoff entries
  engine/         the evaluation pipeline
    submission.py   miner signature verification, agent.yaml + weights verification, 11-key attestation
    runtime.py      Docker CLI wrapper and isolated two-container BrainRuntime
    validator.py    JobRunner and Validator polling/posting/weights loops
docker/           the validator image
tests/            shared protocol_vectors.json and unit/integration test suite
```

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest
```

## License

BSD-3-Clause.
