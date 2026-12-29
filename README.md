<div align="center">

<a href="https://unidroid.ai">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-light.svg">
    <img alt="Unidroid" src="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-light.svg" width="320">
  </picture>
</a>

### unidroid-subnet: the Unidroid validator

Scores robot brains in an isolated sandbox and sets weights on chain.

![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)
![Python](https://img.shields.io/badge/python-3.11%2B-green)

[**Website**](https://unidroid.ai) &nbsp;|&nbsp; [**Challenges**](https://unidroid.ai/challenges) &nbsp;|&nbsp; [**Docs**](https://unidroid.ai/docs) &nbsp;|&nbsp; [**Discord**](https://discord.gg/t9bffmszS4) &nbsp;|&nbsp; [**X**](https://x.com/UnidroidAI)

</div>

---

## What is Unidroid?

Unidroid runs open **challenges for robot brains**: VLAs, world-action models and world models. Miners train and submit
a brain. Independent validators run it against a simulator benchmark. The best brains top the leaderboard and earn
rewards. This repo is the validator.

- **Signed.** Every hash in a submission is verified before anything runs.
- **Isolated.** Miner code and the benchmark never share a container.
- **Attested.** Each score carries a cryptographic record of what ran.

## How it works

```
                ┌───────────── validator (hotkey, no miner code) ─────────────┐
 Unidroid API ─▶│ job ─▶ verify ─▶ brain-comm check ─▶ run ─▶ post result     │─▶ API
                └──────────────────────────┬──────────────────────────────────┘
                                           │ Docker socket
                      ┌────────────────────┴────────────────────┐
              ┌───────▼────────┐   unix socket   ┌──────────────▼──┐
              │ brain          │ ◀─────────────▶ │ sandbox         │
              │ miner code     │                 │ IsaacLab/MuJoCo │
              │ no network     │                 │ pinned eval repo│
              └────────────────┘                 └─────────────────┘
```

Separately, the validator turns platform weight targets and the metagraph into one weight vector and sets it on chain.

## Weights: challenge lane and dataset lane

Every validator computes the same weight vector from the platform's targets and the metagraph. Miner emission is
split in two lanes:

| Lane | Share | Goes to |
|---|---|---|
| Dataset | `R`, set by the platform admins (60% by default), applied as sent | One pinned vault hotkey (UID 1 in default) |
| Challenge | `1 - R` | +1% to each Contest #1 leader, then the podium pool, as in [PROTOCOL.md](https://github.com/Unidroid-AI/unidroid-backend/blob/main/PROTOCOL.md) section 9 |

Anything not allocated burns to UID 0, including the dataset share when the vault is not in the metagraph. The leader
bonus is an absolute 1% taken from the challenge lane.

- `R` is not a validator setting. Admins set it on the platform and every validator reads the same `dataset_reserve`
  from `GET /v1/weights/targets`. A validator applies it as sent and only rejects values outside 0 to 1.
- The vault hotkey is a constant in `clients/chain.py`; moving it needs a new validator release. A network with no
  pinned vault has no dataset lane.
- Admins can switch the lane off (`dataset_lane_enabled` of the same endpoint; on by default and when absent). Off,
  `R` burns to UID 0 and the challenge lane stays `1 - R`.

`unidroid-validator weights` prints the lane and the vector without setting anything. The vault pays dataset
contributors off-chain, weekly, by verified points.

### Why a dataset lane

Good robot data is the scarce input to good brains, and challenges rank models without producing it.

- **Data needs its own reward.** A challenge pays a few winners. A standing share of emission pays people to collect
  and verify datasets before there is a buyer.
- **Fairer challenges.** Datasets are in the public catalog and open to every miner, so scores reflect model quality,
  not private data.
- **Lasts longer than a season.** A verified dataset serves every later model and challenge.
- **Bounded.** The platform sets the split within fixed limits in the validator.

## Evaluation outcomes

| Outcome | Meaning | Posted |
|---|---|---|
| ✅ `scored` | Valid score in `[0, 1]` | Score and attestation |
| ❌ `failed` | Bad signature, hash or bundle, brain crash, timeout, invalid result | Reason and attestation |
| ⚠️ `unavailable` | Model can't be downloaded at the signed commit | Reason and attestation |
| ⏳ deferred | Validator or platform problem (pins, Docker, GPU, disk) | Nothing; retried with backoff |

Miners are blamed only for what their submission causes.

When the evaluator reports a per-axis breakdown (`metadata.axes` in `evaluation_result.json`), the validator rebuilds it
from validated counts and posts it as `results["axes"]`, inside the signed result. Only known axes are kept, a level
needs at least 5 episodes (and the evaluator's own minimum), `overall` must match `metrics.episodes`, and the rate and
95% interval are recomputed from the counts. It is informational, never part of the score, so anything unexpected drops
the block and never costs the result. See `PROTOCOL.md` in `unidroid-backend`, section 6. A validator that predates this
keeps working: results without `axes` are accepted.

Every posted result also carries the validator's full job log (stages, `brain-comm check`, brain and sandbox output).
Only platform admins can open it; tokens, signed links and host paths are stripped first.

Every posted result, whatever its outcome, also carries the plain files the evaluation sandbox left in its output
directory (`summary.txt`, `results.json` with the per-episode records, `config.yaml`, `sandbox_status.json`, ...),
signed into the result by a digest. **`summary.txt` is shown to everyone** on the platform, in both phases, and it
repeats the aggregate numbers the evaluator prints. The other files are for platform admins only, to debug a job.
The validator reads only plain UTF-8 files (never a link), strips tokens, signed links and host paths from them, and
sends at most 32 files (8 MB each, 16 MB together, `summary.txt` cut at 64 KB). If the platform refuses the files,
the result is posted again without them.

## Run a validator

Requires Linux, Docker (and the NVIDIA container toolkit for GPUs), and a registered validator hotkey.

**Recommended GPU:** 2x NVIDIA L40S (48 GB each). Isaac Lab needs RT cores, so A100 and H100 are not supported. Brains reserve up to `max_gpu_mem_gb` (e.g. 16 GiB for pi0.5); the simulator gets the rest. Use `UNIDROID_RUNTIME_GPUS` to choose which GPUs the validator uses (default `all`).

**GPU driver:** challenges whose sandbox runs Isaac Lab 3.1 (Newton physics, OVRTX rendering) need NVIDIA driver 580.95.05 or newer, but not 595.0 up to 595.58.02: OVRTX blocks those. Before each evaluation the sandbox checks the driver and renders a reference scene. If either check fails, the job is deferred, and the submission is not scored with wrong images.

```bash
cp .env.example .env                       # set work dir, API key, wallet, netuid
docker compose run --rm validator check
docker compose up -d validator
```

| Command | Description |
|---|---|
| `check` | Validate config, platform, Docker and git |
| `run` | Evaluate jobs and set weights |
| `weights` | Print the weight vector; `--apply` sets it |

Run as `unidroid-validator <command>` or `docker compose run --rm validator <command>`.

## Configuration

Set variables in `.env` as `UNIDROID_<SECTION>_<KEY>`. Defaults apply to anything unset.

| Variable | Default | Description |
|---|---|---|
| `UNIDROID_API_KEY` | none | Unidroid API key (`full` mode) |
| `UNIDROID_CHAIN_NETUID` | none | Subnet netuid (required) |
| `UNIDROID_WALLET_NAME`, `UNIDROID_WALLET_HOTKEY` | `default` | Wallet in `~/.bittensor/wallets` |
| `UNIDROID_WORK_DIR` | `/var/lib/unidroid-validator` | Jobs, cache, outbox |
| `UNIDROID_MODE` | `full` | `weights` sets weights only |
| `UNIDROID_CHAIN_NETWORK` | `finney` | Bittensor network |
| `UNIDROID_RUNTIME_GPUS` | `all` | e.g. `"device=0,1"` |
| `UNIDROID_REPOS_ALLOWED_ORGS` | any | Allowed GitHub orgs, comma-separated |
| `UNIDROID_SANDBOX_EGRESS_UPLINK` | `bridge` | Docker network the egress proxy reaches the internet through |

See `.env.example` for the full list. For disk sizing and moving Docker/containerd data off a small root disk, see [docs/disk-space.md](docs/disk-space.md).

## Sandbox egress

The sandbox has no network, but some benchmarks load assets by URL (e.g. Isaac Lab's ground plane from NVIDIA's asset
server). Platform admins keep a list of exact allowed hosts; validators read it from `GET /v1/validator/egress`
together with the digest-pinned `proxy_image`, so no egress setting is needed in `.env`.

For each evaluation the validator starts a proxy ([`egress-proxy`](https://github.com/Unidroid-AI/unidroid-sandbox/tree/main/egress-proxy), Squid)
and a private Docker network with no gateway, and runs the sandbox on that network with `HTTPS_PROXY` set. The proxy
allows HTTPS `CONNECT host:443` and plain-HTTP `GET`/`HEAD` on port 80 to listed hosts only, and refuses everything
else, including IPs and private ranges. It checks the host, not the TLS contents. Proxy and network are removed
afterwards, and at startup if a crash left them.

It fails closed:

- No proxy image, an empty list, or `UNIDROID_SANDBOX_NETWORK` set to your own network: the sandbox keeps
  `--network none` (or your network).
- List unreadable, digest mismatch, proxy not starting, or the sandbox ending without a result after the proxy
  refused a host: the job is deferred, never failed for the miner. The refused host is in the job log.
- Refused hosts are also reported to the platform (`POST /v1/validator/egress/refused`, best effort), where an admin
  allows or ignores them. An ignored host stays refused but never defers a job; these come in the `ignored` field.

The proxy image needs Docker access to the uplink network; nothing else on the validator changes.

## Related repositories

| Repository | Role |
|---|---|
| [brain-comm](https://github.com/Unidroid-AI/brain-comm) | Link between a submission and the simulator |
| [brain-images](https://github.com/Unidroid-AI/brain-images) | Brain images, one per model family |
| [unidroid-sandbox](https://github.com/Unidroid-AI/unidroid-sandbox) | Evaluation sandbox images |
| [isaac-eval](https://github.com/Unidroid-AI/isaac-eval) | Isaac Lab evaluation harness |
| [unidroid-cli](https://github.com/Unidroid-AI/unidroid-cli) | `udcli` for miners and validators |

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest
```

## License

[BSD-3-Clause](LICENSE)
