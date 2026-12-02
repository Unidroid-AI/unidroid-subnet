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

[**Website**](https://unidroid.ai) &nbsp;|&nbsp; [**Challenges**](https://unidroid.ai/challenges) &nbsp;|&nbsp; [**Docs**](https://unidroid.ai/docs) &nbsp;|&nbsp; [**Discord**](https://discord.gg/eVXezJKjzc) &nbsp;|&nbsp; [**X**](https://x.com/UnidroidAI)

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

Anything not allocated, including the dataset share when the vault is not in the metagraph, goes to UID 0 (burn). The
leader bonus stays an absolute 1% and comes out of the challenge lane. `R` is not a validator setting: admins set it
on the platform (Admin, Validator settings) and every validator reads the same value from `dataset_reserve` of
`GET /v1/weights/targets`, so none can drift. A validator applies `R` as the platform sends it (it only rejects a value
that is not a share between 0 and 1). The vault hotkey is a constant in `clients/chain.py`, so moving it needs a new
validator release.
Admins can also switch the lane off (Admin, Validator settings; `dataset_lane_enabled` of the same endpoint, on by
default and treated as on when absent). Off, `R` is not paid to the vault: it burns to UID 0 and the challenge lane
stays `1 - R`.
A network with no pinned vault has no dataset lane (unless the platform switches it off, which burns `R`). `unidroid-validator weights` prints the lane and the vector
without setting anything.

**What the vault does with the alpha.** The vault pays dataset contributors off-chain, weekly, by verified
points.

### Why a dataset lane

Unidroid pays for robot brains, and a brain is only as good as the data it learns from. Challenges rank models,
but they do not produce training data, and good robot data is the scarce input: it comes from teleoperation,
simulation work and real hardware, all of which cost people time and money. Paying part of the emission for it
is what keeps that input coming.

- **Data needs its own reward.** A challenge pays a few winners. Contributors who record and verify datasets are a
  different group with different costs, and a dataset sale pays one dataset after it exists. A standing share of
  emission is what makes people collect new data before there is a buyer.
- **It makes the challenges fairer and better.** Datasets are listed in the public catalog and open to every
  miner, so scores reflect model quality, not who holds private data. Better public data raises the level of every
  submission.
- **It lasts longer than a season.** A winning model is replaced by the next one. A verified dataset keeps being
  used by every later model and challenge.
- **The share is significant but bounded.** The dataset lane is large enough to matter, and the challenge lane
  keeps a meaningful share. The platform sets the split within fixed limits in the validator.

## Evaluation outcomes

| Outcome | Meaning | Posted |
|---|---|---|
| ✅ `scored` | Valid score in `[0, 1]` | Score and attestation |
| ❌ `failed` | Bad signature, hash or bundle, brain crash, timeout, invalid result | Reason and attestation |
| ⚠️ `unavailable` | Model can't be downloaded at the signed commit | Reason and attestation |
| ⏳ deferred | Validator or platform problem (pins, Docker, GPU, disk) | Nothing; retried with backoff |

Miners are blamed only for what their submission causes.

Every posted result, scored or not, also carries the validator's full log of the job (stages, the `brain-comm check`
output, the brain's and the sandbox's own output). Platform admins can open it from the evaluation views; miners and
the public cannot. Tokens, signed links and host paths are removed before it leaves the validator.

## Run a validator

Requires Linux, Docker (and the NVIDIA container toolkit for GPUs), and a registered validator hotkey.

**Recommended GPU:** NVIDIA RTX 4090 (24 GB) or better. The GPU runs the simulator and the brain together, and Isaac Lab needs RT cores, so use an RTX-class card (data-center cards without RT cores, such as A100 and H100, are not supported). Brains reserve up to `max_gpu_mem_gb` (e.g. 16 GiB for pi0.5) and the simulator uses the rest. With more GPUs, set `UNIDROID_RUNTIME_GPUS` to use them.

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

The sandbox has no network. Some benchmarks still load assets by URL (Isaac Lab's default ground plane is a file on
NVIDIA's asset server). Platform admins keep a list of exact hosts (admin page, Runtime, Sandbox egress); validators read
it from `GET /v1/validator/egress`, together with the digest-pinned proxy image to run (`proxy_image`), so validators
need no egress setting in `.env` and all stay on the same proxy; the platform changes it once. For each evaluation the
validator starts a proxy ([`egress-proxy`](https://github.com/Unidroid-AI/unidroid-sandbox/tree/main/egress-proxy), Squid) and a
private Docker network with no gateway, and runs the sandbox on that network alone, with `HTTPS_PROXY` pointing at the
proxy. The proxy tunnels HTTPS (`CONNECT host:443`) to listed hosts, forwards plain-HTTP `GET`/`HEAD` on port 80 to them,
and refuses everything else, including IP addresses and private ranges. The proxy and network are removed when the evaluation ends, and at startup if a crash left them.

It fails closed: no proxy image (the platform names none), an empty list, or `UNIDROID_SANDBOX_NETWORK` set to a network of your own means the
sandbox keeps `--network none` (or your network). If the list cannot be read, does not match its digest, or the proxy
does not start, the job is deferred, never failed for the miner. If the sandbox ends without a result and the proxy
refused a host, the job is deferred too; the refused host is in the job log. The validator also reports every refused
host to the platform (`POST /v1/validator/egress/refused`, best effort), where an admin allows it or ignores it (Admin,
Sandbox egress, Requested hosts). An ignored host stays refused but never defers a job, which suits optional telemetry;
the validator reads those from the `ignored` field of the list.

The proxy checks the host in `CONNECT`, not the TLS contents. The image needs Docker access to the uplink network;
nothing else on the validator changes.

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
