# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The chain: the validator hotkey, the metagraph, and the weight vector (PROTOCOL.md section 9).

``HotkeySigner`` and ``BittensorChain`` import ``bittensor`` when they are built, not at import time. Written
against bittensor SDK v11: ``bt.set_weights`` conforms the vector, picks plaintext or commit-reveal itself, and
raises on failure.

``parse_targets`` and ``compute_weights`` are pure. The metagraph is passed in as a hotkey-to-UID map, so the
arithmetic needs no chain:

    0. Dataset lane (when one is pinned for the network): ``reserve`` R, the platform's ``dataset_reserve`` from the
       targets (default 0.60 when absent), goes to the pinned vault hotkey. The challenge lane is ``1 - R``. If the
       vault is not in the metagraph its share
       burns (step 4), so a deregistered vault can never misdirect weight. What the vault does with what it
       receives (payouts to dataset contributors) is not part of the weights. When the platform switches the lane
       off (``dataset_lane_enabled`` false) R is not paid to the vault: it burns (step 4), pinned vault or not, and
       the challenge lane stays ``1 - R``.
    1. ``+leader_share`` (an absolute share of miner emission) to each leader hotkey present in the metagraph.
       The leaders' total is part of the challenge lane and never exceeds it.
    2. ``remainder = (1 - R) - leader_share * (number of leaders counted)``, floored at 0.
    3. Podium entries with ``published == false`` get nothing (their share burns). A published entry whose
       hotkey is not in the metagraph loses its share, which goes proportionally to the published entries that
       are present: each gets ``remainder * share * scale``, with
       ``scale = (sum of published shares) / (sum of present published shares)``.
    4. Whatever is left goes to UID 0 (burn). Weights for the same UID are summed.

Without a dataset lane ``R`` is 0 and steps 1 to 4 are the rules of PROTOCOL.md section 9 as before.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

# ---------------------------------------------------------------- the hotkey

class WalletError(Exception):
    pass


class HotkeySigner:
    """Signs with the validator hotkey. Only the hotkey is loaded: the coldkey is never touched."""

    def __init__(self, name: str, hotkey: str, path: str | None = None):
        try:
            import bittensor as bt
        except ImportError as exc:
            raise WalletError("bittensor is not installed (pip install 'bittensor>=11')") from exc
        wallet = bt.Wallet(name, hotkey, path) if path else bt.Wallet(name, hotkey)
        if not wallet.hotkey_file.exists_on_device():
            raise WalletError(f"hotkey '{hotkey}' of wallet '{name}' not found; check `btcli wallet list`")
        try:
            keypair = wallet.hotkey
        except Exception as exc:
            raise WalletError(f"cannot load hotkey '{hotkey}' of wallet '{name}': {type(exc).__name__}") from exc
        self.wallet = wallet
        self._keypair = keypair
        self.ss58: str = keypair.ss58_address

    def sign(self, message: bytes) -> str:
        return bytes(self._keypair.sign(message)).hex()


# ---------------------------------------------------------------- the metagraph

class ChainError(Exception):
    pass


class RateLimited(ChainError):
    """The chain refused the weights only because they were set too recently (the subnet's weights rate limit).

    This is expected whenever the process restarts or another instance shares the hotkey; it is not a failure.
    ``retry_after_s`` is how long the chain says to wait, or ``None`` when the message gave no figure.
    """

    def __init__(self, message: str, retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


# The chain's refusal reads: "Weights on netuid 131 were last set 39 blocks ago; the rate limit is 100 blocks.
# Retry in ~61 blocks (~732s)." Older SDKs just name the error: "SettingWeightsTooFast".
_RETRY_IN = re.compile(r"retry in ~?\s*(\d+)\s*blocks?(?:\s*\(~?\s*(\d+(?:\.\d+)?)\s*s\))?", re.IGNORECASE)
_RATE_LIMIT_HINTS = ("rate limit", "settingweightstoofast", "setting weights too fast", "weights were last set")
SECONDS_PER_BLOCK = 12.0


def rate_limit_from(text: str) -> RateLimited | None:
    """A ``RateLimited`` when ``text`` is the chain's weights-rate-limit refusal, else ``None``."""
    lowered = text.lower()
    if not any(hint in lowered for hint in _RATE_LIMIT_HINTS):
        return None
    found = _RETRY_IN.search(text)
    retry_after = None
    if found:
        retry_after = float(found.group(2)) if found.group(2) else int(found.group(1)) * SECONDS_PER_BLOCK
    return RateLimited(text, retry_after)


class Chain(Protocol):
    def hotkey_uids(self) -> dict[str, int]:
        """Hotkey to UID for every neuron registered on the subnet now."""

    def set_weights(self, weights: Mapping[int, float]) -> None:
        """Set this validator's weights. Raises ``ChainError`` when the chain refuses them."""


class BittensorChain:
    def __init__(self, network: str, netuid: int, wallet):
        try:
            import bittensor as bt
        except ImportError as exc:
            raise ChainError("bittensor is not installed (pip install 'bittensor>=11')") from exc
        self._bt = bt
        self.network = network
        self.netuid = netuid
        self.wallet = wallet
        self.subtensor = bt.Subtensor(network=network)

    def hotkey_uids(self) -> dict[str, int]:
        try:
            metagraph = self.subtensor.subnets.metagraph(self.netuid, commitments=False)
        except Exception as exc:
            raise ChainError(f"cannot read the metagraph of subnet {self.netuid}: {type(exc).__name__}: {exc}") from exc
        if metagraph is None:
            raise ChainError(f"subnet {self.netuid} does not exist on {self.network}")
        return {neuron.hotkey: int(neuron.uid) for neuron in metagraph.neurons}

    def set_weights(self, weights: Mapping[int, float]) -> None:
        if not weights:
            raise ChainError("no weights to set")
        try:
            response = self._bt.set_weights(self.netuid, {int(uid): float(w) for uid, w in weights.items()},
                                            wallet=self.wallet, network=self.network)
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            limited = rate_limit_from(text)
            if limited is not None:
                raise RateLimited(f"set_weights failed: {text}", limited.retry_after_s) from exc
            raise ChainError(f"set_weights failed: {text}") from exc
        # Some SDK versions report a refusal through the return value instead of raising.
        success = getattr(response, "success", None)
        if success is None and isinstance(response, tuple) and response and isinstance(response[0], bool):
            success = response[0]
        if success is False:
            message = getattr(response, "message", None) or (response[1] if isinstance(response, tuple) and len(response) > 1 else response)
            limited = rate_limit_from(str(message))
            if limited is not None:
                raise RateLimited(f"set_weights was refused: {message}", limited.retry_after_s)
            raise ChainError(f"set_weights was refused: {message}")


# ---------------------------------------------------------------- the weight vector

BURN_UID = 0
_EPS = 1e-12


class TargetsError(ValueError):
    """The targets document is malformed. Weights are not set from it."""


@dataclass(frozen=True)
class Leader:
    challenge_id: str
    hotkey: str


@dataclass(frozen=True)
class Place:
    place: int
    hotkey: str
    share: float
    published: bool


@dataclass(frozen=True)
class Targets:
    leader_share: float
    leaders: tuple[Leader, ...]
    reward_challenge_id: str | None
    podium: tuple[Place, ...]
    # The dataset lane's share of miner emission, as the platform set it (admin page). None: the platform sent none
    # (an older platform), and the lane uses DATASET_RESERVE_DEFAULT. It is applied as sent.
    dataset_reserve: float | None = None
    # The lane's switch, as the platform set it. None: the platform sent none (an older platform): the lane is on.
    # False: the reserve burns instead of going to the vault.
    dataset_lane_enabled: bool | None = None


def _fraction(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TargetsError(f"{where} must be a number")
    if not 0.0 <= float(value) <= 1.0:
        raise TargetsError(f"{where} must be between 0 and 1")
    return float(value)


def _hotkey(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TargetsError(f"{where} must be an SS58 address")
    return value


def parse_targets(data: object) -> Targets:
    if not isinstance(data, dict):
        raise TargetsError("targets must be an object")
    leader_share = _fraction(data.get("leader_share", 0.0), "leader_share")
    leaders_raw = data.get("leaders") or []
    if not isinstance(leaders_raw, list):
        raise TargetsError("leaders must be a list")
    leaders = tuple(
        Leader(str(item.get("challenge_id", "")), _hotkey(item.get("hotkey"), "leaders[].hotkey"))
        for item in leaders_raw if isinstance(item, dict)
    )
    if len(leaders) != len(leaders_raw):
        raise TargetsError("leaders must be a list of objects")
    reward = data.get("reward")
    podium: tuple[Place, ...] = ()
    challenge_id = None
    if reward is not None:
        if not isinstance(reward, dict):
            raise TargetsError("reward must be an object or null")
        challenge_id = str(reward.get("challenge_id") or "") or None
        entries = reward.get("podium") or []
        if not isinstance(entries, list):
            raise TargetsError("reward.podium must be a list")
        places = []
        for item in entries:
            if not isinstance(item, dict):
                raise TargetsError("reward.podium must be a list of objects")
            number = item.get("place", 0)
            places.append(Place(
                place=number if isinstance(number, int) and not isinstance(number, bool) else 0,
                hotkey=_hotkey(item.get("hotkey"), "podium[].hotkey"),
                share=_fraction(item.get("share"), "podium[].share"),
                published=item.get("published") is True,
            ))
        podium = tuple(places)
    reserve = data.get("dataset_reserve")
    enabled = data.get("dataset_lane_enabled")
    if enabled is not None and not isinstance(enabled, bool):
        raise TargetsError("dataset_lane_enabled must be true or false")
    return Targets(leader_share, leaders, challenge_id, podium,
                   None if reserve is None else _fraction(reserve, "dataset_reserve"), enabled)


# The dataset lane. The reserve is a share of miner emission and is the platform's to set (``dataset_reserve`` of the
# targets); validators apply it as sent, with no band of their own. The vault hotkey is pinned per network: every
# validator must weight the same hotkey, and a hotkey (not a UID) is pinned because UIDs are recycled.
DATASET_RESERVE_DEFAULT = 0.60  # when the platform sends none (an older platform)

# Network name (``chain.network``) to the SS58 hotkey of the dataset vault: a plain miner hotkey whose coldkey is
# NOT the subnet owner's (the chain withholds incentive paid to an owner's hotkeys). A network with no entry has
# no dataset lane, so nothing is reserved or burned for it. Set the production entry before enabling the lane.
VAULT_HOTKEYS: dict[str, str] = {"Vault A": "5Egvzoz2rGwaYBrU6MrdMvPESZbAhfm5dVQUQLwbMJXoaDP1"}


@dataclass(frozen=True)
class DatasetLane:
    """The share of miner emission reserved for dataset generation and the hotkey that receives it."""

    vault_hotkey: str
    reserve: float = DATASET_RESERVE_DEFAULT
    enabled: bool = True  # False: the platform switched the lane off, so the reserve burns and the vault gets nothing

    def __post_init__(self) -> None:
        # Not a policy band: just a share. ``parse_targets`` already refuses anything else from the platform.
        if isinstance(self.reserve, bool) or not math.isfinite(self.reserve) or not 0.0 <= self.reserve <= 1.0:
            raise ValueError("the dataset reserve must be a share between 0 and 1")


def dataset_lane_for(network: str, reserve: float | None = None,
                     vaults: Mapping[str, str] | None = None, enabled: bool | None = None) -> DatasetLane | None:
    """The lane for ``network``, or ``None`` when no vault is pinned for it (and the platform did not switch it off).

    ``reserve`` is the platform's ``dataset_reserve`` from the targets, used as sent (None: the default).
    ``enabled`` is its ``dataset_lane_enabled`` (None: on). Switched off, the lane exists only to burn the reserve:
    it burns whether or not a vault is pinned, because the platform said so.
    """
    vault = (VAULT_HOTKEYS if vaults is None else vaults).get(network, "").strip()
    on = enabled is not False
    if not vault and on:
        return None
    return DatasetLane(vault, DATASET_RESERVE_DEFAULT if reserve is None else reserve, on)


def compute_weights(targets: Targets, uid_of: Mapping[str, int], burn_uid: int = BURN_UID, *,
                    lane: DatasetLane | None = None) -> dict[int, float]:
    """UID to weight, summing to 1. UID ``burn_uid`` takes everything not allocated."""
    weights: dict[int, float] = {}

    def add(uid: int, amount: float) -> None:
        if amount > 0:
            weights[uid] = weights.get(uid, 0.0) + amount

    reserve = 0.0
    if lane is not None:
        reserve = lane.reserve
        vault_uid = uid_of.get(lane.vault_hotkey) if lane.enabled else None
        # A lane that is switched off, or a vault that is not registered, gets nothing: the reserve burns below.
        if vault_uid is not None:
            add(vault_uid, reserve)
    challenge = 1.0 - reserve

    present_leaders = [uid for uid in (uid_of.get(leader.hotkey) for leader in targets.leaders) if uid is not None]
    wanted = targets.leader_share * len(present_leaders)
    # The leaders' bonus is part of the challenge lane: many leaders cannot take more than the lane holds.
    leader_each = targets.leader_share * min(1.0, challenge / wanted) if wanted > 0 else 0.0
    for uid in present_leaders:
        add(uid, leader_each)
    remainder = max(0.0, challenge - leader_each * len(present_leaders))

    published = [p for p in targets.podium if p.published]
    present = [p for p in published if p.hotkey in uid_of]
    present_total = sum(p.share for p in present)
    if present and present_total > 0:
        scale = sum(p.share for p in published) / present_total
        for place in present:
            add(uid_of[place.hotkey], remainder * place.share * scale)

    allocated = sum(weights.values())
    if allocated > 1.0 + _EPS:  # inconsistent shares: never hand out more than 1
        weights = {uid: weight / allocated for uid, weight in weights.items()}
        allocated = 1.0
    leftover = 1.0 - allocated
    if leftover > _EPS:
        weights[burn_uid] = weights.get(burn_uid, 0.0) + leftover
    return weights


def describe_lane(lane: DatasetLane | None, uid_of: Mapping[str, int], weights: Mapping[int, float]) -> str:
    """One line for the log and the dry run: where the dataset lane goes and how much is left for challenges."""
    if lane is None:
        return "dataset lane: off (no vault hotkey is pinned for this network)"
    reserve = lane.reserve
    if not lane.enabled:
        return (f"dataset lane: OFF (platform switch); reserve {reserve:.0%} burns to uid {BURN_UID}, "
                f"nothing goes to the vault; challenge lane {1 - reserve:.0%}")
    uid = uid_of.get(lane.vault_hotkey)
    if uid is None:
        return (f"dataset lane: reserve {reserve:.0%} -> vault {lane.vault_hotkey} is NOT in the metagraph "
                f"(share burns to uid {BURN_UID}); challenge lane {1 - reserve:.0%}")
    return (f"dataset lane: reserve {reserve:.0%} -> vault {lane.vault_hotkey} (uid {uid}) "
            f"weight {weights.get(uid, 0.0):.6f}; challenge lane {1 - reserve:.0%}")


def describe(weights: Mapping[int, float]) -> str:
    """A one-line summary for the log."""
    ordered = sorted(weights.items(), key=lambda item: -item[1])
    return ", ".join(f"uid {uid}: {weight:.6f}" for uid, weight in ordered[:12]) + (
        f" (+{len(ordered) - 12} more)" if len(ordered) > 12 else "")
