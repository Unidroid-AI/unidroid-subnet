# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The bittensor adapters, against a fake of the SDK calls they make (v11: ``bt.Subtensor``, ``bt.set_weights``,
``bt.Wallet``). Real chain access cannot be tested without a node, so these pin what is asked of the SDK."""

import sys
import types
from typing import ClassVar

import pytest

from unidroid_subnet.clients.chain import (
    BittensorChain,
    ChainError,
    HotkeySigner,
    RateLimited,
    WalletError,
    rate_limit_from,
)


class FakeKeypair:
    ss58_address = "5FakeHotkey"

    def sign(self, message):
        return b"\x01\x02" + message[:2]


class FakeHotkeyFile:
    def __init__(self, exists):
        self.exists = exists

    def exists_on_device(self):
        return self.exists


class FakeWallet:
    exists = True
    broken = False
    created: ClassVar[list] = []

    def __init__(self, name, hotkey, path=None):
        self.args = (name, hotkey, path)
        self.hotkey_file = FakeHotkeyFile(FakeWallet.exists)
        FakeWallet.created.append(self.args)

    @property
    def hotkey(self):
        if FakeWallet.broken:
            raise RuntimeError("key file is locked")
        return FakeKeypair()


class FakeNeuron:
    def __init__(self, hotkey, uid):
        self.hotkey, self.uid = hotkey, uid


class FakeSubnets:
    def __init__(self, owner):
        self.owner = owner

    def metagraph(self, netuid, commitments=True):
        self.owner.metagraph_calls.append((netuid, commitments))
        if self.owner.metagraph_error:
            raise self.owner.metagraph_error
        return self.owner.metagraph_result


class FakeBittensor(types.ModuleType):
    def __init__(self):
        super().__init__("bittensor")
        self.metagraph_calls = []
        self.metagraph_error = None
        self.metagraph_result = types.SimpleNamespace(neurons=[FakeNeuron("5A", 3), FakeNeuron("5B", 9)])
        self.set_calls = []
        self.set_error = None
        self.set_return = None
        self.Wallet = FakeWallet
        outer = self

        class Subtensor:
            def __init__(self, network):
                self.network = network
                self.subnets = FakeSubnets(outer)

        self.Subtensor = Subtensor

    def set_weights(self, netuid, weights, *, wallet, network):
        if self.set_error:
            raise self.set_error
        self.set_calls.append((netuid, weights, wallet, network))
        return self.set_return


@pytest.fixture
def bt(monkeypatch):
    fake = FakeBittensor()
    monkeypatch.setitem(sys.modules, "bittensor", fake)
    FakeWallet.exists, FakeWallet.broken, FakeWallet.created = True, False, []
    return fake


@pytest.fixture
def no_bt(monkeypatch):
    monkeypatch.setitem(sys.modules, "bittensor", None)  # makes `import bittensor` raise ImportError


# ------------------------------------------------------------------ chain


def test_hotkeys_map_to_uids_from_the_subnets_metagraph(bt):
    chain = BittensorChain("finney", 131, wallet=object())
    assert chain.hotkey_uids() == {"5A": 3, "5B": 9}
    assert bt.metagraph_calls == [(131, False)]


def test_weights_are_sent_for_the_right_subnet_wallet_and_network(bt):
    wallet = object()
    BittensorChain("test", 7, wallet).set_weights({0: 0.25, 3: 0.75})
    assert bt.set_calls == [(7, {0: 0.25, 3: 0.75}, wallet, "test")]


def test_weights_keys_and_values_are_plain_numbers(bt):
    class Uid(int):  # numpy-like scalar types must not reach the SDK
        pass

    class Weight(float):
        pass

    BittensorChain("finney", 1, object()).set_weights({Uid(2): Weight(1.0)})
    (_, sent, _, _), = bt.set_calls
    assert all(type(k) is int and type(v) is float for k, v in sent.items())


def test_empty_weights_are_refused_before_calling_the_sdk(bt):
    with pytest.raises(ChainError, match="no weights"):
        BittensorChain("finney", 1, object()).set_weights({})
    assert bt.set_calls == []


def test_a_chain_refusal_surfaces_as_a_chain_error(bt):
    bt.set_error = RuntimeError("SettingWeightsTooFast")
    with pytest.raises(ChainError, match="set_weights failed: RuntimeError: SettingWeightsTooFast"):
        BittensorChain("finney", 1, object()).set_weights({0: 1.0})


def test_the_weights_rate_limit_is_recognised_with_the_wait_the_chain_states(bt):
    bt.set_error = RuntimeError(
        "ChainError: Weights on netuid 131 were last set 39 blocks ago; the rate limit is 100 blocks. "
        "Retry in ~61 blocks (~732s).")
    with pytest.raises(RateLimited) as caught:
        BittensorChain("finney", 131, object()).set_weights({0: 1.0})
    assert caught.value.retry_after_s == 732.0
    assert isinstance(caught.value, ChainError)


def test_a_rate_limit_stating_only_blocks_is_converted_at_twelve_seconds_a_block():
    assert rate_limit_from("rate limit is 100 blocks. Retry in ~5 blocks").retry_after_s == 60.0


def test_a_named_rate_limit_error_has_no_figure():
    limited = rate_limit_from("SettingWeightsTooFast")
    assert limited is not None and limited.retry_after_s is None


def test_other_errors_are_not_mistaken_for_a_rate_limit(bt):
    assert rate_limit_from("rpc down; retry in ~5 blocks") is None
    bt.set_error = RuntimeError("rpc down")
    with pytest.raises(ChainError) as caught:
        BittensorChain("finney", 1, object()).set_weights({0: 1.0})
    assert not isinstance(caught.value, RateLimited)


def test_a_rate_limit_reported_through_the_return_value_is_recognised(bt):
    bt.set_return = (False, "the rate limit is 100 blocks. Retry in ~2 blocks (~24s)")
    with pytest.raises(RateLimited) as caught:
        BittensorChain("finney", 1, object()).set_weights({0: 1.0})
    assert caught.value.retry_after_s == 24.0


def test_a_metagraph_error_surfaces_as_a_chain_error(bt):
    bt.metagraph_error = ConnectionError("rpc down")
    with pytest.raises(ChainError, match="cannot read the metagraph of subnet 131"):
        BittensorChain("finney", 131, object()).hotkey_uids()


def test_a_missing_subnet_is_a_chain_error(bt):
    bt.metagraph_result = None
    with pytest.raises(ChainError, match="does not exist"):
        BittensorChain("finney", 131, object()).hotkey_uids()


def test_without_bittensor_the_chain_says_how_to_install_it(no_bt):
    with pytest.raises(ChainError, match="pip install"):
        BittensorChain("finney", 1, object())


# ------------------------------------------------------------------ wallet


def test_the_hotkey_signs_and_reports_its_address_in_hex(bt):
    signer = HotkeySigner("validator", "hot")
    assert signer.ss58 == "5FakeHotkey"
    assert signer.sign(b"abcdef") == "01026162"


def test_a_wallet_path_is_passed_only_when_given(bt):
    HotkeySigner("w", "h")
    HotkeySigner("w", "h", "/custom/wallets")
    assert FakeWallet.created == [("w", "h", None), ("w", "h", "/custom/wallets")]


def test_a_missing_hotkey_file_is_a_clear_error(bt):
    FakeWallet.exists = False
    with pytest.raises(WalletError, match="btcli wallet list"):
        HotkeySigner("w", "h")


def test_a_locked_hotkey_is_a_clear_error_without_the_underlying_message(bt):
    FakeWallet.broken = True
    with pytest.raises(WalletError) as exc:
        HotkeySigner("w", "h")
    assert "RuntimeError" in str(exc.value) and "locked" not in str(exc.value)


def test_without_bittensor_the_wallet_says_how_to_install_it(no_bt):
    with pytest.raises(WalletError, match="pip install"):
        HotkeySigner("w", "h")


def test_only_the_hotkey_is_ever_loaded(bt):
    signer = HotkeySigner("w", "h")
    assert not hasattr(signer, "coldkey") and not hasattr(signer._keypair, "coldkey")
