# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import pytest

from unidroid_subnet.clients import chain as weights
from unidroid_subnet.clients.chain import TargetsError, compute_weights, parse_targets

UIDS = {"L1": 1, "L2": 2, "P1": 3, "P2": 4, "P3": 5}


def targets(leader_share=0.0, leaders=(), podium=()):
    return parse_targets({
        "leader_share": leader_share,
        "leaders": [{"challenge_id": f"c{i}", "hotkey": h} for i, h in enumerate(leaders)],
        "reward": {"challenge_id": "r", "podium": [
            {"place": i + 1, "hotkey": h, "share": s, "published": p} for i, (h, s, p) in enumerate(podium)]},
    })


def close(actual, expected):
    assert set(actual) == set(expected), actual
    for uid, weight in expected.items():
        assert math.isclose(actual[uid], weight, abs_tol=1e-9), (uid, actual[uid], weight)
    assert math.isclose(sum(actual.values()), 1.0, abs_tol=1e-9)


def test_no_targets_burns_everything():
    close(compute_weights(parse_targets({}), UIDS), {0: 1.0})


def test_leaders_and_a_full_podium():
    t = targets(0.1, ["L1", "L2"], [("P1", 0.5, True), ("P2", 0.3, True), ("P3", 0.2, True)])
    close(compute_weights(t, UIDS), {1: 0.1, 2: 0.1, 3: 0.4, 4: 0.24, 5: 0.16})


def test_unpublished_places_burn_their_share():
    t = targets(0.0, [], [("P1", 0.5, True), ("P2", 0.3, False), ("P3", 0.2, True)])
    close(compute_weights(t, UIDS), {3: 0.5, 5: 0.2, 0: 0.3})


def test_a_published_hotkey_missing_from_the_metagraph_redistributes_proportionally():
    t = targets(0.0, [], [("P1", 0.6, True), ("gone", 0.4, True)])
    close(compute_weights(t, UIDS), {3: 1.0})


def test_redistribution_keeps_the_burn_share_of_unpublished_places():
    t = targets(0.0, [], [("P1", 0.5, True), ("gone", 0.3, True), ("P3", 0.2, False)])
    # present published share 0.5 of 0.8 published: scale 1.6, so P1 gets 0.8; the unpublished 0.2 burns
    close(compute_weights(t, UIDS), {3: 0.8, 0: 0.2})


def test_a_leader_missing_from_the_metagraph_is_not_counted():
    t = targets(0.2, ["L1", "gone"], [("P1", 1.0, True)])
    close(compute_weights(t, UIDS), {1: 0.2, 3: 0.8})


def test_the_same_hotkey_in_two_roles_is_summed():
    t = targets(0.1, ["P1"], [("P1", 1.0, True)])
    close(compute_weights(t, UIDS), {3: 1.0})


def test_the_same_leader_for_two_challenges_is_counted_twice():
    t = targets(0.1, ["L1", "L1"], [("P1", 1.0, True)])
    close(compute_weights(t, UIDS), {1: 0.2, 3: 0.8})


def test_nothing_present_burns_everything():
    t = targets(0.2, ["gone"], [("gone2", 1.0, True)])
    close(compute_weights(t, UIDS), {0: 1.0})


def test_a_custom_burn_uid():
    close(compute_weights(parse_targets({}), UIDS, burn_uid=7), {7: 1.0})


def test_inconsistent_shares_never_exceed_one():
    t = targets(0.9, ["L1", "L2"], [("P1", 1.0, True)])
    result = compute_weights(t, UIDS)
    assert math.isclose(sum(result.values()), 1.0, abs_tol=1e-9)
    assert all(w >= 0 for w in result.values())


def test_uid_zero_is_a_normal_miner_when_it_is_the_burn_uid_too():
    t = targets(0.0, [], [("P1", 0.5, True)])
    close(compute_weights(t, {"P1": 0}), {0: 1.0})


@pytest.mark.parametrize(
    "document",
    [
        [],
        {"leader_share": "0.1"},
        {"leader_share": True},
        {"leader_share": 1.5},
        {"leader_share": float("nan")},
        {"dataset_reserve": "0.6"},
        {"dataset_reserve": 1.5},
        {"dataset_reserve": True},
        {"dataset_lane_enabled": "false"},
        {"dataset_lane_enabled": 0},
        {"leaders": "x"},
        {"leaders": ["x"]},
        {"leaders": [{"hotkey": ""}]},
        {"reward": "x"},
        {"reward": {"podium": "x"}},
        {"reward": {"podium": ["x"]}},
        {"reward": {"podium": [{"hotkey": "a", "share": 2}]}},
        {"reward": {"podium": [{"hotkey": "a"}]}},
    ],
)
def test_malformed_targets_are_rejected(document):
    with pytest.raises(TargetsError):
        parse_targets(document)


def test_published_must_be_exactly_true():
    t = parse_targets({"reward": {"podium": [{"place": 1, "hotkey": "P1", "share": 1, "published": "yes"}]}})
    assert t.podium[0].published is False


def test_describe_lists_the_biggest_first_and_truncates():
    text = weights.describe({i: (20 - i) / 210 for i in range(20)})
    assert text.startswith("uid 0:") and text.endswith("(+8 more)")


# ---------------------------------------------------------------- the dataset lane

VAULT = "VAULT"
VUIDS = {**UIDS, VAULT: 9}


def lane(reserve=0.6, vault=VAULT):
    return weights.DatasetLane(vault, reserve)


def test_the_reserve_goes_to_the_vault_and_the_challenge_lane_gets_the_rest():
    t = targets(0.01, ["L1"], [("P1", 0.5, True), ("P2", 0.5, True)])
    # vault 0.6, leader 0.01, podium pool 0.4 - 0.01 = 0.39
    close(compute_weights(t, VUIDS, lane=lane()), {9: 0.6, 1: 0.01, 3: 0.195, 4: 0.195})


def test_the_leader_bonus_stays_an_absolute_share_and_comes_out_of_the_challenge_lane():
    t = targets(0.01, ["L1", "L2"], [("P1", 1.0, True)])
    result = compute_weights(t, VUIDS, lane=lane())
    assert math.isclose(result[1], 0.01, abs_tol=1e-12) and math.isclose(result[2], 0.01, abs_tol=1e-12)
    assert math.isclose(result[9], 0.6, abs_tol=1e-12)
    assert math.isclose(result[3], 0.4 - 0.02, abs_tol=1e-12)
    assert math.isclose(sum(result.values()), 1.0, abs_tol=1e-12)


def test_with_no_targets_the_vault_still_gets_its_reserve_and_the_rest_burns():
    close(compute_weights(parse_targets({}), VUIDS, lane=lane()), {9: 0.6, 0: 0.4})


def test_many_leaders_cannot_take_more_than_the_challenge_lane():
    t = targets(0.2, ["L1", "L2", "L1", "L2"], [("P1", 1.0, True)])
    result = compute_weights(t, VUIDS, lane=lane(0.7))
    # 4 x 0.2 = 0.8 wanted, 0.3 available: scaled to 0.075 each, podium pool 0
    close(result, {9: 0.7, 1: 0.15, 2: 0.15})


def test_a_vault_that_is_not_in_the_metagraph_burns_its_share():
    t = targets(0.0, [], [("P1", 1.0, True)])
    close(compute_weights(t, UIDS, lane=lane()), {3: 0.4, 0: 0.6})


def test_the_vault_in_two_roles_is_summed():
    t = targets(0.0, [], [(VAULT, 1.0, True)])
    close(compute_weights(t, VUIDS, lane=lane()), {9: 1.0})


@pytest.mark.parametrize("asked", [0.0, 0.3, 0.49, 0.5, 0.6, 0.7, 0.8, 1.0])
def test_the_reserve_is_applied_as_the_platform_sends_it(asked):
    # Validators keep no band of their own: the platform's value is the share the vault gets.
    expected = {uid: share for uid, share in {9: asked, 0: 1 - asked}.items() if share > 0}
    close(compute_weights(parse_targets({}), VUIDS, lane=lane(asked)), expected)
    assert weights.dataset_lane_for("finney", asked, vaults={"finney": VAULT}).reserve == asked


@pytest.mark.parametrize("asked", [-0.1, 1.5, float("nan"), float("inf")])
def test_a_reserve_that_is_not_a_share_is_refused(asked):
    with pytest.raises(ValueError):
        weights.DatasetLane(VAULT, asked)


def test_the_burn_uid_takes_the_unallocated_share_with_a_lane():
    close(compute_weights(parse_targets({}), VUIDS, burn_uid=7, lane=lane()), {9: 0.6, 7: 0.4})


def test_no_lane_is_the_old_rule():
    t = targets(0.1, ["L1"], [("P1", 1.0, True)])
    assert compute_weights(t, VUIDS) == compute_weights(t, VUIDS, lane=None)
    close(compute_weights(t, VUIDS), {1: 0.1, 3: 0.9})


def test_a_network_with_no_pinned_vault_has_no_lane():
    assert weights.dataset_lane_for("finney", 0.6, vaults={}) is None
    assert weights.dataset_lane_for("finney", 0.6, vaults={"finney": " "}) is None


def test_the_targets_carry_the_platforms_reserve_and_a_missing_one_is_the_default():
    assert parse_targets({"dataset_reserve": 0.55}).dataset_reserve == 0.55
    assert parse_targets({}).dataset_reserve is None
    assert weights.dataset_lane_for("finney", None, vaults={"finney": VAULT}).reserve == weights.DATASET_RESERVE_DEFAULT


def test_the_informational_reward_reserve_fields_are_ignored():
    # The platform serves the reward-period share as `dataset_reserve` itself; the extra keys change nothing here.
    t = parse_targets({"dataset_reserve": 0.5, "dataset_reserve_base": 0.7, "dataset_reserve_reward_active": True})
    assert t.dataset_reserve == 0.5
    close(compute_weights(t, VUIDS, lane=lane(t.dataset_reserve)), {9: 0.5, 0: 0.5})


def test_the_targets_carry_the_lane_switch_and_a_missing_one_is_on():
    assert parse_targets({"dataset_lane_enabled": False}).dataset_lane_enabled is False
    assert parse_targets({"dataset_lane_enabled": True}).dataset_lane_enabled is True
    assert parse_targets({}).dataset_lane_enabled is None
    on = weights.dataset_lane_for("finney", 0.6, vaults={"finney": VAULT}, enabled=None)
    assert on is not None and on.enabled is True


def test_a_lane_that_is_switched_off_burns_the_reserve_and_the_vault_gets_nothing():
    t = targets(0.01, ["L1"], [("P1", 0.5, True), ("P2", 0.5, True)])
    off = weights.DatasetLane(VAULT, 0.6, enabled=False)
    # reserve 0.6 burns; the challenge lane still holds 0.4: leader 0.01, podium pool 0.39
    close(compute_weights(t, VUIDS, lane=off), {0: 0.6, 1: 0.01, 3: 0.195, 4: 0.195})
    assert 9 not in compute_weights(t, VUIDS, lane=off)


def test_a_switched_off_lane_burns_even_with_no_pinned_vault():
    off = weights.dataset_lane_for("finney", 0.6, vaults={}, enabled=False)
    assert off is not None and off.enabled is False
    t = targets(0.0, [], [("P1", 1.0, True)])
    close(compute_weights(t, UIDS, lane=off), {0: 0.6, 3: 0.4})
    assert "OFF" in weights.describe_lane(off, UIDS, {}) and "burns" in weights.describe_lane(off, UIDS, {})
    # still no lane for a network with no vault when the platform leaves it on
    assert weights.dataset_lane_for("finney", 0.6, vaults={}, enabled=True) is None


def test_the_lane_exists_only_for_a_pinned_network():
    found = weights.dataset_lane_for("finney", 0.9, vaults={"finney": VAULT})
    assert found == weights.DatasetLane(VAULT, 0.9)
    assert weights.dataset_lane_for("test", 0.6, vaults={"finney": VAULT}) is None


def test_describe_lane_says_what_happens():
    assert "off" in weights.describe_lane(None, VUIDS, {})
    vector = compute_weights(parse_targets({}), VUIDS, lane=lane())
    assert "uid 9" in weights.describe_lane(lane(), VUIDS, vector) and "60%" in weights.describe_lane(lane(), VUIDS, vector)
    assert "NOT in the metagraph" in weights.describe_lane(lane(), UIDS, {0: 1.0})
