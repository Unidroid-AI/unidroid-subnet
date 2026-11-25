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
