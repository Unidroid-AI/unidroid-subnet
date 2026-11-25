# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import json

import pytest

from unidroid_subnet.engine import validator as results
from unidroid_subnet.errors import Failed

ATTEST = {"commit_sha": "a" * 40, "manifest_hash": "b" * 64}


def build(evaluation):
    return results.build_results(evaluation, ATTEST, evaluator_version="1.2.3")


def test_a_normal_evaluation_becomes_results():
    out, score = build({"score": 0.75, "metadata": {"success_rate": 0.75, "total_episodes": 40},
                        "scene": "private-scene", "seeds": [1, 2, 3], "tasks": [{"name": "secret"}]})
    assert score == 0.75
    assert out == {"schema_version": 1, "score": 0.75, "metrics": {"success_rate": 0.75, "episodes": 40},
                   "evaluator": {"name": "isaac-eval", "version": "1.2.3"}, "attestation": ATTEST}


def test_nothing_from_the_private_benchmark_is_posted():
    out, _ = build({"score": 1, "metadata": {"success_rate": 1, "total_episodes": 5, "scene_names": ["x"]},
                    "per_task": [1], "seeds": [9]})
    text = json.dumps(out)
    assert "scene" not in text and "seeds" not in text and "per_task" not in text


@pytest.mark.parametrize("score", [None, "0.5", True, float("nan"), float("inf"), -0.1, 1.1, [0.5]])
def test_a_bad_score_fails(score):
    with pytest.raises(Failed, match="evaluation_failed"):
        build({"score": score})


def test_a_missing_score_fails():
    with pytest.raises(Failed):
        build({})


@pytest.mark.parametrize("score, expected", [(-1e-12, 0.0), (1 + 1e-12, 1.0), (0, 0.0), (1, 1.0)])
def test_rounding_noise_is_clamped(score, expected):
    assert build({"score": score})[1] == expected


@pytest.mark.parametrize("metadata", [
    {"success_rate": 1.5, "total_episodes": -1},
    {"success_rate": "high", "total_episodes": 2.5},
    {"success_rate": True, "total_episodes": True},
    {"success_rate": float("nan")},
    "not a dict",
    None,
])
def test_unusable_metrics_are_omitted_not_guessed(metadata):
    out, _ = build({"score": 0.5, "metadata": metadata})
    assert out["metrics"] == {}


def test_a_whole_number_float_counts_as_episodes():
    assert build({"score": 0.5, "metadata": {"total_episodes": 12.0}})[0]["metrics"] == {"episodes": 12}


def test_results_carry_the_signed_score_and_a_stable_digest():
    out, score = build({"score": 0.3})
    assert out["score"] == score
    assert results.results_digest(out) == results.results_digest(json.loads(json.dumps(out)))


def test_the_attestation_is_copied_not_shared():
    attestation = dict(ATTEST)
    out, _ = results.build_results({"score": 0.5}, attestation, evaluator_version="1")
    attestation["commit_sha"] = "changed"
    assert out["attestation"]["commit_sha"] == "a" * 40


def test_load_evaluation(tmp_path):
    good = tmp_path / "r.json"
    good.write_text('{"score": 0.5}')
    assert results.load_evaluation(good) == {"score": 0.5}
    for name, body in (("bad.json", "{not json"), ("list.json", "[1]")):
        (tmp_path / name).write_text(body)
        with pytest.raises(Failed):
            results.load_evaluation(tmp_path / name)
    with pytest.raises(Failed, match="unreadable"):
        results.load_evaluation(tmp_path / "missing.json")


def test_an_oversized_result_file_is_refused(tmp_path, monkeypatch):
    big = tmp_path / "r.json"
    big.write_text('{"score": 0.5, "pad": "' + "x" * 100 + '"}')
    monkeypatch.setattr(results, "MAX_RESULT_BYTES", 50)
    with pytest.raises(Failed, match="too large"):
        results.load_evaluation(big)


def test_custom_engine_metrics_and_evaluator_slug():
    out, score = results.build_results(
        {
            "score": 0.85,
            "metrics": {"success_rate": 0.85, "episodes": 20, "mean_reward": 14.25, "seeds": [1, 2]},
        },
        ATTEST,
        eval_repo="https://github.com/Unidroid-AI/mujoco-eval",
        evaluator_version="abcdef012345",
    )
    assert score == 0.85
    assert out["evaluator"] == {"name": "mujoco-eval", "version": "abcdef012345"}
    assert out["metrics"] == {"success_rate": 0.85, "episodes": 20, "mean_reward": 14.25}
