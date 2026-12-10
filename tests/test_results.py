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


# ---------------------------------------------------------------- axes


def _level(episodes, successes, **extra):
    return {"episodes": episodes, "successes": successes, "success_rate": successes / episodes,
            "ci_low": 0.0, "ci_high": 1.0, **extra}


def _axes_eval(by_axis=None, *, total=40, overall=None, **block):
    by_axis = by_axis if by_axis is not None else {
        "horizon": {"single": _level(25, 20, mean_score=0.8, progress=0.9), "multi": _level(15, 5)},
        "scene": {"home_office": _level(20, 12), "brown_photostudio": _level(20, 13)},
    }
    axes = {"version": 1, "min_episodes": 10, "overall": overall or _level(total, 25), "by_axis": by_axis, **block}
    return {"score": 0.6, "metadata": {"success_rate": 25 / total, "total_episodes": total, "axes": axes}}


def test_a_valid_axes_block_is_rebuilt_from_its_counts():
    out, _ = build(_axes_eval())
    axes = out["axes"]
    assert axes["version"] == 1 and axes["min_episodes"] == 10
    assert axes["overall"]["episodes"] == 40 and axes["overall"]["successes"] == 25
    single = axes["by_axis"]["horizon"]["single"]
    assert single["success_rate"] == 0.8 and single["mean_score"] == 0.8 and single["progress"] == 0.9
    assert 0.6 < single["ci_low"] < 0.8 < single["ci_high"] < 0.95, "the interval is recomputed, not trusted"
    assert list(axes["by_axis"]) == ["horizon", "scene"]


def test_the_success_rate_is_recomputed_from_the_counts():
    evaluation = _axes_eval()
    evaluation["metadata"]["axes"]["by_axis"]["horizon"]["single"]["success_rate"] = 0.99
    assert build(evaluation)[0]["axes"]["by_axis"]["horizon"]["single"]["success_rate"] == 0.8


def test_results_without_axes_are_unchanged():
    out, _ = build({"score": 0.5, "metadata": {"success_rate": 0.5, "total_episodes": 10}})
    assert "axes" not in out


def _drop(mutate):
    evaluation = _axes_eval()
    mutate(evaluation["metadata"]["axes"])
    out, score = build(evaluation)
    assert score == 0.6, "a bad axes block never costs the score"
    return out


@pytest.mark.parametrize("mutate", [
    lambda a: a.update(version=2),
    lambda a: a.pop("version"),
    lambda a: a.update(min_episodes=0),
    lambda a: a.update(min_episodes="10"),
    lambda a: a.update(by_axis={}),
    lambda a: a.update(by_axis="x"),
    lambda a: a["by_axis"].update(unknown_axis=a["by_axis"]["scene"]),
    lambda a: a["by_axis"].update(task=a["by_axis"]["scene"]),
    lambda a: a["by_axis"]["horizon"].pop("multi"),
    lambda a: a["by_axis"]["horizon"].update({"Bad Level": _level(5, 1)}),
    lambda a: a["by_axis"]["horizon"].update({"task_0": "x"}),
    lambda a: a["by_axis"]["horizon"]["single"].update(successes=99),
    lambda a: a["by_axis"]["horizon"]["single"].update(episodes=2.5),
    lambda a: a["by_axis"]["horizon"]["single"].update(episodes=True),
    lambda a: a["by_axis"]["horizon"]["single"].update(mean_score=1.5),
    lambda a: a["by_axis"]["horizon"]["single"].update(progress=float("nan")),
    lambda a: a["by_axis"]["horizon"]["multi"].update(episodes=4, successes=1),
    lambda a: a["by_axis"]["horizon"]["multi"].update(episodes=100, successes=50),
    lambda a: a.update(overall=_level(41, 25)),
    lambda a: a.update(overall="all"),
])
def test_an_unexpected_axes_block_is_dropped_whole(mutate):
    assert "axes" not in _drop(mutate)


def test_levels_below_the_hard_floor_drop_the_block_even_when_the_evaluator_allows_them():
    evaluation = _axes_eval({"horizon": {"single": _level(36, 30), "multi": _level(4, 1)}})
    evaluation["metadata"]["axes"]["min_episodes"] = 1
    assert "axes" not in build(evaluation)[0]


def test_an_oversized_axes_block_is_dropped(monkeypatch):
    from unidroid_subnet import models

    monkeypatch.setattr(models, "MAX_AXES_BYTES", 100)
    assert "axes" not in build(_axes_eval())[0]


def test_axes_never_carry_task_scene_or_seed_names():
    out, _ = build(_axes_eval())
    text = json.dumps(out["axes"])
    assert "seed" not in text and "task" not in text and "job" not in text


def test_axes_are_part_of_the_signed_digest():
    with_axes, _ = build(_axes_eval())
    without = {k: v for k, v in with_axes.items() if k != "axes"}
    assert results.results_digest(with_axes) != results.results_digest(without)
