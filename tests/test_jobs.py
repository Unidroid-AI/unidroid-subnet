# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
from helpers import IMAGE, make_job

from unidroid_subnet.clients.api import parse_job
from unidroid_subnet.errors import Deferred


def test_a_platform_job_parses():
    job = parse_job(make_job())
    assert job.submission_id == 7 and job.phase == "private" and job.brain.image == IMAGE
    assert job.brain.submission_mode == "bundle" and job.brain.max_gpu_mem_gb == 24
    assert job.benchmarks[0].benchmark_id == "franka-tabletop-v13"
    assert job.bundle is not None and job.bundle.size_bytes > 0


def test_secrets_never_appear_in_repr():
    job = parse_job(make_job())
    text = repr(job) + repr(job.bundle)
    assert job.hf_token not in text and "SECRET" not in text and "unidroid.submission" not in text


def test_hashes_are_lowercased():
    raw = make_job()
    raw["bundle"]["sha256"] = "AB" * 32
    raw["benchmarks"][0]["sha256"] = "CD" * 32
    job = parse_job(raw)
    assert job.bundle.sha256 == "ab" * 32 and job.benchmarks[0].sha256 == "cd" * 32


def test_a_job_without_a_bundle_or_token_still_parses():
    raw = make_job()
    raw.pop("bundle")
    raw["hf_token"] = None
    job = parse_job(raw)
    assert job.bundle is None and job.hf_token is None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda j: j.pop("job_id"),
        lambda j: j.__setitem__("submission_id", "7"),
        lambda j: j.__setitem__("submission_id", True),
        lambda j: j.__setitem__("phase", "final"),
        lambda j: j.pop("brain"),
        lambda j: j["brain"].pop("image"),
        lambda j: j.pop("challenge_id"),
        lambda j: j.pop("hotkey"),
        lambda j: j.pop("hf_repo"),
        lambda j: j.pop("commit_sha"),
        lambda j: j.pop("eval_config"),
        lambda j: j.__setitem__("benchmarks", ["x"]),
        lambda j: j.__setitem__("benchmarks", [{"sha256": "a"}]),
    ],
)
def test_a_malformed_job_is_deferred_not_blamed_on_the_miner(mutate):
    raw = make_job()
    mutate(raw)
    with pytest.raises(Deferred):
        parse_job(raw)


def test_a_job_that_is_not_an_object_is_deferred():
    with pytest.raises(Deferred):
        parse_job("nope")


def test_a_bad_gpu_memory_value_is_ignored():
    raw = make_job()
    raw["brain"]["max_gpu_mem_gb"] = True
    assert parse_job(raw).brain.max_gpu_mem_gb is None
