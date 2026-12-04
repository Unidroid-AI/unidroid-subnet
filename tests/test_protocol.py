# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``protocol.py`` against ``protocol_vectors.json``, the reference shared with the backend and the CLI."""

import hashlib

import pytest
from helpers import VECTORS, zip_bytes

from unidroid_subnet import protocol


def test_canonical_json_matches_the_vectors():
    for key in ("submission", "bundle_submission"):
        assert protocol.canonical_json(VECTORS[key]["payload"]).decode("utf-8") == VECTORS[key]["canonical_utf8"]


def test_canonical_json_is_sorted_compact_and_not_ascii_escaped():
    assert protocol.canonical_json({"b": 1, "a": "é"}) == '{"a":"é","b":1}'.encode()


def test_manifest_hash_matches_the_vector():
    entries = [(path, digest) for path, digest in VECTORS["manifest"]["files"]]
    assert protocol.manifest_hash(entries) == VECTORS["manifest"]["manifest_hash"]
    assert protocol.manifest_hash(reversed(entries)) == VECTORS["manifest"]["manifest_hash"]  # order never matters


def test_weights_digest_matches_the_vector():
    data = VECTORS["weights_digest"]
    assert protocol.weights_digest(data["weights"]) == data["digest"]


def test_weights_digest_lowercases_digests():
    upper = {path: digest.upper() for path, digest in VECTORS["weights_digest"]["weights"].items()}
    assert protocol.weights_digest(upper) == VECTORS["weights_digest"]["digest"]


def test_request_message_matches_the_vector():
    req = VECTORS["request"]
    message = protocol.request_message(req["method"], req["path"], req["timestamp"], req["nonce"],
                                       req["body_utf8"].encode())
    assert message.decode() == req["message_utf8"]


def test_request_message_uppercases_the_method_and_hashes_an_empty_body():
    message = protocol.request_message("get", "/v1/validator/jobs?limit=5", 1, "n", b"").decode()
    assert message.split("\n") == ["GET", "/v1/validator/jobs?limit=5", "1", "n", hashlib.sha256(b"").hexdigest()]


def test_the_vector_signature_verifies_over_our_message():
    sr25519 = pytest.importorskip("sr25519")
    req = VECTORS["request"]
    message = protocol.request_message(req["method"], req["path"], req["timestamp"], req["nonce"],
                                       req["body_utf8"].encode())
    assert sr25519.verify(bytes.fromhex(req["signature_hex"]), message, bytes.fromhex(VECTORS["public_key_hex"]))


def test_a_signed_result_payload_verifies():
    sr25519 = pytest.importorskip("sr25519")
    public, private = sr25519.pair_from_seed(bytes.fromhex(VECTORS["seed_hex"]))
    payload = protocol.result_payload(submission_id=1, challenge_id="c", phase="private", validator_hotkey="5x",
                                      status="scored", score=0.5, results_sha256="ab", timestamp=1767225600)
    signature = sr25519.sign((public, private), protocol.canonical_json(payload))
    assert sr25519.verify(signature, protocol.canonical_json(payload), public)
    assert payload["type"] == "unidroid.result"


def test_result_payload_for_a_failure_has_null_score_and_digest():
    payload = protocol.result_payload(submission_id=1, challenge_id="c", phase="public", validator_hotkey="5x",
                                      status="failed", score=None, results_sha256=None, timestamp=1)
    assert payload["score"] is None and payload["results_sha256"] is None
    assert set(payload) == {"type", "submission_id", "challenge_id", "phase", "validator_hotkey", "status", "score",
                            "results_sha256", "timestamp"}


def test_the_artifacts_digest_is_in_the_payload_only_when_files_are_posted():
    base = dict(submission_id=1, challenge_id="c", phase="public", validator_hotkey="5x", status="scored", score=0.5,
                results_sha256="ab", timestamp=1)
    assert "artifacts_sha256" not in protocol.result_payload(**base)
    files = {"summary.txt": "é\n", "a.json": "{}"}
    digest = protocol.artifacts_sha256(files)
    assert digest == hashlib.sha256('{"a.json":"{}","summary.txt":"é\\n"}'.encode()).hexdigest()
    assert protocol.result_payload(**base, artifacts_sha256=digest)["artifacts_sha256"] == digest


def test_results_sha256_is_over_canonical_json():
    results = {"score": 0.5, "schema_version": 1}
    assert protocol.results_sha256(results) == hashlib.sha256(b'{"schema_version":1,"score":0.5}').hexdigest()


def test_the_test_helper_builds_the_platform_bundle_byte_for_byte():
    """If this fails, the helper is not producing what the platform stores, and the bundle tests prove nothing."""
    files = {name: text.encode("utf-8") for name, text in VECTORS["bundle"]["files_utf8"].items()}
    archive = zip_bytes(files)
    assert hashlib.sha256(archive).hexdigest() == VECTORS["bundle"]["zip_sha256"]
    assert len(archive) == VECTORS["bundle"]["zip_size"]
    assert protocol.bundle_zip(files) == archive


def test_ss58_git_blob_and_signature_vectors():
    pub = bytes.fromhex(VECTORS["public_key_hex"])
    assert protocol.ss58_encode(pub) == VECTORS["ss58"]
    assert protocol.ss58_decode(VECTORS["ss58"]) == pub
    assert protocol.is_ss58(VECTORS["ss58"]) and not protocol.is_ss58("not-an-ss58")
    blob = VECTORS["git_blob_id"]
    assert protocol.git_blob_id(blob["data_utf8"].encode("utf-8")) == blob["blob_id"]
    for key in ("submission", "bundle_submission", "result"):
        vec = VECTORS[key]
        assert protocol.canonical_json(vec["payload"]).decode("utf-8") == vec["canonical_utf8"]
        assert protocol.verify_signature(VECTORS["ss58"], vec["canonical_utf8"].encode("utf-8"), vec["signature_hex"])
        assert not protocol.verify_signature(VECTORS["ss58"], b"tampered", vec["signature_hex"])
    assert protocol.results_sha256(VECTORS["result"]["results"]) == VECTORS["result"]["results_sha256"]


def test_bundle_entry_and_eval_config_parity_vectors():
    from unidroid_subnet.errors import Deferred
    from unidroid_subnet.models import parse_eval_config
    from unidroid_subnet.storage.archive import entry_problem

    for valid_path in VECTORS["bundle_entry_cases"]["valid"]:
        assert entry_problem(valid_path) is None, valid_path
    for invalid_path in VECTORS["bundle_entry_cases"]["invalid"]:
        assert entry_problem(invalid_path) is not None, invalid_path

    ec = VECTORS["eval_config_cases"]
    view = parse_eval_config(ec["valid"]["yaml"])
    assert view.benchmark_env_id == ec["valid"]["benchmark_env_id"]
    assert view.socket_dir == ec["valid"]["socket_dir"]
    assert protocol.sha256_hex(ec["valid"]["yaml"].encode("utf-8")) == ec["valid"]["config_sha256"]
    for bad_yaml in ec["invalid"]:
        with pytest.raises(Deferred):
            parse_eval_config(bad_yaml)
