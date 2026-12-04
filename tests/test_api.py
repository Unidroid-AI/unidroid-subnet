# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import hashlib
import json
import time

import httpx
import pytest
from helpers import FakeSigner

from unidroid_subnet import protocol
from unidroid_subnet.clients.api import Api, ApiError, sign_result


def make_api(handler, api_key="the-key"):
    signer = FakeSigner()
    return Api("https://api.example/", signer, transport=httpx.MockTransport(handler), api_key=api_key), signer


def assert_unsigned(request):
    assert all(h not in request.headers for h in ("X-Hotkey", "X-Signature", "X-Nonce", "X-Timestamp"))


def recomputed_message(request: httpx.Request) -> bytes:
    """What the server does: rebuild the message from the request it received."""
    from urllib.parse import unquote

    target = request.url.raw_path.decode()
    path, _, query = target.partition("?")
    return protocol.request_message(request.method, unquote(path) + (f"?{query}" if query else ""),
                                    int(request.headers["X-Timestamp"]), request.headers["X-Nonce"], request.content)


def test_a_signed_request_carries_the_four_headers_and_a_verifiable_message():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"hf_token": "t"})

    api, signer = make_api(handler)
    assert api.fetch(7) == {"hf_token": "t"}
    request = seen[0]
    assert request.method == "POST" and request.url.raw_path == b"/v1/validator/submissions/7/fetch"
    assert json.loads(request.content) == {"bundle": True, "token": True}
    assert "Authorization" not in request.headers
    assert request.headers["X-Hotkey"] == signer.ss58
    assert abs(int(request.headers["X-Timestamp"]) - time.time()) < 5
    assert len(request.headers["X-Nonce"]) >= 16
    assert request.headers["X-Signature"] == hashlib.sha512(recomputed_message(request)).hexdigest()


def test_each_request_has_a_fresh_nonce():
    nonces = []

    def handler(request):
        nonces.append(request.headers["X-Nonce"])
        return httpx.Response(200, json={})

    api, _ = make_api(handler)
    api.benchmark_download("b")
    api.benchmark_download("b")
    assert nonces[0] != nonces[1]


def test_the_queue_uses_the_api_key_and_the_hotkey_address_but_no_signature():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"queue": [{"job_id": "1:public"}]})

    api, signer = make_api(handler)
    assert api.queue(5) == [{"job_id": "1:public"}]
    request = seen[0]
    assert request.url.path == "/v1/validator/queue"
    assert dict(request.url.params) == {"hotkey": signer.ss58, "limit": "5"}
    assert request.headers["Authorization"] == "Bearer the-key"
    assert_unsigned(request)
    assert not signer.signed


def test_the_queue_needs_an_api_key():
    api, _ = make_api(lambda r: httpx.Response(200, json={"queue": []}), api_key=None)
    with pytest.raises(ApiError, match="api.key"):
        api.queue(1)


def test_the_api_key_is_sent_nowhere_else():
    seen = []
    api, _ = make_api(lambda r: seen.append(r) or httpx.Response(200, json={}))
    api.platform()
    api.weight_targets()
    api.fetch(1)
    api.benchmark_download("b")
    api.post_result({"a": 1}, "sig", None, None)
    assert seen and all("Authorization" not in r.headers for r in seen)


def test_a_result_is_posted_as_canonical_bytes_and_the_request_is_not_signed():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"evaluation_id": 1})

    api, signer = make_api(handler)
    api.post_result({"b": 2, "a": "é"}, "sig", {"score": 0.5}, "why")
    request = seen[0]
    assert request.content == protocol.canonical_json(json.loads(request.content))
    assert json.loads(request.content) == {"payload": {"a": "é", "b": 2}, "signature": "sig",
                                           "results": {"score": 0.5}, "error": "why"}
    assert_unsigned(request)
    assert not signer.signed, "the payload carries the signature, not the request"


def test_results_and_error_are_omitted_when_absent():
    seen = []
    api, _ = make_api(lambda r: seen.append(r) or httpx.Response(200, json={}))
    api.post_result({"a": 1}, "sig", None, None)
    assert set(json.loads(seen[0].content)) == {"payload", "signature"}


def test_a_path_with_special_characters_is_signed_decoded_and_sent_encoded():
    seen = []
    api, signer = make_api(lambda r: seen.append(r) or httpx.Response(200, json={}))
    api.benchmark_download("franka v13/é")
    assert b"%20" in seen[0].url.raw_path and b"franka v13" not in seen[0].url.raw_path
    assert b"GET\n/v1/benchmarks/franka v13/\xc3\xa9/download\n" in signer.signed[0]
    assert seen[0].headers["X-Signature"] == hashlib.sha512(recomputed_message(seen[0])).hexdigest()


def test_public_endpoints_are_not_signed():
    seen = []
    api, signer = make_api(lambda r: seen.append(r) or httpx.Response(200, json={"netuid": 131}))
    assert api.platform() == {"netuid": 131}
    api.weight_targets()
    assert not signer.signed and all("X-Signature" not in r.headers for r in seen)


@pytest.mark.parametrize(
    "response, expected",
    [
        (httpx.Response(409, json={"detail": "already evaluated"}), "409: already evaluated"),
        (httpx.Response(422, json={"detail": [{"loc": ["body", "results", "score"], "msg": "must equal"}]}),
         "422: body.results.score: must equal"),
        (httpx.Response(500, text="gateway exploded"), "500: gateway exploded"),
    ],
)
def test_error_responses_become_api_errors_with_the_detail(response, expected):
    api, _ = make_api(lambda r: response)
    with pytest.raises(ApiError) as exc:
        api.request("GET", "/x")
    assert str(exc.value) == expected


def test_a_network_error_is_an_api_error_with_status_zero():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    api, _ = make_api(handler)
    with pytest.raises(ApiError) as exc:
        api.queue(1)
    assert exc.value.status == 0 and "ConnectError" in exc.value.detail


def test_a_queue_response_without_a_list_is_an_error():
    api, _ = make_api(lambda r: httpx.Response(200, json={"queue": "nope"}))
    with pytest.raises(ApiError, match="no 'queue' list"):
        api.queue(1)


def test_downloads_send_none_of_the_validators_headers_and_hash_the_bytes(tmp_path):
    seen = []
    payload = b"x" * 3_000_000

    def handler(request):
        seen.append(request)
        return httpx.Response(200, content=payload)

    api, signer = make_api(handler)
    digest, size = api.download_to("https://files.example/b.zip?X-Sig=SECRET", tmp_path / "b.zip", max_bytes=10**8)
    assert (digest, size) == (hashlib.sha256(payload).hexdigest(), len(payload))
    assert (tmp_path / "b.zip").read_bytes() == payload
    assert not signer.signed
    assert all(h not in seen[0].headers for h in ("X-Hotkey", "X-Signature", "X-Nonce", "Authorization"))


def test_downloads_stop_at_the_size_cap(tmp_path):
    api, _ = make_api(lambda r: httpx.Response(200, content=b"x" * 5000))
    with pytest.raises(ApiError, match="larger than"):
        api.download_to("https://files.example/b", tmp_path / "b", max_bytes=1000)


def test_a_refused_download_does_not_echo_the_link(tmp_path):
    api, _ = make_api(lambda r: httpx.Response(403))
    with pytest.raises(ApiError) as exc:
        api.download_to("https://files.example/b?X-Sig=SECRET", tmp_path / "b", max_bytes=1000)
    assert exc.value.status == 403 and "SECRET" not in str(exc.value)


def test_a_download_network_error_does_not_echo_the_link(tmp_path):
    def handler(request):
        raise httpx.ReadTimeout("slow SECRET", request=request)

    api, _ = make_api(handler)
    with pytest.raises(ApiError) as exc:
        api.download_to("https://files.example/b?X-Sig=SECRET", tmp_path / "b", max_bytes=1000)
    assert "SECRET" not in str(exc.value) and "ReadTimeout" in str(exc.value)


def test_sign_result_signs_the_canonical_payload():
    signer = FakeSigner()
    assert sign_result(signer, {"b": 1, "a": 2}) == hashlib.sha512(b'{"a":2,"b":1}').hexdigest()


def test_parallel_range_download_and_presigned_url_refresh(tmp_path, monkeypatch):
    from unidroid_subnet.clients import api as api_mod

    monkeypatch.setattr(api_mod, "RANGE_MIN_BYTES", 1024)
    monkeypatch.setattr(api_mod, "RANGE_CHUNK_BYTES", 1000)
    payload = bytes((i * 31) % 251 for i in range(3456))
    expired_once = {"hit": False}
    refreshed_urls = []

    def handler(request: httpx.Request):
        rng = request.headers.get("Range", "")
        assert rng.startswith("bytes=")
        start_s, end_s = rng.removeprefix("bytes=").split("-")
        start, end = int(start_s), min(int(end_s), len(payload) - 1)
        if start > 0 and not expired_once["hit"] and "fresh=1" not in str(request.url):
            expired_once["hit"] = True
            return httpx.Response(403, text="expired")
        chunk = payload[start : end + 1]
        return httpx.Response(
            206,
            content=chunk,
            headers={"Content-Range": f"bytes {start}-{end}/{len(payload)}"},
        )

    def refresh():
        new_url = "https://files.example/bench.zip?fresh=1"
        refreshed_urls.append(new_url)
        return new_url

    api, _ = make_api(handler)
    target = tmp_path / "bench.zip"
    digest, size = api.download_to(
        "https://files.example/bench.zip?X-Sig=OLD",
        target,
        max_bytes=10_000,
        expected_bytes=len(payload),
        refresh=refresh,
    )
    assert (digest, size) == (hashlib.sha256(payload).hexdigest(), len(payload))
    assert target.read_bytes() == payload
    assert refreshed_urls == ["https://files.example/bench.zip?fresh=1"]


def test_post_result_sends_top_level_attestation_on_failure():
    seen = []
    api, _ = make_api(lambda r: seen.append(r) or httpx.Response(200, json={}))
    api.post_result({"a": 1}, "sig", None, "bad brain", attestation={"config_sha256": "f" * 64})
    assert json.loads(seen[0].content)["attestation"] == {"config_sha256": "f" * 64}
