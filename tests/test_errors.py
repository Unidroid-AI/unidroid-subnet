# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from unidroid_subnet.errors import (
    ERROR_LIMIT,
    REDACTED,
    Deferred,
    Failed,
    TransientFetch,
    Unavailable,
    sanitize,
)

TOKEN = "hf_" + "A1b2C3d4" * 4


def test_secrets_tokens_and_bearers_are_redacted():
    text = sanitize(f"auth failed with {TOKEN} and Bearer abc.def and secret-value", secrets=["secret-value"])
    assert TOKEN not in text and "abc.def" not in text and "secret-value" not in text
    assert text.count(REDACTED) == 3


def test_url_query_strings_are_dropped():
    text = sanitize("GET https://files.example/b.zip?X-Amz-Signature=deadbeef&X=1 failed")
    assert "deadbeef" not in text and "https://files.example/b.zip" in text


def test_envhub_tokens_are_redacted():
    text = sanitize("GET http://api/v1/_envhub/SECRET123/download returned 500")
    assert "SECRET123" not in text and "/v1/_envhub/" + REDACTED in text


def test_work_paths_are_replaced_on_both_slash_styles():
    text = sanitize(r"no such file C:\validator\work\job7\x and C:/validator/work/job7/y", paths=[r"C:\validator\work"])
    assert "validator" not in text and text.count("<work>") == 2


def test_the_text_is_one_line_and_capped():
    text = sanitize("a\n\n  b\t" + "x" * 5000)
    assert "\n" not in text and "  " not in text and len(text) == ERROR_LIMIT


def test_a_longer_secret_is_replaced_before_its_prefix():
    text = sanitize("value=abcdef", secrets=["abc", "abcdef"])
    assert text == f"value={REDACTED}"


def test_the_outcomes():
    assert Failed("x").status == "failed" and Unavailable("x").status == "unavailable"
    assert isinstance(TransientFetch("x"), Deferred)
    assert Deferred("later", retry_after_s=5).retry_after_s == 5
