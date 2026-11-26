# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os

import pytest


@pytest.fixture(autouse=True)
def _no_settings_from_the_environment(monkeypatch):
    """A developer's UNIDROID_* variables must not change what the tests configure."""
    for name in [n for n in os.environ if n.startswith("UNIDROID_")]:
        monkeypatch.delenv(name)
