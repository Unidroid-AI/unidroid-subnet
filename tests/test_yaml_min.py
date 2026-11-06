# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The validator reads agent.yaml with brain-comm's parser, so both must agree on every input."""

import importlib.util
import inspect
from pathlib import Path

import pytest

from unidroid_subnet import yaml_min

REFERENCE = Path(__file__).resolve().parents[2] / "brain-comm" / "brain_comm" / "yaml_min.py"

CORPUS = [
    "entry: a:B\nweights:\n  m.bin: " + "a" * 64 + "\n",
    "a: 1\nb: 2.5\nc: true\nd: null\ne: ~\nf: 'q'\ng: \"r\"\n",
    "list:\n  - 1\n  - two\n",
    "weights:\n  a/b.bin: abc  # trailing\n",
    "a: 1\na: 2\n",
    "key with spaces: v\n",
    "weights:\n  \"quoted:key\": abc\n",
    "  indented: 1\n",
    "a:\n\tb: 1\n",
    "a: [1, 2]\n",
    "a: {b: 1}\n",
    "a: |\n  block\n",
    "a: &x 1\nb: *x\n",
    "# only a comment\n",
    "",
    "a: 1\n\n\nb: 2\n",
    "a: -\n",
    "a: 'unterminated\n",
    "- top\n- list\n",
    "a:\n  b:\n    c: 1\n",
    "a: 0x10\nb: 1e3\nc: 010\n",
    "a: \u00e9\n",
]


def load_reference():
    spec = importlib.util.spec_from_file_location("brain_comm_yaml_min", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outcome(module, text):
    try:
        return ("ok", module.load_yaml(text))
    except Exception as exc:
        return ("error", type(exc).__name__)


def test_the_parser_reads_a_simple_agent_yaml():
    data = yaml_min.load_yaml("entry: policy:Brain\nhorizon: 15\nweights:\n  m.bin: " + "a" * 64 + "\n")
    assert data["entry"] == "policy:Brain" and data["horizon"] == 15
    assert data["weights"] == {"m.bin": "a" * 64}


@pytest.mark.skipif(not REFERENCE.is_file(), reason="brain-comm is not checked out next to this repo")
def test_the_parser_source_is_identical_to_brain_comm():
    assert inspect.getsource(yaml_min.load_yaml) == inspect.getsource(load_reference().load_yaml)


@pytest.mark.skipif(not REFERENCE.is_file(), reason="brain-comm is not checked out next to this repo")
@pytest.mark.parametrize("text", CORPUS)
def test_the_parser_agrees_with_brain_comm(text):
    assert outcome(yaml_min, text) == outcome(load_reference(), text)
