# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests for the Yes/No matching in the BoolQ GRPO examples."""

from importlib import import_module
from pathlib import Path

import pytest

BOOLQ = Path(__file__).resolve().parents[2] / "sources" / "examples" / "grpo" / "boolq"

CASES = [
    ("Yes", "yes", True),
    ("No. The passage says so.", "no", True),
    ("No, it does.", "no", True),
    ("**Yes**", "yes", True),
    ("Yes<|eot_id|>", "yes", True),
    ("yes", "no", False),
    ("Not sure", "no", False),
    ("None of these", "no", False),
    ("Yesterday's news", "yes", False),
    ("Yes2", "yes", False),
    ("Yes_please", "yes", False),
    ("", "yes", False),
]


@pytest.mark.parametrize("completion, answer, correct", CASES)
def test_match_yes_no(monkeypatch, completion, answer, correct):
    monkeypatch.syspath_prepend(str(BOOLQ))
    match_yes_no = import_module("boolq_utils").match_yes_no
    assert (match_yes_no(completion) == answer) == correct
