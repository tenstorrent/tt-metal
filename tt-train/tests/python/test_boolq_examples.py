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


@pytest.fixture
def load_boolq(monkeypatch):
    monkeypatch.syspath_prepend(str(BOOLQ))
    return import_module


@pytest.mark.parametrize("completion, answer, correct", CASES)
def test_accuracy_example(load_boolq, completion, answer, correct):
    example = load_boolq("boolq_accuracy_example")
    assert example.compare_boolq_answers(completion, answer)[0] == correct


@pytest.mark.parametrize("completion, answer, correct", CASES)
def test_training_reward(load_boolq, completion, answer, correct):
    reward = load_boolq("boolq_training_example").accuracy_reward
    assert reward([completion], [answer]) == [2.0 if correct else -1.0]
