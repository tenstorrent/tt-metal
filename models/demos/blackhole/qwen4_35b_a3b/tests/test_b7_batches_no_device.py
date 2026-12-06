# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the B7 equal-length batch builder (C1b / C2), on synthetic lengths and on the real 1319 P1 prompts (the numbers the coordinator budgeted: 115 lengths, 381 / 226 batches)."""

import collections
import glob
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "perf" / "prefill"))
import b7_batches as bb  # noqa: E402


@pytest.mark.parametrize("B", [1, 2, 4, 8])
def test_every_question_once_equal_length_padding_from_own_group(B):
    lengths = [700, 701, 700, 702, 700, 701, 700, 700, 703, 700, 701]
    bs = bb.equal_length_batches(lengths, B)
    seen = [q for b in bs for q in b["q"][: b["real"]]]
    assert sorted(seen) == list(range(len(lengths)))  # each question exactly once as a live lane
    cnt = collections.Counter(lengths)
    assert len(bs) == sum(math.ceil(c / B) for c in cnt.values())
    for b in bs:
        assert len(b["q"]) == B and 1 <= b["real"] <= B
        assert {lengths[q] for q in b["q"]} == {
            b["plen"]
        }  # one length per batch, dead lanes repeat members of the same group
        assert set(b["q"][b["real"] :]) <= set(b["q"][: b["real"]])
    assert [b["plen"] for b in bs] == sorted(b["plen"] for b in bs)  # deterministic order
    assert bb.equal_length_batches(lengths, B) == bs


def test_real_p1_prompts_match_the_budgeted_counts():
    if not glob.glob(str(Path.home() / ".cache/huggingface/datasets/openai___gsm8k/main/0.0.0/*/gsm8k-test.arrow")):
        pytest.skip("GSM8K not cached")
    qs, refs, toks = bb.load_p1(5)
    lengths = [len(t) for t in toks]
    assert len(qs) == 1319 and min(lengths) == 699 and max(lengths) == 864 and len(set(lengths)) == 115
    n4, n8 = bb.equal_length_batches(lengths, 4), bb.equal_length_batches(lengths, 8)
    assert (len(n4), len(n8)) == (381, 226)
    assert bb.stats(n4, 4)["dead_lanes"] == 205 and bb.stats(n8, 8)["dead_lanes"] == 489
