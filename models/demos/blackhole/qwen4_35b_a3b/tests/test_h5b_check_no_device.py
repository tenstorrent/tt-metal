# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the H5b chip-check verdict (pure host) and its prompt picker (real P1 prompts: an even and an odd FULL equal-length batch exist for B = 4 and 8)."""

import glob
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "perf" / "mtp"))
import run_h5b_check as h  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import V2Result  # noqa: E402


def res(tokens, accs, pos0=0):
    return V2Result(tokens, [dict(pos=[pos0 + 2 * i] * len(a), acc=a) for i, a in enumerate(accs)], 1.0, 1.0)


A = [[True, False], [True, True], [False, False]]


def runs(**over):
    c = {k: res([[1, 2], [3, 4]], A) for k in ("c1", "c2", "c3", "c4", "c5")}
    c.update(over)
    return c


def test_all_equal_is_ok_and_gap_zero():
    v = h.verdict(runs())
    assert v["ok"] and v["acceptance_gap_c1_minus_c2"] == 0 and v["acceptance"]["c1"] == pytest.approx(3 / 6)


def test_second_call_understated_acceptance_is_sized_not_gated():
    v = h.verdict(runs(c2=res([[1, 2], [3, 4]], [[True, False], [False, True], [False, False]])))
    assert v["ok"] and v["acceptance_gap_c1_minus_c2"] == pytest.approx(1 / 6, abs=1e-3) and not v["c1_c2"]["acc_equal"]


@pytest.mark.parametrize(
    "bad",
    [
        dict(c3=res([[1, 2], [3, 5]], A)),  # forced_traced tokens differ from the eager reference
        dict(c3=res([[1, 2], [3, 4]], [[True, False], [True, True], [True, False]])),  # accept flags differ
        dict(c5=res([[1, 2], [3, 4]], A[:2])),  # a different round count
        dict(c2=res([[1, 2], [3, 9]], A)),  # a second legacy call changed an emitted token (G1' broken)
    ],
)
def test_any_token_or_acceptance_difference_fails(bad):
    assert not h.verdict(runs(**bad))["ok"]


@pytest.mark.parametrize("B", [4, 8])
def test_real_prompts_even_and_odd_full_batches(B):
    if not glob.glob(str(Path.home() / ".cache/huggingface/datasets/openai___gsm8k/main/0.0.0/*/gsm8k-test.arrow")):
        pytest.skip("GSM8K not cached")
    p, plen = h.pick_prompts(B)
    assert plen["even"] % 2 == 0 and plen["odd"] % 2 == 1
    for k in ("even", "odd"):
        assert len(p[k]) == B and {len(x) for x in p[k]} == {plen[k]} and len({tuple(x) for x in p[k]}) == B
