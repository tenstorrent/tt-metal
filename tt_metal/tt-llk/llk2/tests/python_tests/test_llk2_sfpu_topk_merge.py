# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-TOPK-MERGE (CONTRACT.md §OP-SFPU-TOPK-MERGE): llk::vec_topk_merge<{.topk_order = Descending,
.topk_stable}>(values, indices, m_iter, k) on a [values 0, values 1, indices 0, indices 1] Dest group.

LLK 1.0 usage reproduced (Qwen sampling.cpp top_k, merge loop): copy_tile (no transpose) of the two locally sorted
value tiles (L1 round trip of the local sort output) into Dest 0, 1 and the index tiles into Dest 2, 3,
topk_tile_init(), topk_merge<idir = false, stable_sort = true, DST_ACCUM_MODE, fused = false, rank_stamped = false,
TopkTieOrder::Descending>(0, m_iter, K = 32).

Input: the local-sort golden of a random [32, 64] (run A = tile 0 best first, run B = tile 1 worst first, per Dest
column). Golden: the bitonic half-cleaner, per position r the better-ranked of (A[r], B[r]) in tile 0 and the
other in tile 1, indices following (exact). Checked for m_iter 0 (Qwen's first merge level) and 1.
"""

from __future__ import annotations

import pytest
import torch
from helpers.format_config import DataFormat
from llk2_common import (
    assert_matches,
    assert_negative_control,
    equivalence,
    impl_params,
)
from llk2_topk_common import (
    HEADERS,
    Stage,
    dest_to_seq,
    golden_local_sort,
    golden_merge,
    run_topk_kernel,
    seq_index,
    seq_to_dest,
    topk_values,
    value_codes,
)

OP = "OP-SFPU-TOPK-MERGE"
IMPLS = impl_params("vec", *HEADERS)
U16 = DataFormat.UInt16


def run_merge(impl, stable, m_iter, seed=0, ties=True):
    sv, si = golden_local_sort(topk_values(seed, ties=ties), seq_index(), 32)
    r0, r1, x0, x1 = run_topk_kernel(
        impl,
        Stage.Merge,
        seq_to_dest(sv),
        seq_to_dest(si),
        {
            "TRANSPOSE": False,
            "STABLE": stable,
            "LOGK": 5,
            "M_ITER": m_iter,
            "SKIP_SECOND": 0,
        },
    )
    return sv, si, dest_to_seq(r0, r1), dest_to_seq(x0, x1)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("stable", [True, False], ids=["stable", "unstable"])
@pytest.mark.parametrize("m_iter", [0, 1], ids=["m_iter0", "m_iter1"])
@pytest.mark.parametrize("seed", [0, 1])
def test_llk2_sfpu_topk_merge(impl, stable, m_iter, seed):
    sv, si, rv, ri = run_merge(impl, stable, m_iter, seed)
    gv, gi = golden_merge(sv, si)
    assert_matches(
        value_codes(gv).flatten(), value_codes(rv).flatten(), U16, exact=True
    )
    if stable:
        assert_matches(gi.double().flatten(), ri.double().flatten(), U16, exact=True)
    else:  # equal values may swap their indices: the multiset of (value, index) pairs per column must hold
        for c in range(32):
            got = sorted(zip(value_codes(rv[c]).tolist(), ri[c].tolist()))
            assert got == sorted(
                zip(value_codes(sv[c]).tolist(), si[c].tolist())
            ), f"column {c}: pairs changed"
    key = f"{OP}-{'stable' if stable else 'unstable'}-m{m_iter}-s{seed}"
    equivalence(
        key,
        impl,
        torch.cat([value_codes(rv).flatten(), ri.double().flatten()]),
        U16,
        bitwise_expected=True,
    )


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_merge_negctl_not_merged(impl):
    """The input itself (merge not applied) as the golden must fail."""
    sv, si, rv, ri = run_merge(impl, True, 0)
    assert_negative_control(
        value_codes(sv).flatten(), value_codes(rv).flatten(), U16, exact=True
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_merge_negctl_swapped_halves(impl):
    """The smaller half in tile 0 (the other merge direction) must fail."""
    sv, si, rv, ri = run_merge(impl, True, 0)
    gv, _ = golden_merge(sv, si)
    wrong = torch.cat([gv[:, 32:], gv[:, :32]], dim=1)
    assert_negative_control(
        value_codes(wrong).flatten(), value_codes(rv).flatten(), U16, exact=True
    )
