# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-TOPK-LOCAL-SORT (CONTRACT.md §OP-SFPU-TOPK-LOCAL-SORT): llk::vec_topk_local_sort<{.topk_order =
Descending, .topk_stable}>(values, indices, k) on a [values 0, values 1, indices 0, indices 1] Dest group.

LLK 1.0 usage reproduced (Qwen sampling.cpp top_k): transpose_tile of 2 Float16_b value tiles into Dest 0, 1 and 2
UInt16 index tiles into Dest 2, 3 (16-bit Dest), topk_tile_init(), topk_local_sort<stable_sort = true,
DST_ACCUM_MODE, fused = false, rank_stamped = false, TopkTieOrder::Descending>(0, idir = 0, logk - 1), logk = 5.

Golden (llk2_topk_common): per Dest column (= input row) the 64-long sequence in runs of k; even runs best first,
odd runs worst first (bitonic alternation); best = larger value in sign-magnitude order, then lower index (stable).
Exact rule on value codes and indices. Unstable (stable = false): values exact, indices checked by pairing
(value at a position == input value at its index).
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
    run_topk_kernel,
    seq_index,
    topk_values,
    value_codes,
)

OP = "OP-SFPU-TOPK-LOCAL-SORT"
IMPLS = impl_params("vec", *HEADERS)
U16 = DataFormat.UInt16


def run_sort(impl, logk, stable, seed=0, nan=False, ties=True, edges=True):
    v = topk_values(
        seed, ties=ties, edges=edges, nan=nan
    )  # row c = input row c (L1 [32, 64]); transposed into Dest column c
    i = seq_index()
    vl = (v[:, :32].contiguous(), v[:, 32:].contiguous())
    il = (i[:, :32].contiguous(), i[:, 32:].contiguous())
    r0, r1, x0, x1 = run_topk_kernel(
        impl,
        Stage.LocalSort,
        vl,
        il,
        {
            "TRANSPOSE": True,
            "STABLE": stable,
            "LOGK": logk,
            "M_ITER": 0,
            "SKIP_SECOND": 0,
        },
    )
    return v, i, dest_to_seq(r0, r1), dest_to_seq(x0, x1)


def check(impl, logk, stable, v, i, rv, ri, key):
    gv, gi = golden_local_sort(v, i, 1 << logk)
    assert_matches(
        value_codes(gv).flatten(), value_codes(rv).flatten(), U16, exact=True
    )
    if stable:
        assert_matches(gi.double().flatten(), ri.double().flatten(), U16, exact=True)
    else:  # ties may land in any order: each index must point at the value beside it
        paired = torch.gather(value_codes(v), 1, ri.clamp(0, 63))
        assert_matches(paired.flatten(), value_codes(rv).flatten(), U16, exact=True)
    equivalence(
        key,
        impl,
        torch.cat([value_codes(rv).flatten(), ri.double().flatten()]),
        U16,
        bitwise_expected=True,
    )
    return gv, gi


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("stable", [True, False], ids=["stable", "unstable"])
@pytest.mark.parametrize("logk", [5, 4], ids=["k32", "k16"])
@pytest.mark.parametrize("seed", [0, 1])
def test_llk2_sfpu_topk_local_sort(impl, stable, logk, seed):
    v, i, rv, ri = run_sort(impl, logk, stable, seed)
    check(
        impl,
        logk,
        stable,
        v,
        i,
        rv,
        ri,
        f"{OP}-k{1 << logk}-{'stable' if stable else 'unstable'}-s{seed}",
    )


@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_local_sort_distinct(impl):
    """No ties (wide random values): stable and unstable must agree exactly."""
    v, i, rv, ri = run_sort(impl, 5, False, seed=3, ties=False, edges=False)
    check(impl, 5, True, v, i, rv, ri, f"{OP}-distinct")


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.xfail(
    strict=True,
    reason="LLK1 finding (G-13): a Float16_b NaN reaches the 16-bit Dest as -inf through the copy and sorts last, "
    "not first (torch.topk ranks NaN above +inf)",
)
def test_llk2_sfpu_topk_local_sort_nan(impl):
    """NaN in the values: the golden ranks NaN above +inf (sign-magnitude order of its bits, as torch)."""
    v, i, rv, ri = run_sort(impl, 5, True, seed=4, nan=True)
    check(impl, 5, True, v, i, rv, ri, f"{OP}-nan")


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_local_sort_negctl_direction(impl):
    """Both runs best first (no bitonic alternation) as the golden must fail."""
    v, i, rv, ri = run_sort(impl, 5, True)
    gv, _ = golden_local_sort(v, i, 32)
    wrong = gv.clone()
    wrong[:, 32:] = gv[:, 32:].flip(1)
    assert_negative_control(
        value_codes(wrong).flatten(), value_codes(rv).flatten(), U16, exact=True
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_local_sort_negctl_tie_order(impl):
    """Ties broken by HIGHER index first (the other tie order) must fail the stable index check."""
    v, i, rv, ri = run_sort(impl, 5, True)
    gv, gi = golden_local_sort(v, 63 - i, 32)
    assert_negative_control(
        (63 - gi).double().flatten(), ri.double().flatten(), U16, exact=True
    )
