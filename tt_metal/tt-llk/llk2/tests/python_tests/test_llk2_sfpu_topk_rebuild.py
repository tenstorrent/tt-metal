# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-TOPK-REBUILD (CONTRACT.md §OP-SFPU-TOPK-REBUILD): llk::vec_topk_rebuild<{.topk_order = Descending,
.topk_stable}>(values, indices, m_iter, k, skip_second) on a [values 0, values 1, indices 0, indices 1] Dest group,
and the whole Qwen top-k iteration (canonicalize, local sort, merge, rebuild).

LLK 1.0 usage reproduced (Qwen sampling.cpp top_k): topk_tile_init(); topk_rebuild<stable_sort = true,
DST_ACCUM_MODE, fused = false, rank_stamped = false, TopkTieOrder::Descending>(0, a = false, m_iter, K = 32,
logk = 5, skip_second = true) after topk_merge; the iteration test runs topk_canonicalize_negzero_values(0),
topk_local_sort(0, 0, 4), topk_merge(0, 0, 32), topk_rebuild(0, false, 0, 32, 5, 1) on transposed input tiles
(tt-llk topk_test.cpp's one-iteration order; sampling packs and reloads between the local sort and the merge,
which is the identity for Float16_b / UInt16).

Rebuild input: the merge golden (each run bitonic). Golden: run A (tile 0) sorted best first; without skip_second
run B (tile 1) sorted worst first too (with skip_second tile 1 / 3 are not part of the result). Iteration golden:
tile 0 column c = the 32 best of input row c, best first, with their indices = torch.topk(stable) semantics.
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
    golden_rebuild,
    golden_topk32,
    run_topk_kernel,
    seq_index,
    seq_to_dest,
    topk_values,
    value_codes,
)

OP = "OP-SFPU-TOPK-REBUILD"
IMPLS = impl_params("vec", *HEADERS)
U16 = DataFormat.UInt16


def run_rebuild(impl, stable, m_iter, skip_second, seed=0):
    mv, mi = golden_merge(*golden_local_sort(topk_values(seed), seq_index(), 32))
    r0, r1, x0, x1 = run_topk_kernel(
        impl,
        Stage.Rebuild,
        seq_to_dest(mv),
        seq_to_dest(mi),
        {
            "TRANSPOSE": False,
            "STABLE": stable,
            "LOGK": 5,
            "M_ITER": m_iter,
            "SKIP_SECOND": skip_second,
        },
    )
    return mv, mi, dest_to_seq(r0, r1), dest_to_seq(x0, x1)


def result_part(t, skip_second):
    return t[:, :32] if skip_second else t


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("stable", [True, False], ids=["stable", "unstable"])
@pytest.mark.parametrize("m_iter", [0, 1], ids=["m_iter0", "m_iter1"])
@pytest.mark.parametrize("skip_second", [1, 0], ids=["skip_second", "both_runs"])
def test_llk2_sfpu_topk_rebuild(impl, stable, m_iter, skip_second):
    mv, mi, rv, ri = run_rebuild(impl, stable, m_iter, skip_second)
    gv, gi = golden_rebuild(mv, mi, bool(skip_second))
    p = lambda t: result_part(t, skip_second)  # noqa: E731
    assert_matches(
        value_codes(p(gv)).flatten(), value_codes(p(rv)).flatten(), U16, exact=True
    )
    if stable:
        assert_matches(
            p(gi).double().flatten(), p(ri).double().flatten(), U16, exact=True
        )
    else:
        for c in range(32):
            got = sorted(zip(value_codes(p(rv)[c]).tolist(), p(ri)[c].tolist()))
            assert got == sorted(
                zip(value_codes(p(gv)[c]).tolist(), p(gi)[c].tolist())
            ), f"column {c}: pairs changed"
    key = f"{OP}-{'stable' if stable else 'unstable'}-m{m_iter}-skip{skip_second}"
    equivalence(
        key,
        impl,
        torch.cat([value_codes(p(rv)).flatten(), p(ri).double().flatten()]),
        U16,
        bitwise_expected=True,
    )


def run_iteration(impl, stable, seed):
    v = topk_values(seed)
    i = seq_index()
    r0, r1, x0, x1 = run_topk_kernel(
        impl,
        Stage.Pipeline,
        (v[:, :32].contiguous(), v[:, 32:].contiguous()),
        (i[:, :32].contiguous(), i[:, 32:].contiguous()),
        {"TRANSPOSE": True, "STABLE": stable, "LOGK": 5, "M_ITER": 0, "SKIP_SECOND": 1},
    )
    return v, i, dest_to_seq(r0, r1), dest_to_seq(x0, x1)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_llk2_sfpu_topk_qwen_iteration(impl, seed):
    """sampling.cpp's top-32 of 64 (stable): exact values and indices of the 32 best per row."""
    v, i, rv, ri = run_iteration(impl, True, seed)
    gv, gi = golden_topk32(v, i)
    assert_matches(
        value_codes(gv[:, :32]).flatten(),
        value_codes(rv[:, :32]).flatten(),
        U16,
        exact=True,
    )
    assert_matches(
        gi[:, :32].double().flatten(), ri[:, :32].double().flatten(), U16, exact=True
    )
    equivalence(
        f"{OP}-iteration-s{seed}",
        impl,
        torch.cat([value_codes(rv[:, :32]).flatten(), ri[:, :32].double().flatten()]),
        U16,
        bitwise_expected=True,
    )


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_rebuild_negctl_ascending(impl):
    """Tile 0 sorted worst first (the other direction) must fail."""
    mv, mi, rv, ri = run_rebuild(impl, True, 0, 1)
    gv, _ = golden_rebuild(mv, mi, True)
    assert_negative_control(
        value_codes(gv[:, :32].flip(1)).flatten(),
        value_codes(rv[:, :32]).flatten(),
        U16,
        exact=True,
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_qwen_iteration_negctl_unstable_ties(impl):
    """The top-32 with ties broken by the HIGHER index (torch's unstable choice is free to) must fail the index check."""
    v, i, rv, ri = run_iteration(impl, True, 0)
    gv, gi = golden_topk32(v, 63 - i)
    assert_negative_control(
        (63 - gi[:, :32]).double().flatten(),
        ri[:, :32].double().flatten(),
        U16,
        exact=True,
    )
