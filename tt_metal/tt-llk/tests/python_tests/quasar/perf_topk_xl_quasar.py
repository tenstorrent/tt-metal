# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
Perf for the Quasar topk_xl SFPU kernel.

Each case runs the functional variant of the same name through the shared config builder
(`_variant_kwargs`), so perf measures the configuration functional checks.

The sweep is a documented subset of the functional one, picked so every phase of the kernel is
timed by at least one case:

- fused_e2e   the production path: runtime chunk-id stamp, fused merge/rebuild, one global split.
- classic     the only flow that ends in mark_neginf_indices.
- local_sort  a single-chunk Separate run, which is local_sort plus a split and nothing else, so it
              isolates the sort network from the merge/rebuild tree. move_segment=True is the only
              case that runs move_segment_result.

fused_e2e and classic pin presorted=False: a presorted chunk skips the local sort, which is the bulk of the
work. local_sort runs both, so the pair isolates the sort network against the stamp and split around it.
"""

import pytest
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
    TopKSortDirection,
)
from helpers.param_config import parametrize
from quasar.test_topk_xl_quasar import (
    K_VALUES,
)
from quasar.test_topk_xl_quasar import test_topk_xl_classic as run_topk_xl_classic
from quasar.test_topk_xl_quasar import test_topk_xl_fused_e2e as run_topk_xl_fused_e2e
from quasar.test_topk_xl_quasar import (
    test_topk_xl_local_sort_order as run_topk_xl_local_sort_order,
)

_PERF_AXES = dict(
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)

# All three K values: the sort network's depth and the number of Dest tiles both scale with K, so
# they are separate instruction streams, not a repeat of one.
PERF_K = K_VALUES


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(K=PERF_K, num_chunks=[4], presorted=[False], **_PERF_AXES)
def test_perf_topk_xl_fused_e2e_quasar(
    perf_report, K, num_chunks, presorted, run_types, loop_factor, is_perf
):
    """The production flow. num_chunks=4 exercises the merge tree without a second 32-chunk segment."""
    run_topk_xl_fused_e2e(
        K,
        num_chunks,
        presorted,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    K=PERF_K, num_chunks=[2], partial_tail=[False], presorted=[False], **_PERF_AXES
)
def test_perf_topk_xl_classic_quasar(
    perf_report,
    K,
    num_chunks,
    partial_tail,
    presorted,
    run_types,
    loop_factor,
    is_perf,
):
    """The unfused flow, and the only one that ends in mark_neginf_indices."""
    run_topk_xl_classic(
        K,
        num_chunks,
        partial_tail,
        presorted,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    K=PERF_K,
    sort_direction=[TopKSortDirection.Descending],
    move_segment=lambda K: [False, True] if K == 2048 else [False],
    # Both: presorted=True skips the sort network entirely, so the pair measures what the
    # bitonic sort itself costs against the stamp and split that bracket it.
    presorted=[False, True],
    **_PERF_AXES,
)
def test_perf_topk_xl_local_sort_quasar(
    perf_report,
    K,
    sort_direction,
    move_segment,
    presorted,
    run_types,
    loop_factor,
    is_perf,
):
    """local_sort on its own. One direction only: the two differ in which SFPSWAP operands are
    selected at compile time, not in how many instructions issue."""
    run_topk_xl_local_sort_order(
        K,
        sort_direction,
        move_segment,
        presorted,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
