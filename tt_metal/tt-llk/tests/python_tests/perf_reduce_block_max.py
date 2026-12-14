# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import DestSync
from helpers.param_config import parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_reduce_block_max import (
    BLOCK_CT_DIMS,
    BLOCK_CT_DIMS_RUNTIME,
    FORMATS,
    _run_reduce_block_max,
    block_max_tile_dimensions,
    rows_per_dest_half_sync,
)

PERF_LOOP_FACTOR = 32

# Perf narrows the runtime family's dest_sync to Half, as other Wormhole/Blackhole perf
# sweeps do. Full changes only the dest-section bookkeeping, and its extra rows_per_dest
# (8 at a 32-bit Dest) stays functional-only.
PERF_DEST_SYNCS = [DestSync.Half]


@pytest.mark.perf
@parametrize(
    formats=FORMATS,
    block_ct_dim=BLOCK_CT_DIMS,
    tile_dimensions=block_max_tile_dimensions,
    rows_per_dest=rows_per_dest_half_sync,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[PERF_LOOP_FACTOR],
    is_perf=[True],
)
def test_perf_reduce_block_max(
    perf_report,
    formats,
    block_ct_dim,
    tile_dimensions,
    rows_per_dest,
    run_types,
    loop_factor,
    is_perf,
):
    _run_reduce_block_max(
        formats,
        block_ct_dim,
        tile_dimensions=tile_dimensions,
        rows_per_dest=rows_per_dest,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )


@pytest.mark.perf
@parametrize(
    formats=FORMATS,
    block_ct_dim=BLOCK_CT_DIMS_RUNTIME,
    tile_dimensions=block_max_tile_dimensions,
    dest_sync=PERF_DEST_SYNCS,
    rows_per_dest=rows_per_dest_half_sync,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[PERF_LOOP_FACTOR],
    is_perf=[True],
)
def test_perf_reduce_block_max_runtime(
    perf_report,
    formats,
    block_ct_dim,
    tile_dimensions,
    dest_sync,
    rows_per_dest,
    run_types,
    loop_factor,
    is_perf,
):
    _run_reduce_block_max(
        formats,
        block_ct_dim,
        use_runtime=True,
        tile_dimensions=tile_dimensions,
        rows_per_dest=rows_per_dest,
        dest_sync=dest_sync,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
