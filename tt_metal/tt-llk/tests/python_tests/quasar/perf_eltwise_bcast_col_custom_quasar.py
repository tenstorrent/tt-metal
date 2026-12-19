# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import PERF_LOOP_FACTOR_QUASAR, PERF_RUN_TYPES_QUASAR
from helpers.param_config import parametrize, quasar_dest_sync_modes
from quasar.test_eltwise_bcast_col_custom_quasar import (
    BCAST_COL_CUSTOM_PERF_FORMATS,
    bcast_col_custom_ct_dims,
    bcast_col_custom_dest_accs,
    bcast_col_custom_num_blocks,
    bcast_col_custom_reinit_per_block,
    bcast_col_custom_rows_per_section,
    bcast_col_custom_tile_dimensions,
)
from quasar.test_eltwise_bcast_col_custom_quasar import (
    test_eltwise_bcast_col_custom_quasar as run_eltwise_bcast_col_custom,
)

# The functional sweep narrowed to what the Quasar SDPA runs: Float16_b operands at a 16-bit
# Dest, DestSync.Half, and the PERF_TILE_SIZES tile (32x32). Every block shape that fits the
# section is kept, so the SDPA sub blocks (sbw in {1, 2, 4, 8} at sbh=1, and sbh in {2, 4, 8}) are measured
# with and without the per-block reinit SDPA issues.


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    formats=BCAST_COL_CUSTOM_PERF_FORMATS,
    dest_acc=lambda formats: bcast_col_custom_dest_accs(formats, is_perf=True),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=True),
    tile_dimensions=bcast_col_custom_tile_dimensions(is_perf=True),
    ct_dim=bcast_col_custom_ct_dims,
    num_blocks=bcast_col_custom_num_blocks,
    rows_per_section=bcast_col_custom_rows_per_section,
    reinit_per_block=bcast_col_custom_reinit_per_block,
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_eltwise_bcast_col_custom_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    tile_dimensions,
    ct_dim,
    num_blocks,
    rows_per_section,
    reinit_per_block,
    run_types,
    loop_factor,
    is_perf,
):
    run_eltwise_bcast_col_custom(
        formats,
        dest_acc,
        dest_sync,
        tile_dimensions,
        ct_dim,
        num_blocks,
        rows_per_section,
        reinit_per_block,
        run_types,
        loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
