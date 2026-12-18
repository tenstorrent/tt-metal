# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

# Perf twin of test_reduce_block_max_quasar.py, narrowed to the shapes the Quasar SDPA reduce_c
# runs (reduce_block_max_row<Sk_chunk_t> over REDUCE_GRANULARITY rows per Dest section):
#   * formats: Float16_b only. Quasar SDPA forces a 16-bit Dest, so its QK^T scores are Float16_b.
#   * block_ct_dim = Sk_chunk_t for the 32-, 64-, 128- and 256-token K chunks the Quasar SDPA
#     tests use (the program factory default is 32).
#   * rows_per_dest = REDUCE_GRANULARITY: 1 for a one-tile Q chunk, 4 (the dst_size / 2 cap) from a
#     four-tile Q chunk up.
#   * tile_dimensions: the PERF_TILE_SIZES classes the functional sweep has, which is 32x32 only.
#   * respect_trigger and overlap_first_half stay false: the Quasar LLK rejects both, and the SDPA
#     streaming path that sets them is not built on Quasar.
#   * dest_sync: Half only, as every Quasar perf module.

import pytest
from helpers.data_format_inference import dest_acc_for
from helpers.format_config import DataFormat
from helpers.llk_params import PERF_LOOP_FACTOR_QUASAR, PERF_RUN_TYPES_QUASAR
from helpers.param_config import (
    input_output_formats,
    parametrize,
    quasar_dest_sync_modes,
    runtime,
    select_perf_tile_sizes,
)
from quasar.test_reduce_block_max_quasar import (
    TILE_DIMENSIONS,
)
from quasar.test_reduce_block_max_quasar import (
    test_reduce_block_max_runtime_quasar as run_reduce_block_max_runtime_quasar,
)

SDPA_BLOCK_CT_DIMS = [1, 2, 4, 8]
SDPA_ROWS_PER_DEST = [1, 4]


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    block_ct_dim=runtime(SDPA_BLOCK_CT_DIMS),
    tile_dimensions=runtime(select_perf_tile_sizes(TILE_DIMENSIONS)),
    rows_per_dest=SDPA_ROWS_PER_DEST,
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=True),
    dest_acc=lambda formats: [dest_acc_for(formats.output_format)],
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_reduce_block_max_runtime_quasar(
    perf_report,
    formats,
    block_ct_dim,
    tile_dimensions,
    rows_per_dest,
    dest_sync,
    dest_acc,
    run_types,
    loop_factor,
    is_perf,
):
    run_reduce_block_max_runtime_quasar(
        formats,
        block_ct_dim,
        tile_dimensions,
        rows_per_dest,
        dest_sync,
        dest_acc,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
