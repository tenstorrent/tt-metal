# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.format_config import DataFormat
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    BroadcastType,
    DestAccumulation,
    MathOperation,
)
from helpers.param_config import input_output_formats, parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_eltwise_bcast_col_custom import (
    BCAST_COL_CUSTOM_TILE_DIMENSIONS,
    _run_eltwise_bcast_col_custom,
    get_bcast_col_custom_ct_dims,
    get_bcast_col_custom_num_blocks,
    get_bcast_col_custom_rows_per_section,
)


@pytest.mark.perf
@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Float16_b,
        ]
    ),
    mathop=[MathOperation.Elwsub, MathOperation.Elwmul],
    # Narrowed to dest_acc=No, which measures every block shape; the functional dest_acc=Yes
    # points (sections of at most 4 tiles, and (4, 4, 1)) and the Float32 rows, which need a
    # 32-bit Dest, are correctness coverage only.
    dest_acc=[DestAccumulation.No],
    math_fidelity=ALL_MATH_FIDELITIES,
    broadcast_type=[BroadcastType.Column],
    tile_dimensions=BCAST_COL_CUSTOM_TILE_DIMENSIONS,
    ct_dim=get_bcast_col_custom_ct_dims,
    num_blocks=get_bcast_col_custom_num_blocks,
    rows_per_section=get_bcast_col_custom_rows_per_section,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_eltwise_bcast_col_custom(
    perf_report,
    formats,
    mathop,
    dest_acc,
    math_fidelity,
    broadcast_type,
    tile_dimensions,
    ct_dim,
    num_blocks,
    rows_per_section,
    run_types,
    loop_factor,
    is_perf,
):
    _run_eltwise_bcast_col_custom(
        formats,
        mathop,
        dest_acc,
        math_fidelity,
        broadcast_type,
        tile_dimensions,
        ct_dim,
        num_blocks,
        rows_per_section,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
