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
from helpers.param_config import flat_axes, input_output_formats, parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_eltwise_bcast_col_custom import (
    BCAST_COL_CUSTOM_TILE_DIMENSIONS,
    _run_eltwise_bcast_col_custom,
    get_bcast_col_custom_block_shapes,
)


@pytest.mark.perf
@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Float16_b,
        ]
    ),
    mathop=[MathOperation.Elwsub, MathOperation.Elwmul],
    # Narrowed to dest_acc=No, which measures every ct_dim; the functional dest_acc=Yes points
    # (ct_dim <= 4, and (4, 4)) are correctness coverage only.
    dest_acc=[DestAccumulation.No],
    math_fidelity=ALL_MATH_FIDELITIES,
    broadcast_type=[BroadcastType.Column],
    tile_dimensions=BCAST_COL_CUSTOM_TILE_DIMENSIONS,
    **flat_axes(
        ("ct_dim", "num_blocks"),
        get_bcast_col_custom_block_shapes(DestAccumulation.No),
    ),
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
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
