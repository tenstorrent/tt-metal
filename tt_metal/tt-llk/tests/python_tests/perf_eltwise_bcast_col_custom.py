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
from helpers.param_config import parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_eltwise_bcast_col_custom import (
    BCAST_COL_CUSTOM_FORMATS,
    _run_eltwise_bcast_col_custom,
    get_bcast_col_custom_compensated,
    get_bcast_col_custom_ct_dims,
    get_bcast_col_custom_num_blocks,
    get_bcast_col_custom_reinit_per_block,
    get_bcast_col_custom_rows_per_section,
    get_bcast_col_custom_tile_dimensions,
)


def _perf_dest_accs(formats, compensated):
    """Narrowed to dest_acc=No for the reuse op, which measures every block shape there; its
    dest_acc=Yes points (sections of at most 4 tiles, and (4, 4, 1)) and its Float32 rows, which
    need a 32-bit Dest, are correctness coverage only. The compensated op runs only at
    dest_acc=Yes, so it is measured there, in Float16_b and Float32."""
    if compensated:
        return [DestAccumulation.Yes]
    if formats.input_format == DataFormat.Float32:
        return []
    return [DestAccumulation.No]


@pytest.mark.perf
@parametrize(
    formats=BCAST_COL_CUSTOM_FORMATS,
    mathop=[MathOperation.Elwsub, MathOperation.Elwmul],
    compensated=get_bcast_col_custom_compensated,
    dest_acc=_perf_dest_accs,
    math_fidelity=ALL_MATH_FIDELITIES,
    broadcast_type=[BroadcastType.Column],
    tile_dimensions=get_bcast_col_custom_tile_dimensions,
    ct_dim=get_bcast_col_custom_ct_dims,
    num_blocks=get_bcast_col_custom_num_blocks,
    rows_per_section=get_bcast_col_custom_rows_per_section,
    reinit_per_block=get_bcast_col_custom_reinit_per_block,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_eltwise_bcast_col_custom(
    perf_report,
    formats,
    mathop,
    compensated,
    dest_acc,
    math_fidelity,
    broadcast_type,
    tile_dimensions,
    ct_dim,
    num_blocks,
    rows_per_section,
    reinit_per_block,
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
        compensated=compensated,
        reinit_per_block=reinit_per_block,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
