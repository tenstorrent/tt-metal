# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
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
    get_bcast_col_custom_dest_accs,
    get_bcast_col_custom_num_blocks,
    get_bcast_col_custom_reinit_per_block,
    get_bcast_col_custom_rows_per_section,
    get_bcast_col_custom_tile_dimensions,
)


def _perf_dest_accs(formats, compensated):
    """The reuse op is measured at dest_acc=No only, where every block shape runs; its
    dest_acc=Yes points and Float32 rows are correctness coverage. The compensated op is
    measured at its only width, dest_acc=Yes."""
    keep = DestAccumulation.Yes if compensated else DestAccumulation.No
    return [
        dest_acc
        for dest_acc in get_bcast_col_custom_dest_accs(formats, compensated)
        if dest_acc == keep
    ]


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
