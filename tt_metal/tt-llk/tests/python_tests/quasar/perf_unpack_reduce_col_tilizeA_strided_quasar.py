# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.format_config import DataFormat
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
    PerfRunType,
    ReducePool,
)
from helpers.param_config import flat_axes, parametrize
from helpers.perf.core import PerfReport
from quasar.test_unpack_reduce_col_tilizeA_strided_quasar import (
    PERF_UNPACK_REDUCE_COL_TILIZEA_STRIDED_COMBINATIONS,
    UNPACK_REDUCE_COL_TILIZEA_STRIDED_FLAT_NAMES,
)
from quasar.test_unpack_reduce_col_tilizeA_strided_quasar import (
    test_unpack_reduce_col_tilizeA_strided_quasar as run_unpack_reduce_col_tilizeA_strided,
)


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(
        UNPACK_REDUCE_COL_TILIZEA_STRIDED_FLAT_NAMES,
        PERF_UNPACK_REDUCE_COL_TILIZEA_STRIDED_COMBINATIONS,
    ),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_unpack_reduce_col_tilizeA_strided_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    input_dimensions,
    pool_type,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_unpack_reduce_col_tilizeA_strided(
        formats,
        dest_acc,
        dest_sync,
        input_dimensions,
        pool_type,
        tile_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# MATH_ISOLATE unpacks no data in its tile loop (it only sets dvalid), so its SrcB scaler is loaded once in INIT. These ids
# run MATH_ISOLATE alone, with no L1_TO_L1 or UNPACK_ISOLATE launch before it, to cover a run that cannot lean on an earlier
# launch's SrcB. They report into a throwaway PerfReport, so no perf sweep records these cells and the module's report
# keeps one column schema. One Max combination per input format keeps the run short.
MATH_ISOLATE_ALONE_COMBINATIONS = [
    combination
    for fmt in (DataFormat.Float16_b, DataFormat.Float32)
    for combination in [
        next(
            c
            for c in PERF_UNPACK_REDUCE_COL_TILIZEA_STRIDED_COMBINATIONS
            if c[0].input_format == fmt
            and c[0].output_format == fmt
            and c[4] == ReducePool.Max
        )
    ]
]


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        UNPACK_REDUCE_COL_TILIZEA_STRIDED_FLAT_NAMES,
        MATH_ISOLATE_ALONE_COMBINATIONS,
    ),
    run_types=[[PerfRunType.MATH_ISOLATE]],
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_unpack_reduce_col_tilizeA_strided_quasar_math_isolate_alone(
    formats,
    dest_acc,
    dest_sync,
    input_dimensions,
    pool_type,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_unpack_reduce_col_tilizeA_strided(
        formats,
        dest_acc,
        dest_sync,
        input_dimensions,
        pool_type,
        tile_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=PerfReport(),
    )
