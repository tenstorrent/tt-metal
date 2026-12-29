# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
    DataCopyType,
)
from helpers.param_config import flat_axes, parametrize
from quasar.test_eltwise_unary_datacopy_quasar import (
    DATACOPY_FLAT_NAMES,
    PERF_DATACOPY_COMBINATIONS,
)
from quasar.test_eltwise_unary_datacopy_quasar import (
    test_eltwise_unary_datacopy_quasar as run_eltwise_unary_datacopy,
)

# Quasar copy_block hardcodes DataCopyType::A2D (UNP_A), so B2D has no production block call.
_DATA_COPY_TYPE_IDX = DATACOPY_FLAT_NAMES.index("data_copy_type")
PERF_DATACOPY_BLOCK_COMBINATIONS = [
    combo
    for combo in PERF_DATACOPY_COMBINATIONS
    if combo[_DATA_COPY_TYPE_IDX] == DataCopyType.A2D
]


@pytest.mark.nightly
@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(DATACOPY_FLAT_NAMES, PERF_DATACOPY_COMBINATIONS),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_eltwise_unary_datacopy_quasar(
    perf_report,
    formats,
    dest_acc,
    data_copy_type,
    input_dimensions,
    dest_sync,
    dest_index,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_eltwise_unary_datacopy(
        formats,
        dest_acc,
        data_copy_type,
        input_dimensions,
        dest_sync,
        dest_index,
        tile_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.nightly
@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(DATACOPY_FLAT_NAMES, PERF_DATACOPY_BLOCK_COMBINATIONS),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_eltwise_unary_datacopy_block_quasar(
    perf_report,
    formats,
    dest_acc,
    data_copy_type,
    input_dimensions,
    dest_sync,
    dest_index,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_eltwise_unary_datacopy(
        formats,
        dest_acc,
        data_copy_type,
        input_dimensions,
        dest_sync,
        dest_index,
        tile_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        copy_block=True,
    )
