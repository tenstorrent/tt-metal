# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.param_config import generate_perf_input_dimensions, parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from helpers.tile_shape import construct_tile_shape
from test_eltwise_unary_datacopy import (
    DATACOPY_SUB_BYTE_SWEEP,
    DATACOPY_SWEEP,
    _run_unary_datacopy_test,
)


def _perf_input_dimensions(dest_acc, tile_dimensions):
    """The functional sizes plus the dest-full blocks for 32x32 tiles, as on Quasar.

    The 16-wide partial tiles keep the functional sizes: the kernel's block count
    divides by zero for their dest-full blocks.
    """
    if list(tile_dimensions) != [32, 32]:
        return DATACOPY_SWEEP["input_dimensions"]
    dest_full = generate_perf_input_dimensions(
        dest_acc, tile_shape=construct_tile_shape(tuple(tile_dimensions))
    )
    return DATACOPY_SWEEP["input_dimensions"] + [
        dims for dims in dest_full if dims not in DATACOPY_SWEEP["input_dimensions"]
    ]


@pytest.mark.perf
@parametrize(
    **{**DATACOPY_SWEEP, "input_dimensions": _perf_input_dimensions},
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_eltwise_unary_datacopy(
    perf_report,
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        tile_dimensions,
        tilize,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@parametrize(
    **DATACOPY_SUB_BYTE_SWEEP,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_eltwise_unary_datacopy_sub_byte_bfp(
    perf_report,
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        tile_dimensions,
        tilize,
        input_dimensions,
        quantize_golden_input=True,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
