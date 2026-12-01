# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0


import pytest
from helpers.golden_generators import ELEMENTS_PER_TILE
from helpers.llk_params import DestAccumulation, PerfRunType, ReducePool
from helpers.param_config import parametrize
from test_sfpu_reduce import (
    SFPU_REDUCE_PERF_SWEEP,
    _run_sfpu_reduce,
    _sfpu_reduce_config_kwargs,
    is_valid_reduce_dimension,
    use_int32_twos_complement,
)

SINGLE_TILE = [32, 32]
# Dest-full tall and wide blocks and the 2x2 square, the shapes the Quasar SFPU reduce perf
# sweep adds to the single tile (quasar/perf_sfpu_reduce_quasar.py). Each is kept only where
# the functional sweep's validity check accepts it for the format and reduce axis.
MULTI_TILE_DIMENSIONS = [[128, 32], [32, 128], [64, 64]]

# The single tile keeps the full loop-factor series; the multi-tile shapes use three points so the
# sweep stays about a third larger instead of four times.
SINGLE_TILE_LOOP_FACTORS = list(range(10, 201, 10))
MULTI_TILE_LOOP_FACTORS = [10, 100, 200]


def perf_input_dimensions(mathop, formats):
    return [SINGLE_TILE] + [
        dim
        for dim in MULTI_TILE_DIMENSIONS
        if is_valid_reduce_dimension(mathop, DestAccumulation.Yes, formats, dim)
    ]


def perf_loop_factors(input_dimensions):
    return (
        SINGLE_TILE_LOOP_FACTORS
        if input_dimensions == SINGLE_TILE
        else MULTI_TILE_LOOP_FACTORS
    )


@pytest.mark.perf
@parametrize(
    **{
        **SFPU_REDUCE_PERF_SWEEP,
        "pool_type": [
            ReducePool.Max,
            ReducePool.Sum,
            ReducePool.Average,
            ReducePool.Min,
        ],
    },
    input_dimensions=perf_input_dimensions,
    run_types=[[PerfRunType.MATH_ISOLATE]],
    loop_factor=perf_loop_factors,
    is_perf=[True],
)
def test_perf_sfpu_reduce(
    perf_report,
    formats,
    dest_acc,
    mathop,
    pool_type,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    tile_count = input_dimensions[0] * input_dimensions[1] // ELEMENTS_PER_TILE

    _run_sfpu_reduce(
        _sfpu_reduce_config_kwargs(
            formats,
            dest_acc,
            mathop,
            pool_type,
            input_dimensions,
            tile_count,
            src_A=None,
            src_B=None,
            is_perf=is_perf,
            loop_factor=loop_factor,
            twos_complement=use_int32_twos_complement(formats, pool_type, mathop),
        ),
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
    )
