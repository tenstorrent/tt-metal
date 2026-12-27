# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0


import pytest
from helpers.golden_generators import ELEMENTS_PER_TILE
from helpers.param_config import parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_sfpu_reduce import (
    SFPU_REDUCE_PERF_LOOP_FACTOR,
    SFPU_REDUCE_PERF_POOLS,
    SFPU_REDUCE_PERF_SWEEP,
    SfpuReduceDispatch,
    _run_sfpu_reduce,
    _sfpu_reduce_config_kwargs,
    sfpu_reduce_perf_input_dimensions,
    use_int32_twos_complement,
)


# Direct dispatch, every stage. perf_sfpu_reduce_dispatch times the compute-API dispatch paths.
@pytest.mark.perf
@parametrize(
    **{**SFPU_REDUCE_PERF_SWEEP, "pool_type": SFPU_REDUCE_PERF_POOLS},
    input_dimensions=sfpu_reduce_perf_input_dimensions,
    sfpu_reduce_dispatch=[SfpuReduceDispatch.Direct],
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[SFPU_REDUCE_PERF_LOOP_FACTOR],
    is_perf=[True],
)
def test_perf_sfpu_reduce(
    perf_report,
    formats,
    dest_acc,
    mathop,
    pool_type,
    input_dimensions,
    sfpu_reduce_dispatch,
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
            sfpu_reduce_dispatch=sfpu_reduce_dispatch,
        ),
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
    )
