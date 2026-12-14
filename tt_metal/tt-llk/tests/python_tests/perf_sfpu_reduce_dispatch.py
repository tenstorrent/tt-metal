# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0


import pytest
from helpers.golden_generators import ELEMENTS_PER_TILE
from helpers.llk_params import PerfRunType
from helpers.param_config import parametrize
from test_sfpu_reduce import (
    SFPU_REDUCE_PERF_LOOP_FACTOR,
    SFPU_REDUCE_PERF_POOLS,
    SFPU_REDUCE_PERF_SWEEP,
    _run_sfpu_reduce,
    _sfpu_reduce_config_kwargs,
    sfpu_reduce_perf_input_dimensions,
    use_int32_twos_complement,
)
from test_sfpu_reduce_dispatch import SFPU_REDUCE_API_DISPATCHES


# The perf_sfpu_reduce points through the compute-API dispatch paths. Dispatch is read only by the
# math thread's reduce, which runs in L1_TO_L1 and MATH_ISOLATE. UNPACK_ISOLATE and PACK_ISOLATE build
# the same kernel as Direct, so perf_sfpu_reduce times those stages once.
@pytest.mark.perf
@parametrize(
    **{**SFPU_REDUCE_PERF_SWEEP, "pool_type": SFPU_REDUCE_PERF_POOLS},
    input_dimensions=sfpu_reduce_perf_input_dimensions,
    sfpu_reduce_dispatch=SFPU_REDUCE_API_DISPATCHES,
    run_types=[[PerfRunType.L1_TO_L1, PerfRunType.MATH_ISOLATE]],
    loop_factor=[SFPU_REDUCE_PERF_LOOP_FACTOR],
    is_perf=[True],
)
def test_perf_sfpu_reduce_dispatch(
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
