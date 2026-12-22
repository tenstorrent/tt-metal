# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from helpers.golden_generators import TILE_DIM
from helpers.llk_params import ReducePool
from helpers.param_config import parametrize
from test_sfpu_reduce import (
    SfpuReduceDispatch,
    check_sfpu_reduce,
    get_format_input_bounds,
    get_reduce_formats,
    get_supported_reduce_axioms,
    sfpu_reduce_perf_dest_acc,
    sfpu_reduce_perf_input_dimensions,
)

# The compute-API dispatch paths; test_sfpu_reduce covers Direct.
SFPU_REDUCE_API_DISPATCHES = [SfpuReduceDispatch.Api, SfpuReduceDispatch.ApiReinit]


# The API dispatch paths change only how the reduce is called, not its arithmetic, so they are
# checked on the perf sweep's shapes and dest_acc, with one stimulus range and full tiles.
@parametrize(
    formats=get_reduce_formats,
    mathop=get_supported_reduce_axioms,
    dest_acc=sfpu_reduce_perf_dest_acc,
    input_bounds=lambda formats: get_format_input_bounds(formats)[:1],
    pool_type=[ReducePool.Min, ReducePool.Max, ReducePool.Sum, ReducePool.Average],
    input_dimensions=sfpu_reduce_perf_input_dimensions,
    sfpu_reduce_dispatch=SFPU_REDUCE_API_DISPATCHES,
)
def test_sfpu_reduce_dispatch(
    formats,
    dest_acc,
    mathop,
    pool_type,
    input_bounds,
    input_dimensions,
    sfpu_reduce_dispatch,
):
    check_sfpu_reduce(
        formats,
        dest_acc,
        mathop,
        pool_type,
        input_bounds,
        input_dimensions,
        TILE_DIM,
        sfpu_reduce_dispatch,
    )
