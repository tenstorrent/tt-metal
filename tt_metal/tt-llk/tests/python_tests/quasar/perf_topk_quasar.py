# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import PERF_LOOP_FACTOR_QUASAR, TopKSortDirection
from helpers.param_config import parametrize
from helpers.perf.core import PerfRunType
from quasar.test_topk_quasar import run_topk_quasar_case

# The Quasar bitonic TopK runs one format: Float16_b values with Int16-transported u16 indices.
# The kernel is written for 32x32 tiles, so there is no tile-size axis to sweep.
PERF_FORMATS = [InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)]

# Width drives the merge pipeline: TOPK_NUM_ITERATIONS is log2(width tiles), so each step up
# adds a merge iteration and its L1 write-back round trip. Height multiplies the whole
# pipeline, so one taller case is enough to show it scales. These are the functional sweep's
# dimensions, less the widest two, which only lengthen an already linear trend.
PERF_INPUT_DIMENSIONS = [
    [32, 128],
    [32, 256],
    [64, 128],
]

# Both directions: ArgMin reverses SFPSWAP through a LaneConfig write plus its SFPNOP pair
# (bitonic_topk_ph3_st4_to_1), so it is not symmetric with ArgMax.
PERF_SORT_DIRECTIONS = [TopKSortDirection.Descending, TopKSortDirection.Ascending]

# Quasar implements no stable-sort bitonic network; the functional sweep skips stable_sort=True,
# so perf has nothing to measure there.
PERF_STABLE_SORT = [False]

# L1_TO_L1 only. The isolates need per-thread stand-ins this kernel does not have yet: its
# pipeline feeds back through L1 (pack posts TOPK_L1_WB_SEM, unpack waits on it), so an isolate
# that drops a thread deadlocks rather than measuring. Adding those stand-ins is tracked
# separately; the kernel static_asserts L1_TO_L1 so a sweep cannot ask for them by accident.
#
# What the repetitions measure. The same L1 feedback means a pass leaves its intermediates in
# buffer_A, so for widths above one tile pair (TOPK_NUM_ITERATIONS > 1, i.e. [32,256] here)
# passes 2..LOOP_FACTOR re-sort the previous pass's write-back rather than the original stimulus.
# The timing is unaffected: the bitonic network is straight-line code whose cycle count does not
# depend on the values, and the only data-dependent instruction, SFPSWAP, is fixed-latency. But
# pass 1 is the only one that repeats the functional run exactly, so this is "the kernel run
# LOOP_FACTOR times", not "the functional test run LOOP_FACTOR times". Restoring buffer_A per pass
# would need a pristine copy and the L1 traffic to refill it, which would change what is measured.
PERF_RUN_TYPES_TOPK_QUASAR = [[PerfRunType.L1_TO_L1]]


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    formats=PERF_FORMATS,
    input_dimensions=PERF_INPUT_DIMENSIONS,
    K=[32],
    sort_direction=PERF_SORT_DIRECTIONS,
    stable_sort=PERF_STABLE_SORT,
    run_types=PERF_RUN_TYPES_TOPK_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_topk_quasar(
    perf_report,
    formats,
    input_dimensions,
    K,
    sort_direction,
    stable_sort,
    run_types,
    loop_factor,
    is_perf,
):
    """Time the Quasar bitonic TopK through the shared correctness harness."""
    run_topk_quasar_case(
        formats,
        input_dimensions,
        K,
        sort_direction,
        stable_sort,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
