# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import PERF_LOOP_FACTOR_QUASAR
from helpers.param_config import parametrize
from helpers.perf.core import PerfRunType
from quasar.test_topk_quasar import (
    TOPK_FORMATS,
    TOPK_K,
    TOPK_SORT_DIRECTIONS,
    run_topk_quasar_case,
)

# Narrowed from TOPK_INPUT_DIMENSIONS in test_topk_quasar.py. Width drives the merge pipeline:
# TOPK_NUM_ITERATIONS is log2(value tiles), i.e. log2(width / 32 / 2), so [32,128] runs one
# iteration (no write-back), [32,256] two and [32,512] three -- each one beyond the first adds an
# L1 write-back round trip, which is the shape of the curve worth measuring. [64,128] carries the
# height multiplier. Dropped from the functional six: [256,128], whose height axis [64,128]
# already covers, and [32,1024], a fourth iteration on a trend three points establish.
PERF_INPUT_DIMENSIONS = [
    [32, 128],
    [64, 128],
    [32, 256],
    [32, 512],
]

# L1_TO_L1 only: the pipeline feeds back through L1 (pack posts PACK_UNPACK_L1, unpack waits on
# it), so an isolate that drops a thread deadlocks rather than measuring. The kernel
# static_asserts L1_TO_L1, so a sweep cannot ask for one by accident. Isolate stand-ins for this
# kernel are not implemented.
#
# Repetitions: above one tile pair ([32,256] and wider here) pack writes intermediates back to
# buffer_A, so passes 2..LOOP_FACTOR re-sort the previous write-back, not the original stimulus.
# Cycles do not depend on the values (straight-line network, fixed-latency SFPSWAP), so this
# measures "the kernel run LOOP_FACTOR times", not "the functional test run LOOP_FACTOR times".
# Refilling buffer_A per pass would add L1 traffic that is not part of the operation.


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    formats=TOPK_FORMATS,
    input_dimensions=PERF_INPUT_DIMENSIONS,
    K=TOPK_K,
    sort_direction=TOPK_SORT_DIRECTIONS,
    # Quasar implements no stable-sort bitonic network, so there is nothing to measure.
    stable_sort=[False],
    run_types=[[PerfRunType.L1_TO_L1]],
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
