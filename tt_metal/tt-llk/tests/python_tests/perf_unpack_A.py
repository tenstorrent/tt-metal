# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import PerfRunType
from helpers.param_config import parametrize
from test_unpack_A import (
    UNPACK_A_TRANSPOSE_OF_FACES_SWEEP,
    _run_unpack_A_transpose_of_faces_unpack_to_dest,
)

# Unpack to dest has no math stage to isolate, so MATH_ISOLATE is left out.
UNPACK_TO_DEST_PERF_RUN_TYPES = [
    PerfRunType.L1_TO_L1,
    PerfRunType.UNPACK_ISOLATE,
    PerfRunType.PACK_ISOLATE,
]


@pytest.mark.perf
@parametrize(
    **UNPACK_A_TRANSPOSE_OF_FACES_SWEEP,
    run_types=[UNPACK_TO_DEST_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_unpack_A_transpose_of_faces_unpack_to_dest(
    perf_report, tile_dimensions, run_types, loop_factor, is_perf
):
    _run_unpack_A_transpose_of_faces_unpack_to_dest(
        tile_dimensions,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
