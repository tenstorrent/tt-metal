# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Perf for the Quasar EMA entry (sfpu_ema_quasar_test.cpp), the functional sweep on a Half-sync Dest.

The EMA runs on the math thread after the datacopy, so MATH_ISOLATE is the datacopy and the SFPU
chain together.
"""

import pytest
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
    DestAccumulation,
    DestSync,
    Transpose,
)
from helpers.param_config import parametrize
from quasar.test_sfpu_ema_quasar import EMA_SWEEP
from quasar.test_sfpu_ema_quasar import test_sfpu_ema_quasar as run_sfpu_ema_quasar

# Quasar perf runs DestSync.Half only. The 32-bit Dest and transpose_dest forms are
# functional-only: their L1_TO_L1 run (LOOP_FACTOR chains back to back) hangs on the perf simulator
# in every attempt while the isolates pass, and a single functional chain of 16 transposed tiles
# hangs too, so long chains whose datacopy or transpose consumes SrcB need an LLK-side look first.
# Functional-only until https://github.com/tenstorrent/tt-metal/issues/69559 is resolved.
PERF_EMA_SWEEP = {
    **EMA_SWEEP,
    "dest_sync": [DestSync.Half],
    "dest_acc": [DestAccumulation.No],
    "math_transpose_faces": [Transpose.No],
}


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **PERF_EMA_SWEEP,
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_sfpu_ema_quasar(
    perf_report,
    formats,
    dest_sync,
    dest_acc,
    math_transpose_faces,
    num_time_tiles,
    run_types,
    loop_factor,
    is_perf,
):
    run_sfpu_ema_quasar(
        formats,
        dest_sync,
        dest_acc,
        math_transpose_faces,
        num_time_tiles,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
