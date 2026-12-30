# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.constraints import REUSE_DEST_MATH_OPS, get_valid_math_fidelities
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
    DestAccumulation,
    EltwiseBinaryReuseDestType,
)
from helpers.param_config import (
    parametrize,
    quasar_dest_sync_modes,
    runtime,
    select_perf_tile_sizes,
)
from helpers.tile_constants import DEFAULT_TILE_C_DIM, MAX_FACE_R_DIM
from quasar.test_eltwise_binary_reuse_dest_quasar import (
    BASELINE_TILE_DIMENSIONS,
    REUSE_DEST_FORMATS,
    REUSE_DEST_WIDE_DEST_FORMATS,
    reuse_dest_input_dimensions,
    reuse_dest_tile_dimensions,
)
from quasar.test_eltwise_binary_reuse_dest_quasar import (
    test_eltwise_binary_reuse_dest_quasar as run_eltwise_binary_reuse_dest,
)
from quasar.test_eltwise_binary_reuse_dest_quasar import (
    valid_output_dimensions,
    wide_dest_input_dimensions,
    wide_dest_math_fidelities,
    wide_dest_output_dimensions,
)


def _perf_tile_dimensions(formats, math_fidelity, dest_sync):
    """The PERF_TILE_SIZES shapes (two tiny ones at LoFi) the functional sweep runs for this config.

    select_perf_tile_sizes() only matches the (1, 32) and (2, 32) tiny-tile representatives.
    HiFi4 sweeps the class with (4, 32) alone, so the class is timed with the functional
    sweep's own tiny shape (rows below a face, full width) when both are absent.
    """
    functional = reuse_dest_tile_dimensions(formats, math_fidelity, dest_sync)
    selected = select_perf_tile_sizes(functional)
    tiny = [
        dims
        for dims in functional
        if dims[0] < MAX_FACE_R_DIM and dims[1] == DEFAULT_TILE_C_DIM
    ]
    if tiny and not any(dims in tiny for dims in selected):
        selected.append(min(tiny))
    return selected


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    formats=REUSE_DEST_FORMATS,
    mathop=REUSE_DEST_MATH_OPS,
    math_fidelity=lambda formats, mathop: get_valid_math_fidelities(formats, mathop),
    reuse_dest_type=[
        EltwiseBinaryReuseDestType.DEST_TO_SRCA,
        EltwiseBinaryReuseDestType.DEST_TO_SRCB,
    ],
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=True),
    tile_dimensions=runtime(_perf_tile_dimensions),
    input_dimensions=runtime(reuse_dest_input_dimensions),
    output_dimensions=runtime(valid_output_dimensions),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_eltwise_binary_reuse_dest_quasar(
    perf_report,
    formats,
    mathop,
    reuse_dest_type,
    math_fidelity,
    dest_sync,
    tile_dimensions,
    input_dimensions,
    output_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_eltwise_binary_reuse_dest(
        formats,
        mathop,
        reuse_dest_type,
        math_fidelity,
        dest_sync,
        tile_dimensions,
        input_dimensions,
        output_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# The 32-bit Dest slice of the sweep (test_eltwise_binary_reuse_dest_wide_dest_quasar), the only
# place Float32 -> Float32 runs through reuse_dest; the 16-bit sweep above cannot time it.
@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    formats=REUSE_DEST_WIDE_DEST_FORMATS,
    mathop=REUSE_DEST_MATH_OPS,
    math_fidelity=wide_dest_math_fidelities,
    # DEST_TO_SRCA is left out for now: with the semaphore Dest hand-over its L1_TO_L1 run stops on the perf
    # simulator once pack clears a Dest half for the second time (main's own
    # test_eltwise_binary_reuse_dest_run_twice_quasar Float32 HiFi2 DEST_TO_SRCA stops there too).
    # Add it back when that is fixed; the functional wide-Dest sweep still covers it.
    reuse_dest_type=[EltwiseBinaryReuseDestType.DEST_TO_SRCB],
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=True),
    dest_acc=[DestAccumulation.Yes],
    tile_dimensions=runtime(lambda: [BASELINE_TILE_DIMENSIONS]),
    input_dimensions=runtime(wide_dest_input_dimensions),
    output_dimensions=runtime(wide_dest_output_dimensions),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_eltwise_binary_reuse_dest_wide_dest_quasar(
    perf_report,
    formats,
    mathop,
    reuse_dest_type,
    math_fidelity,
    dest_sync,
    dest_acc,
    tile_dimensions,
    input_dimensions,
    output_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_eltwise_binary_reuse_dest(
        formats,
        mathop,
        reuse_dest_type,
        math_fidelity,
        dest_sync,
        tile_dimensions,
        input_dimensions,
        output_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        dest_acc=dest_acc,
    )
