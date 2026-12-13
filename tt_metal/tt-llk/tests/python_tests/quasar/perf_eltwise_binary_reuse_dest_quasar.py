# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.constraints import REUSE_DEST_MATH_OPS, get_valid_math_fidelities
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
    EltwiseBinaryReuseDestType,
)
from helpers.param_config import (
    parametrize,
    quasar_dest_sync_modes,
    runtime,
    select_perf_tile_sizes,
)
from quasar.test_eltwise_binary_reuse_dest_quasar import (
    REUSE_DEST_FORMATS,
    reuse_dest_input_dimensions,
    reuse_dest_tile_dimensions,
)
from quasar.test_eltwise_binary_reuse_dest_quasar import (
    test_eltwise_binary_reuse_dest_quasar as run_eltwise_binary_reuse_dest,
)
from quasar.test_eltwise_binary_reuse_dest_quasar import (
    valid_output_dimensions,
)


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
    # One tile size per MOP class, out of the shapes the functional sweep runs for this config.
    tile_dimensions=runtime(
        lambda formats, math_fidelity, dest_sync: select_perf_tile_sizes(
            reuse_dest_tile_dimensions(formats, math_fidelity, dest_sync)
        )
    ),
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
