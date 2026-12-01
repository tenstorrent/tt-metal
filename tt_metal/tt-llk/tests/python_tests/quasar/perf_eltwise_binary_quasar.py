# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.constraints import (
    get_perf_math_operations,
    get_valid_math_fidelities,
)
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
    DestAccumulation,
)
from helpers.param_config import (
    generate_perf_input_dimensions,
    parametrize,
    quasar_dest_sync_modes,
    runtime,
)
from helpers.tile_shape import construct_tile_shape
from quasar.test_eltwise_binary_quasar import (
    ELTWISE_FORMATS,
    eltwise_binary_dest_acc,
    eltwise_binary_direct_indexing,
    eltwise_binary_tile_dimensions,
)
from quasar.test_eltwise_binary_quasar import test_eltwise_binary as run_eltwise_binary
from quasar.test_eltwise_binary_quasar import (
    valid_acc_to_dest,
)

# WH/BH time these too. Mixed Float16_b/Float32 pairs and Float16_b with a 32-bit Dest
# exist in the perf sweep only; the functional sweep keeps its smaller set.
_FLOAT16_B_PAIR = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
_PERF_MIXED_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
]
PERF_ELTWISE_FORMATS = ELTWISE_FORMATS + _PERF_MIXED_FORMATS


def perf_eltwise_binary_dest_acc(formats):
    if formats in _PERF_MIXED_FORMATS:
        return [DestAccumulation.Yes]
    if formats == _FLOAT16_B_PAIR:
        return [DestAccumulation.No, DestAccumulation.Yes]
    return eltwise_binary_dest_acc(formats)


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    formats=PERF_ELTWISE_FORMATS,
    mathop=get_perf_math_operations,
    math_fidelity=lambda formats, mathop: get_valid_math_fidelities(formats, mathop),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=True),
    dest_acc=perf_eltwise_binary_dest_acc,
    enable_direct_indexing=lambda formats, mathop, math_fidelity, dest_sync: eltwise_binary_direct_indexing(
        formats,
        mathop,
        math_fidelity,
        dest_sync,
        is_perf=True,
    ),
    tile_dimensions=runtime(
        lambda formats, mathop, math_fidelity, dest_sync, enable_direct_indexing: eltwise_binary_tile_dimensions(
            formats,
            mathop,
            math_fidelity,
            dest_sync,
            enable_direct_indexing,
            is_perf=True,
        )
    ),
    input_dimensions=lambda dest_acc, dest_sync, tile_dimensions: generate_perf_input_dimensions(
        dest_acc,
        dest_sync,
        construct_tile_shape(tile_dimensions),
        use_largest_fallback=True,
    ),
    acc_to_dest=valid_acc_to_dest,
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_eltwise_binary_quasar(
    perf_report,
    formats,
    mathop,
    math_fidelity,
    dest_sync,
    dest_acc,
    input_dimensions,
    acc_to_dest,
    tile_dimensions,
    enable_direct_indexing,
    run_types,
    loop_factor,
    is_perf,
):
    run_eltwise_binary(
        formats,
        mathop,
        math_fidelity,
        dest_sync,
        dest_acc,
        input_dimensions,
        acc_to_dest,
        tile_dimensions,
        enable_direct_indexing,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
