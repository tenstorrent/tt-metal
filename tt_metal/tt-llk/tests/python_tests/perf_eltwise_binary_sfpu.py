# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import test_eltwise_binary_sfpu as _func
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.constraints import distinct_dest_accumulation_modes
from helpers.format_config import DataFormat
from helpers.llk_params import (
    DEST_ACC_MODES,
    PERF_LOOP_FACTOR_QUASAR,
    ApproximationMode,
)
from helpers.llk_params import BroadcastType as LlkBroadcastType
from helpers.llk_params import (
    DestAccumulation,
    DstRoundingMode,
    MathOperation,
)
from helpers.param_config import input_output_formats, parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES

_PERF_AXES = dict(
    run_types=[ALL_PERF_RUN_TYPES],
    # The Quasar twin's loop factor, so the two architectures time the same repetition count.
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    iterations=[32],
    approx_mode=[ApproximationMode.No],
    is_perf=[True],
)

_ATAN2_PERF_AXES = {
    **_PERF_AXES,
    "approx_mode": [ApproximationMode.Yes, ApproximationMode.No],
}


def _distinct_dest_acc(sweep):
    """Drop dest_acc modes that TestConfig promotes onto the same kernel.

    Outlier format combos record dest_acc=Yes for a requested No, so a [No, Yes]
    sweep would publish two rows with one measurement. Functional tests still
    ask for both; only the perf copy narrows the axis.
    """
    if sweep.get("dest_acc") != DEST_ACC_MODES:
        return sweep
    return {
        **sweep,
        "dest_acc": lambda formats: distinct_dest_accumulation_modes(
            formats, list(DEST_ACC_MODES)
        ),
    }


def _perf_kwargs(perf_report, run_types, loop_factor, iterations, approx_mode, is_perf):
    return dict(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        iterations=iterations,
        approx_mode=approx_mode,
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.FLOAT_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_float(
    perf_report,
    formats,
    dest_acc,
    mathop,
    broadcast_type,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_float(
        formats,
        dest_acc,
        mathop,
        broadcast_type,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


# NearestEven only. Default is already the float sweep, and a second Default row duplicates its key.
_BF16_RNE_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    broadcast_type=[LlkBroadcastType.None_],
    mathop=[
        MathOperation.SfpuElwadd,
        MathOperation.SfpuElwsub,
        MathOperation.SfpuElwrsub,
    ],
    dest_acc=[DestAccumulation.No],
    dst_rounding=[DstRoundingMode.NearestEven],
)


@pytest.mark.perf
@parametrize(
    **_BF16_RNE_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_bf16_rne(
    perf_report,
    formats,
    dest_acc,
    mathop,
    broadcast_type,
    dst_rounding,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_float(
        formats,
        dest_acc,
        mathop,
        broadcast_type,
        dst_rounding_mode=dst_rounding,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.FLOAT_SHALLOW_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_float_shallow(
    perf_report,
    formats,
    dest_acc,
    mathop,
    broadcast_type,
    input_dimensions,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_float_shallow(
        formats,
        dest_acc,
        mathop,
        broadcast_type,
        input_dimensions,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_func.MIXED_FORMAT_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_mixed_format(
    perf_report,
    formats,
    mathop,
    dest_acc,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_mixed_format(
        formats,
        mathop,
        dest_acc,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.DIV_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_div(
    perf_report,
    formats,
    dest_acc,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_div(
        formats,
        dest_acc,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.FLOAT_EXTENDED_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_float_extended(
    perf_report,
    formats,
    dest_acc,
    mathop,
    vector_mode,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_float_extended(
        formats,
        dest_acc,
        mathop,
        vector_mode,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.MASK_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_mask(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_mask(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.ATAN2_SWEEP),
    **_ATAN2_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_atan2(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_atan2(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.EQ_NE_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_eq_ne(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_eq_ne(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.FLOAT_COMPARISON_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_float_comparison(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_float_comparison(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.ISCLOSE_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_isclose(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_isclose(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.LOGSIGMOID_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_logsigmoid(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_logsigmoid(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@skip_for_quasar
@skip_for_wormhole
@parametrize(
    **_distinct_dest_acc(_func.GEGLU_TANH_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_geglu_tanh(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_geglu_tanh(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@skip_for_quasar
@skip_for_wormhole
@parametrize(
    **_distinct_dest_acc(_func.SILU_GLU_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_silu_glu(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_silu_glu(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@skip_for_quasar
@skip_for_wormhole
@parametrize(
    **_func.FUSED_GLU_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_fused_glu(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_fused_glu(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@skip_for_quasar
@skip_for_wormhole
@parametrize(
    **_func.MOE_GATE_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_moe_gate(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_moe_gate(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_func.INT_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_int(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_int(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_func.BITWISE_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_bitwise(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_bitwise(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_func.INT_UNIFORM_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_int_uniform(
    perf_report,
    mathop,
    dest_acc,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_int_uniform(
        mathop,
        dest_acc,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_func.RSUB_INT32_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_rsub_int32(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_rsub_int32(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_func.EQ_NE_INT_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_eq_ne_int(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_eq_ne_int(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.ADD_TOP_ROW_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_add_top_row(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_add_top_row(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.BCAST_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_bcast(
    perf_report,
    formats,
    sfpu_bcast_dim,
    mathop,
    dest_acc,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_bcast(
        formats,
        sfpu_bcast_dim,
        mathop,
        dest_acc,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_func.NORMALIZE_BCAST_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_normalize_bcast(
    perf_report,
    formats,
    sfpu_bcast_normalize,
    mathop,
    dest_acc,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_normalize_bcast(
        formats,
        sfpu_bcast_normalize,
        mathop,
        dest_acc,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_func.QUANT_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_quant(
    perf_report,
    mathop,
    sign_magnitude,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_quant(
        mathop,
        sign_magnitude,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_func.QUANT_BYTE_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_quant_byte(
    perf_report,
    mathop,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_quant_byte(
        mathop,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.DIV_SHALLOW_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_div_shallow(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_div_shallow(
        formats,
        dest_acc,
        input_dimensions,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.ATAN2_SHALLOW_SWEEP),
    **_ATAN2_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_atan2_shallow(
    perf_report,
    formats,
    dest_acc,
    mathop,
    input_dimensions,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_atan2_shallow(
        formats,
        dest_acc,
        mathop,
        input_dimensions,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_distinct_dest_acc(_func.MAX_MIN_SHALLOW_SWEEP),
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_max_min_shallow(
    perf_report,
    formats,
    dest_acc,
    mathop,
    input_dimensions,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_max_min_shallow(
        formats,
        dest_acc,
        mathop,
        input_dimensions,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )


@pytest.mark.perf
@parametrize(
    **_func.INT_SHALLOW_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_int_shallow(
    perf_report,
    formats,
    dest_acc,
    mathop,
    input_dimensions,
    run_types,
    loop_factor,
    iterations,
    approx_mode,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_int_shallow(
        formats,
        dest_acc,
        mathop,
        input_dimensions,
        **_perf_kwargs(
            perf_report, run_types, loop_factor, iterations, approx_mode, is_perf
        ),
    )
