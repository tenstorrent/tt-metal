# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import quasar.test_eltwise_binary_sfpu_quasar as _func
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR_4_TRISC,
    ApproximationMode,
    MathOperation,
)
from helpers.param_config import parametrize, select_perf_tile_sizes

_PERF_AXES = dict(
    run_types=PERF_RUN_TYPES_QUASAR_4_TRISC,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)


def _perf_kwargs(perf_report, run_types, loop_factor, is_perf):
    return dict(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )


def _perf_approx_modes(mathop):
    # Functional sweeps DIV Yes/No. Perf pins No, matching BH/WH, and keeps the
    # atan2 Yes/No pair because that kernel reads APPROX_MODE.
    if mathop == MathOperation.SfpuAtan2:
        return [ApproximationMode.No, ApproximationMode.Yes]
    return [ApproximationMode.No]


def _perf_int_sign_magnitude(mathop):
    # Quasar add_int_tile and mul_int_tile pass SIGN_MAGNITUDE_FORMAT=true.
    return [mathop in (MathOperation.SfpuElwadd, MathOperation.SfpuMulInt32)]


_INT_PERF_SWEEP = {
    **_func.INT_SWEEP,
    "sign_magnitude": _perf_int_sign_magnitude,
}

# The quantization tile calls leave SIGN_MAGNITUDE_FORMAT false.
_QUANT_PERF_SWEEP = {
    **_func.QUANT_SWEEP,
    "sign_magnitude": [False],
}

_FLOAT_PERF_SWEEP = {
    **_func.FLOAT_SWEEP,
    "approx_mode": _perf_approx_modes,
}


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_INT_PERF_SWEEP,
    approx_mode=[ApproximationMode.No],
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_int_quasar(
    perf_report,
    formats,
    dest_acc,
    mathop,
    sign_magnitude,
    approx_mode,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_int_quasar(
        formats,
        dest_acc,
        mathop,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        sign_magnitude=sign_magnitude,
        approx_mode=approx_mode,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_FLOAT_PERF_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_float_quasar(
    perf_report,
    formats,
    dest_acc,
    unpack_to_dest,
    mathop,
    approx_mode,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_float_quasar(
        formats,
        dest_acc,
        unpack_to_dest,
        mathop,
        approx_mode,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_func.BF16_RNE_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_bf16_rne_quasar(
    perf_report,
    mathop,
    unpack_to_dest,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_bf16_rne_quasar(
        mathop,
        unpack_to_dest,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


# These ids time calculate_sfpu_binary, the functor add_binary_tile and mul_binary_tile call, at the narrow tile's
# Dest stride under VectorMode None (one SFPU face). add_binary_tile and mul_binary_tile take no tile shape, so on a
# narrow tile they use the 32x32 stride and default to RC (four faces): the cost the 32x32 ids measure.
_TILE_SIZE_PERF_SWEEP = {
    **_func.TILE_SIZE_SWEEP,
    "tile_dimensions": select_perf_tile_sizes(_func.TILE_SIZE_SWEEP["tile_dimensions"]),
}


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_TILE_SIZE_PERF_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_tile_sizes_quasar(
    perf_report,
    formats,
    dest_acc,
    mathop,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_tile_sizes_quasar(
        formats,
        dest_acc,
        mathop,
        tile_dimensions,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


_BCAST_PERF_SWEEP = {
    **_func.BCAST_SWEEP,
}


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_BCAST_PERF_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_bcast_quasar(
    perf_report,
    formats,
    dest_acc,
    unpack_to_dest,
    mathop,
    sfpu_bcast_dim,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_bcast_quasar(
        formats,
        dest_acc,
        unpack_to_dest,
        mathop,
        sfpu_bcast_dim,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    data_format=_func.ADD_TOP_ROW_FORMATS,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_add_top_row_quasar(
    perf_report,
    data_format,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_add_top_row_quasar(
        data_format,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_func.MAX_MIN_FLOAT_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_max_min_float_quasar(
    perf_report,
    formats,
    dest_acc,
    mathop,
    input_dimensions,
    unpack_to_dest,
    vector_mode,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_max_min_float_quasar(
        formats,
        dest_acc,
        mathop,
        input_dimensions,
        unpack_to_dest,
        vector_mode,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_func.MAX_MIN_INT32_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_max_min_int32_quasar(
    perf_report,
    formats,
    dest_acc,
    mathop,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_max_min_int32_quasar(
        formats,
        dest_acc,
        mathop,
        input_dimensions,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_QUANT_PERF_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_quant_quasar(
    perf_report,
    mathop,
    sign_magnitude,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_quant_quasar(
        mathop,
        sign_magnitude,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_func.FLOAT_VARIANT_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_fmod_quasar(
    perf_report,
    formats,
    dest_acc,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_fmod_quasar(
        formats,
        dest_acc,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_func.FLOAT_VARIANT_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_logsigmoid_quasar(
    perf_report,
    formats,
    dest_acc,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_logsigmoid_quasar(
        formats,
        dest_acc,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_func.MASK_SWEEP,
    **_PERF_AXES,
)
def test_perf_eltwise_binary_sfpu_mask_quasar(
    perf_report,
    formats,
    dest_acc,
    mathop,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_mask_quasar(
        formats,
        dest_acc,
        mathop,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )
