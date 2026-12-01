# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import quasar.test_eltwise_binary_sfpu_quasar as _func
from helpers.format_config import DataFormat
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
    ApproximationMode,
    MathOperation,
)
from helpers.param_config import (
    generate_quasar_sfpu_format_variants,
    input_output_formats,
    parametrize,
    quasar_sfpu_dest_acc_modes,
    unique_quasar_sfpu_formats,
)

_PERF_AXES = dict(
    run_types=PERF_RUN_TYPES_QUASAR,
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


# The functional sweep keeps one route per Dest and pack-source format, so Float16_b with a
# 32-bit Dest and the Float16_b/Float32 mixes are folded into the Float32 rows. WH/BH time
# those (FPU route) rows, so the perf sweeps keep every valid route.
_FLOAT_PERF_VARIANTS = generate_quasar_sfpu_format_variants(
    MathOperation.SfpuElwadd,
    input_output_formats([DataFormat.Float16_b, DataFormat.Float32]),
    full_format_route_sweep=True,
)
_FLOAT_PERF_SWEEP_AXES = {
    "formats": unique_quasar_sfpu_formats(_FLOAT_PERF_VARIANTS),
    "dest_acc": lambda formats: quasar_sfpu_dest_acc_modes(
        _FLOAT_PERF_VARIANTS, formats
    ),
}

_FLOAT_PERF_SWEEP = {
    **_func.FLOAT_SWEEP,
    **_FLOAT_PERF_SWEEP_AXES,
    "approx_mode": _perf_approx_modes,
}


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **_func.INT_SWEEP,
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
    mathop,
    approx_mode,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_float_quasar(
        formats,
        dest_acc,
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
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_bf16_rne_quasar(
        mathop,
        _func.DEFAULT_SFPU_BINARY_TILE_INDICES,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


_BCAST_PERF_SWEEP = {
    **_func.BCAST_SWEEP,
    **_FLOAT_PERF_SWEEP_AXES,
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
    mathop,
    broadcast_type,
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_bcast_quasar(
        formats,
        dest_acc,
        mathop,
        broadcast_type,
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
    run_types,
    loop_factor,
    is_perf,
):
    _func.test_eltwise_binary_sfpu_max_min_float_quasar(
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
    **_func.QUANT_SWEEP,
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
