# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import blackhole_only
from helpers.custom_mm_utils import face_walk_operands
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import (
    CustomMmDestLayout,
    DestAccumulation,
    DestSync,
    MathFidelity,
)
from helpers.param_config import input_output_formats, parametrize
from helpers.perf.blaze import PERF_MEASUREMENT_AXES
from helpers.test_variant_parameters import CUSTOM_MM_CALLS
from test_custom_mm import (
    COMPACT_CT_DIMS_16BIT,
    COMPACT_CT_DIMS_32BIT,
    COMPACT_SYNC_FULL_CT_DIMS,
    COMPACT_WIDE_BFP_CASES,
    CT_DIMS_16BIT,
    CT_DIMS_32BIT,
    FACE_WALK_CASES,
    KT_DIMS,
    LONG_K_CASES,
    MULTI_CALL_CASES,
    N16,
    N16_BFP_LONG_K_CASES,
    N16_COMPACT_KT,
    N16_CT_DIMS_16BIT,
    NARROW_PACK_SRC_FORMATS,
    ODD_K_CASES,
    SPLIT_ACC_LAYOUTS,
    SUPPORTED_M,
    _run_compact_against_default,
    _run_custom_mm,
)


def _perf_kwargs(perf_report, run_types, loop_factor, is_perf):
    return dict(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    M=list(SUPPORTED_M),
    kt=KT_DIMS,
    ct=CT_DIMS_16BIT,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float32], same=True),
    M=list(SUPPORTED_M),
    kt=KT_DIMS,
    ct=CT_DIMS_32BIT,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_fp32_dest(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.Yes,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=NARROW_PACK_SRC_FORMATS,
    M=[1, 8],
    kt=KT_DIMS,
    ct=[1, 4, 7],
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_fp32_dest_narrow_pack_src(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.Yes,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    layout=SPLIT_ACC_LAYOUTS,
    M=[1, 8],
    kt=[1, 2, 9],
    ct=[1, 3, 7],
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_split_acc(
    perf_report, formats, layout, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        layout=layout,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(layout=SPLIT_ACC_LAYOUTS, ct=[1, 2], **PERF_MEASUREMENT_AXES)
def test_perf_custom_mm_split_acc_multi_call(
    perf_report, layout, ct, run_types, loop_factor, is_perf
):
    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    _run_custom_mm(
        8,
        8,
        ct,
        formats,
        DestAccumulation.No,
        CUSTOM_MM_CALLS(num_calls=4),
        layout=layout,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.parametrize("M,kt,ct,formats,read_transposed", FACE_WALK_CASES)
@parametrize(**PERF_MEASUREMENT_AXES)
def test_perf_custom_mm_face_walk(
    perf_report, formats, M, kt, ct, read_transposed, run_types, loop_factor, is_perf
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        operands=face_walk_operands(M, kt, ct),
        read_transposed=read_transposed,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.parametrize("M,kt,ct,formats", LONG_K_CASES)
@parametrize(**PERF_MEASUREMENT_AXES)
def test_perf_custom_mm_long_k(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.parametrize("M,kt,ct,formats", ODD_K_CASES)
@parametrize(**PERF_MEASUREMENT_AXES)
def test_perf_custom_mm_odd_k(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    M=[1, 8],
    kt=[1, 3],
    ct=COMPACT_CT_DIMS_16BIT,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_compact(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_compact_against_default(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float32], same=True),
    M=[1, 8],
    kt=[2],
    ct=COMPACT_CT_DIMS_32BIT,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_compact_fp32_dest(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_compact_against_default(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.Yes,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=NARROW_PACK_SRC_FORMATS,
    M=[1, 8],
    kt=[2],
    ct=COMPACT_CT_DIMS_32BIT,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_compact_fp32_dest_narrow_pack_src(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_compact_against_default(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.Yes,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    M=[1, 8],
    kt=[2],
    ct=COMPACT_SYNC_FULL_CT_DIMS,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_compact_sync_full(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_compact_against_default(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        dest_sync=DestSync.Full,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.parametrize("M,kt,ct,formats", COMPACT_WIDE_BFP_CASES)
@parametrize(**PERF_MEASUREMENT_AXES)
def test_perf_custom_mm_compact_wide_bfp(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_compact_against_default(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.parametrize(
    "M,kt,ct,num_calls,in1_format",
    [pytest.param(*case[1:], id=case[0]) for case in MULTI_CALL_CASES],
)
@parametrize(**PERF_MEASUREMENT_AXES)
def test_perf_custom_mm_multi_call(
    perf_report, M, kt, ct, num_calls, in1_format, run_types, loop_factor, is_perf
):
    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b, in1_format)
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        CUSTOM_MM_CALLS(num_calls=num_calls),
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    M=list(SUPPORTED_M),
    kt=[1, 2],
    ct=N16_CT_DIMS_16BIT,
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_n16(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        tile_c=N16,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float32], same=True),
    M=[1, 8],
    kt=KT_DIMS,
    ct=[1, 7],
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_n16_fp32_dest(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.Yes,
        tile_c=N16,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    layout=[CustomMmDestLayout.Default] + SPLIT_ACC_LAYOUTS,
    M=[1, 8],
    kt=[1, 9],
    ct=[1, 7],
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_n16_layouts(
    perf_report, formats, layout, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        layout=layout,
        tile_c=N16,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    layout=SPLIT_ACC_LAYOUTS,
    ct=[1, 2],
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_n16_split_acc_multi_call(
    perf_report, layout, ct, run_types, loop_factor, is_perf
):
    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    _run_custom_mm(
        8,
        8,
        ct,
        formats,
        DestAccumulation.No,
        CUSTOM_MM_CALLS(num_calls=4),
        layout=layout,
        tile_c=N16,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    M=[1, 8],
    ct=[1, 25, 32],
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_n16_compact(
    perf_report, formats, M, ct, run_types, loop_factor, is_perf
):
    _run_compact_against_default(
        M,
        N16_COMPACT_KT,
        ct,
        formats,
        DestAccumulation.No,
        tile_c=N16,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@pytest.mark.parametrize("M,kt,ct,formats", N16_BFP_LONG_K_CASES)
@parametrize(**PERF_MEASUREMENT_AXES)
def test_perf_custom_mm_n16_bfp_long_k(
    perf_report, formats, M, kt, ct, run_types, loop_factor, is_perf
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        tile_c=N16,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    tile_c=[32, N16],
    layout=[CustomMmDestLayout.Default, CustomMmDestLayout.DefaultSplitAcc],
    M=[1, 8],
    kt=[1, 2],
    ct=[1, 3, 7],
    **PERF_MEASUREMENT_AXES,
)
def test_perf_custom_mm_transpose(
    perf_report,
    formats,
    tile_c,
    layout,
    M,
    kt,
    ct,
    run_types,
    loop_factor,
    is_perf,
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        layout=layout,
        tile_c=tile_c,
        transpose=True,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


# HiFi2 production shapes from Blaze's Matmul, each with its LoFi twin (same shape, same layout), so the cost of the
# second fidelity phase reads directly off the pair. Blaze runs HiFi2 through its own copy of this path today
# (blaze/kernels/custom_mm_hifi2.hpp); these cells measure this LLK's HiFi2 path at the same shapes:
#   kda: Kimi K3 KDA q/k/v projection, K = 7168 (kt 224), 64 columns per core (ct 2), Bfp8_b weights, fp32 DEST,
#        DefaultSplitAcc layout (as Blaze op.hpp runs it), 1 and 8 token rows;
#   lmh: LM head, 160 columns per core (ct 5), Bfp8_b weights, bf16 DEST, DenseSplitAcc with the HiFi2 phase-1 DEST
#        scratch rows (hifi2_dest_scratch, as custom_mm_test.cpp opts in), 1 and 8 token rows; kt 112 (half of
#        K = 7168) keeps the 5 x kt weight tiles within the harness L1, and the per-k-tile cost is the same.
HIFI2_PERF_CASES = [
    pytest.param(
        M,
        kt,
        ct,
        InputOutputFormat(DataFormat.Float16_b, out_format, DataFormat.Bfp8_b),
        dest_acc,
        fidelity,
        layout,
        id=f"{name}-m{M}-k{kt}-ct{ct}-{fidelity.name}-{layout.name}",
    )
    for name, M, kt, ct, out_format, dest_acc, layout in (
        (
            "kda",
            1,
            224,
            2,
            DataFormat.Float32,
            DestAccumulation.Yes,
            CustomMmDestLayout.DefaultSplitAcc,
        ),
        (
            "kda",
            8,
            224,
            2,
            DataFormat.Float32,
            DestAccumulation.Yes,
            CustomMmDestLayout.DefaultSplitAcc,
        ),
        (
            "lmh",
            8,
            112,
            5,
            DataFormat.Float16_b,
            DestAccumulation.No,
            CustomMmDestLayout.DenseSplitAcc,
        ),
        (
            "lmh",
            1,
            112,
            5,
            DataFormat.Float16_b,
            DestAccumulation.No,
            CustomMmDestLayout.DenseSplitAcc,
        ),
    )
    for fidelity in (MathFidelity.LoFi, MathFidelity.HiFi2)
]


@pytest.mark.perf
@blackhole_only
@pytest.mark.parametrize(
    "M,kt,ct,formats,dest_acc,math_fidelity,layout", HIFI2_PERF_CASES
)
@parametrize(**PERF_MEASUREMENT_AXES)
def test_perf_custom_mm_hifi2(
    perf_report,
    M,
    kt,
    ct,
    formats,
    dest_acc,
    math_fidelity,
    layout,
    run_types,
    loop_factor,
    is_perf,
):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        dest_acc,
        layout=layout,
        math_fidelity=math_fidelity,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )
