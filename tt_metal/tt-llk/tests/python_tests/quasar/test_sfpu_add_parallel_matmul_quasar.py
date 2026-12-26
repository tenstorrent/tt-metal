# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Parallel FPU matmul + isolated SrcS SFPU add on Quasar.

TRISC0-2: matmul A×B -> buffer_C (Dest, PACK0).
TRISC3: UNP_S x2 -> SrcS -> add -> PACK1 -> buffer_Res.
Both outputs verified after a single configuration.run().
"""

import os

import pytest
import torch
from helpers.data_format_inference import data_formats
from helpers.format_config import DataFormat, FormatConfig
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    Add,
    MatmulLayout,
    MatmulSpec,
    SfpuSpec,
    get_golden,
)
from helpers.golden_generators import (
    TILE_DIM,
    MatmulGolden,
    get_golden_generator,
    quantize_mx_tensor_chunked,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    MathOperation,
    PerfRunType,
    SfpuImpl,
    Transpose,
    format_dict,
)
from helpers.matmul_sweep import generate_tile_dims
from helpers.param_config import (
    flat_axes,
    generate_parallel_matmul_dest_depth_profiles,
    generate_quasar_srcs_format_dest_acc_combinations,
    input_output_formats,
    max_dest_tiles,
    parametrize,
    quasar_mx_smoke,
    runtime,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    StimuliSpec,
    apply_log_uniform_magnitudes,
    compute_safe_input_magnitude_range,
    format_elem_max,
    generate_stimuli,
)
from helpers.test_config import TestConfig, skip_if_direct_golden_unsupported
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    ENABLE_2X_FORMAT,
    ENABLE_DIRECT_INDEXING,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATH_OP,
    NUM_FACES,
    OVERLAPPED_WORKLOAD,
    SFPU_IMPL,
    SRCS_FORCED_AHEAD_NOPS,
    SRCS_TTI_THREE_PAIRS,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
)
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import passed_test
from quasar.test_matmul_quasar import (
    heavyweight_golden_applies,
    matmul_transpose_modes,
    transpose_matmul_b_golden,
)

# (add_input_dimensions, input_A_dimensions, input_B_dimensions)
DIMENSION_PROFILES = (
    ([32, 32], [32, 32], [32, 32]),
    ([32, 256], [64, 128], [128, 128]),
)
# Perf uses the multi-tile profile (rt=2, ct=4, kt=4); one tile is too short to time.
PERF_DIMENSION_PROFILE = DIMENSION_PROFILES[1]


# Caps each add operand at 45% of format max so |a|+|b| stays <= 90% with rounding headroom.
ADD_RANGE_SAFETY_FACTOR = 0.45

SFPU_ADD_FORMATS = input_output_formats(
    [
        DataFormat.Float16,
        DataFormat.Float16_b,
        DataFormat.Float32,
    ]
    # The MX pair is on the input side: these operands reach the SFPU through UNP_S
    # into SrcS, a decode port the unpack test (UnpA/UnpB) does not cover.
) + quasar_mx_smoke(DataFormat.MxFp8P, DataFormat.Float16_b)


def _matmul_output_fits_dest(
    input_A_dimensions: list[int],
    input_B_dimensions: list[int],
    dest_acc: DestAccumulation,
    dest_sync: DestSync,
) -> bool:
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))
    max_tiles = max_dest_tiles(dest_acc, dest_sync)
    return matmul_dims.output_tile_cnt <= max_tiles


def parallel_matmul_transpose_modes(is_dest_depth_profile: bool) -> list[Transpose]:
    # Face transpose is a B-unpack property, independent of how many Dest sections the
    # output spans, so the dest-depth profiles keep it off.
    if is_dest_depth_profile:
        return [Transpose.No]
    return matmul_transpose_modes(MathFidelity.LoFi, register_format_hint=None)


def generate_parallel_matmul_add_combinations(
    formats_list: list[FormatConfig], *, is_perf: bool = False
):
    combinations = []
    for fmt, dest_acc in generate_quasar_srcs_format_dest_acc_combinations(
        formats_list
    ):
        dest_sync_modes = (DestSync.Half, DestSync.Full)
        dimension_profiles = (
            (PERF_DIMENSION_PROFILE,) if is_perf else DIMENSION_PROFILES
        )
        for dest_sync in dest_sync_modes:
            profiles = [
                profile
                for profile in dimension_profiles
                if _matmul_output_fits_dest(profile[1], profile[2], dest_acc, dest_sync)
            ]
            dest_depth_profiles = (
                []
                if is_perf
                else generate_parallel_matmul_dest_depth_profiles(dest_acc, dest_sync)
            )
            for profile in profiles + dest_depth_profiles:
                add_input_dimensions, input_A_dimensions, input_B_dimensions = profile
                for transpose in parallel_matmul_transpose_modes(
                    profile in dest_depth_profiles
                ):
                    combinations.append(
                        (
                            fmt,
                            dest_acc,
                            dest_sync,
                            runtime(add_input_dimensions),
                            runtime(input_A_dimensions),
                            runtime(input_B_dimensions),
                            transpose,
                        )
                    )
    return combinations


# Column names of the tuples ``generate_parallel_matmul_add_combinations`` returns.
PARALLEL_MATMUL_ADD_FLAT_NAMES = (
    "formats",
    "dest_acc",
    "dest_sync",
    "add_input_dimensions",
    "input_A_dimensions",
    "input_B_dimensions",
    "unpack_transpose_faces",
)
PARALLEL_MATMUL_ADD_COMBINATIONS = generate_parallel_matmul_add_combinations(
    SFPU_ADD_FORMATS
)


def _add_golden(src_add_in0, src_add_in1, formats, dest_acc):
    """in0 + in1, as SrcS adds each slice, from the heavyweight golden."""
    return get_golden(SfpuSpec(Add(), unpack_to_srcs=True), QUASAR).run(
        [src_add_in0, src_add_in1],
        formats.input_format,
        formats.output_format,
        dest_acc=dest_acc,
    )


def parallel_matmul_golden(
    formats, dest_acc, transpose, operand_A, operand_B, matmul_dims
):
    """The packed matmul tiles. The heavyweight golden covers what it covers in
    test_matmul_quasar.py, and the rest (MX inputs, a B face transpose) still falls back
    to MatmulGolden there, as it does here."""
    src_A, tilized_A, input_A_dimensions = operand_A
    src_B, tilized_B, input_B_dimensions, tile_cnt_B = operand_B
    formats_config = data_formats(
        input_format=formats.input_format,
        input_format_B=formats.input_format,
        output_format=formats.output_format,
        is_fp32_dest_acc_en=dest_acc,
        num_iterations=1,
        unpacking_to_dest=False,
        unpacking_to_srcs=True,
    )[0]
    if heavyweight_golden_applies(
        formats=formats,
        transpose=transpose,
        input_A_tile_dimensions=(TILE_DIM, TILE_DIM),
        input_B_tile_dimensions=(TILE_DIM, TILE_DIM),
    ):
        operand_formats = [formats.input_format, formats.input_format]
        return get_golden(MatmulSpec(MathFidelity.LoFi), QUASAR).run(
            [tilized_A.flatten(), tilized_B.flatten()],
            operand_formats,
            formats.output_format,
            layout=MatmulLayout(
                rt_dim=matmul_dims.rt_dim,
                ct_dim=matmul_dims.ct_dim,
                kt_dim=matmul_dims.kt_dim,
            ),
            dest_acc=dest_acc == DestAccumulation.Yes,
            # A Float32 input does not name its own register family, so a 16-bit Dest
            # needs the format the harness configured.
            dest_format=(
                None
                if dest_acc == DestAccumulation.Yes
                else formats_config.unpack_A_dst
            ),
        )

    src_A_golden = src_A
    src_B_golden = src_B
    if formats.input_format.is_mx_format():
        tilized_A_golden = quantize_mx_tensor_chunked(
            tilized_A.flatten().to(torch.bfloat16), formats.input_format
        ).reshape(tilized_A.shape)
        tilized_B_golden = quantize_mx_tensor_chunked(
            tilized_B.flatten().to(torch.bfloat16), formats.input_format
        ).reshape(tilized_B.shape)
        src_A_golden = untilize_block(
            tilized_A_golden,
            stimuli_format=formats.input_format,
            dimensions=input_A_dimensions,
        )
        src_B_golden = untilize_block(
            tilized_B_golden,
            stimuli_format=formats.input_format,
            dimensions=input_B_dimensions,
        )
    if transpose == Transpose.Yes:
        src_B_golden = transpose_matmul_b_golden(
            src_B_golden, formats.input_format, tile_cnt_B, input_B_dimensions
        )
    return get_golden_generator(MatmulGolden)(
        src_A_golden,
        src_B_golden,
        formats.output_format,
        MathFidelity.LoFi,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
        math_format=formats_config.pack_src,
        dest_acc=dest_acc,
    )


def _repeated_run_combinations(format_filter):
    """Half-sync combinations of the formats ``format_filter`` keeps, with a 1-tile and an 8-tile add."""
    return [
        (
            fmt,
            dest_acc,
            DestSync.Half,
            runtime(add_input_dimensions),
            runtime([32, 32]),
            runtime([32, 32]),
            Transpose.No,
        )
        for fmt, dest_acc in generate_quasar_srcs_format_dest_acc_combinations(
            [fmt for fmt in SFPU_ADD_FORMATS if format_filter(fmt)]
        )
        for add_input_dimensions in ([32, 32], [32, 256])
    ]


# Back-to-back run() calls with no idle wait between them: the split read-bank release and the
# prologue (up to three slices) carry SrcS bank and L1 index state across calls. Float16_b and Float32 SrcS
# input cover the 16-bit and 32-bit slice layouts of the default add; the raw TTI add runs in the tti_three_pairs ids.
# Face transpose stays off (Transpose.No): these ids test the SrcS bank and L1 index state across runs, not the
# B-unpack transpose.
CONSECUTIVE_RUNS_COMBINATIONS = _repeated_run_combinations(
    lambda fmt: fmt.input_format in (DataFormat.Float16_b, DataFormat.Float32)
    and fmt.output_format == fmt.input_format
)

# The forced-ahead run adds the MxFp8P -> Float16_b pair, a timed case whose operands reach SrcS through a decode
# port the other formats do not use, so its L1 read meets the bank release at a different time.
FORCED_AHEAD_COMBINATIONS = _repeated_run_combinations(
    lambda fmt: (
        fmt.input_format in (DataFormat.Float16_b, DataFormat.Float32)
        and fmt.output_format == fmt.input_format
    )
    or (
        fmt.input_format == DataFormat.MxFp8P
        and fmt.output_format == DataFormat.Float16_b
    )
)


# 16-bit SrcS inputs, for the raw TTI add run with the three-pair unpack order.
TTI_THREE_PAIRS_COMBINATIONS = _repeated_run_combinations(
    lambda fmt: fmt.input_format
    in (DataFormat.Float16, DataFormat.Float16_b, DataFormat.MxFp8P)
    and (
        fmt.output_format == fmt.input_format
        or (
            fmt.input_format == DataFormat.MxFp8P
            and fmt.output_format == DataFormat.Float16_b
        )
    )
)


@pytest.mark.quasar
@parametrize(
    **flat_axes(PARALLEL_MATMUL_ADD_FLAT_NAMES, PARALLEL_MATMUL_ADD_COMBINATIONS),
)
def test_sfpu_add_parallel_matmul_quasar(
    formats,
    dest_acc,
    dest_sync,
    add_input_dimensions,
    input_A_dimensions,
    input_B_dimensions,
    unpack_transpose_faces,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
    extra_templates=(),
):
    matmul_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=matmul_spec,
        spec_B=matmul_spec,
        output_format=formats.output_format,
    )

    src_add_in0, tile_cnt_add, src_add_in1, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=add_input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=add_input_dimensions,
        output_format=formats.output_format,
    )

    min_magnitude, max_magnitude = compute_safe_input_magnitude_range(
        formats.input_format,
        formats.output_format,
        input_magnitude_cap=format_elem_max(formats.input_format)
        * ADD_RANGE_SAFETY_FACTOR,
        output_magnitude_cap=format_elem_max(formats.output_format)
        * ADD_RANGE_SAFETY_FACTOR,
    )
    src_add_in0 = apply_log_uniform_magnitudes(
        src_add_in0,
        min_magnitude=min_magnitude,
        max_magnitude=max_magnitude,
        cast_to_format=formats.input_format,
        alternate_sign_every_n=3,
    )
    src_add_in1 = apply_log_uniform_magnitudes(
        src_add_in1,
        min_magnitude=min_magnitude,
        max_magnitude=max_magnitude,
        cast_to_format=formats.input_format,
        alternate_sign_every_n=3,
    )

    tilized_A = tilize_block(
        src_A, dimensions=input_A_dimensions, stimuli_format=formats.input_format
    )
    tilized_B = tilize_block(
        src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
    )

    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))

    torch_format = format_dict[formats.output_format]

    num_faces = 4

    stimuli = StimuliConfig(
        tilized_A.flatten(),
        formats.input_format,
        tilized_B.flatten(),
        formats.input_format,
        formats.output_format,
        tile_count_A=tile_cnt_A,
        tile_count_B=tile_cnt_B,
        buffer_S=src_add_in0,
        stimuli_S_format=formats.input_format,
        tile_count_S=tile_cnt_add,
        buffer_T=src_add_in1,
        stimuli_T_format=formats.input_format,
        tile_count_T=tile_cnt_add,
        buffer_C=torch.zeros(matmul_dims.output_tile_cnt * 1024, dtype=torch_format),
        stimuli_C_format=formats.output_format,
        tile_count_C=matmul_dims.output_tile_cnt,
        tile_count_res=tile_cnt_add,
        num_faces=num_faces,
        srcs_layout_operands=frozenset({"S", "T", "Res"}),
    )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/sfpu_add_parallel_matmul_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_FIDELITY(MathFidelity.LoFi),
            ENABLE_2X_FORMAT(False),
            ENABLE_DIRECT_INDEXING(False),
            DEST_SYNC(dest_sync),
            UNPACK_TRANS_FACES(unpack_transpose_faces),
            MATH_OP(mathop=MathOperation.SfpuElwadd),
            OVERLAPPED_WORKLOAD(),
            # The float add runs the SFPLOADMACRO variant; the raw TTI add runs under DISABLE_SFPLOADMACRO.
            SFPU_IMPL(
                SfpuImpl.Tti
                if os.environ.get("TT_METAL_DISABLE_SFPLOADMACRO") == "1"
                else SfpuImpl.LoadMacro
            ),
        ]
        + list(extra_templates),
        "runtimes": [
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
            NUM_FACES(num_faces, num_faces, num_faces),
            TILE_COUNT(tile_cnt_add),
        ],
        "variant_stimuli": stimuli,
        "unpack_to_srcs": True,
        "dest_acc": dest_acc,
    }
    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )

    if is_perf:
        configuration.run(perf_report)
        return

    skip_if_direct_golden_unsupported("the heavyweight golden")
    outcome = configuration.run()
    golden_add = _add_golden(src_add_in0, src_add_in1, formats, dest_acc)
    golden_matmul = parallel_matmul_golden(
        formats,
        dest_acc,
        unpack_transpose_faces,
        (src_A, tilized_A, input_A_dimensions),
        (src_B, tilized_B, input_B_dimensions, tile_cnt_B),
        matmul_dims,
    )

    res_add = torch.tensor(outcome.result, dtype=torch_format)
    res_matmul = torch.tensor(
        stimuli.collect_buffer_c_results(TestConfig.TENSIX_LOCATION),
        dtype=torch_format,
    )

    assert len(res_add) == len(golden_add), "add"
    assert len(res_matmul) == len(golden_matmul), "matmul"
    assert passed_test(golden_add, res_add, formats.output_format), "add"
    assert passed_test(golden_matmul, res_matmul, formats.output_format), "matmul"


@pytest.mark.quasar
@parametrize(
    **flat_axes(PARALLEL_MATMUL_ADD_FLAT_NAMES, CONSECUTIVE_RUNS_COMBINATIONS),
)
def test_sfpu_add_parallel_matmul_quasar_consecutive_runs(
    formats,
    dest_acc,
    dest_sync,
    add_input_dimensions,
    input_A_dimensions,
    input_B_dimensions,
    unpack_transpose_faces,
):
    test_sfpu_add_parallel_matmul_quasar(
        formats,
        dest_acc,
        dest_sync,
        add_input_dimensions,
        input_A_dimensions,
        input_B_dimensions,
        unpack_transpose_faces,
        loop_factor=3,
    )


# Result-checked run that forces the unpacker ahead; ForcedAheadAddOp in sfpu_add_parallel_matmul_quasar_test.cpp
# explains how.
@pytest.mark.quasar
@parametrize(
    **flat_axes(PARALLEL_MATMUL_ADD_FLAT_NAMES, FORCED_AHEAD_COMBINATIONS),
    forced_ahead_nops=[32, 256],
)
def test_sfpu_add_parallel_matmul_quasar_forced_ahead(
    formats,
    dest_acc,
    dest_sync,
    add_input_dimensions,
    input_A_dimensions,
    input_B_dimensions,
    unpack_transpose_faces,
    forced_ahead_nops,
):
    test_sfpu_add_parallel_matmul_quasar(
        formats,
        dest_acc,
        dest_sync,
        add_input_dimensions,
        input_A_dimensions,
        input_B_dimensions,
        unpack_transpose_faces,
        loop_factor=3,
        extra_templates=[SRCS_FORCED_AHEAD_NOPS(forced_ahead_nops)],
    )


# The raw TTI add keeps two unpack pairs in flight on a 16-bit layout (the SFPLOADMACRO add runs three). Result-checked
# run of the raw TTI add with three pairs, unforced (0 SFPNOPs) and with the SFPU thread held before each load phase.
@pytest.mark.quasar
@parametrize(
    **flat_axes(PARALLEL_MATMUL_ADD_FLAT_NAMES, TTI_THREE_PAIRS_COMBINATIONS),
    forced_ahead_nops=[0, 32, 256],
)
def test_sfpu_add_parallel_matmul_quasar_tti_three_pairs(
    formats,
    dest_acc,
    dest_sync,
    add_input_dimensions,
    input_A_dimensions,
    input_B_dimensions,
    unpack_transpose_faces,
    forced_ahead_nops,
):
    test_sfpu_add_parallel_matmul_quasar(
        formats,
        dest_acc,
        dest_sync,
        add_input_dimensions,
        input_A_dimensions,
        input_B_dimensions,
        unpack_transpose_faces,
        loop_factor=3,
        extra_templates=[
            SRCS_FORCED_AHEAD_NOPS(forced_ahead_nops),
            SRCS_TTI_THREE_PAIRS(),
        ],
    )
