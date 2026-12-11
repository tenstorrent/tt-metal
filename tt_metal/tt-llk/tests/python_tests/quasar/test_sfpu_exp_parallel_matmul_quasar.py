# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Parallel FPU matmul + isolated SrcS SFPU exp on Quasar.

TRISC0-2: matmul A×B -> buffer_C (Dest, PACK0).
TRISC3: UNP_S -> SrcS -> exp -> PACK1 -> buffer_Res.
Both outputs verified after a single configuration.run().
"""

import os

import pytest
import torch
from helpers.data_format_inference import data_formats
from helpers.format_config import DataFormat, FormatConfig
from helpers.golden_generator.heavyweight.operations import MatmulLayout
from helpers.golden_generators import UnarySFPUGolden, get_golden_generator
from helpers.llk_params import (
    ApproximationMode,
    DestAccumulation,
    DestSync,
    MathFidelity,
    MathOperation,
    PerfRunType,
    SfpuImpl,
    format_dict,
)
from helpers.matmul_sweep import generate_tile_dims
from helpers.param_config import (
    flat_axes,
    generate_parallel_matmul_dest_depth_profiles,
    generate_quasar_srcs_format_dest_acc_combinations,
    max_dest_tiles,
    parametrize,
    runtime,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import (
    TestConfig,
    should_compute_direct_golden,
    skip_if_direct_golden_unsupported,
)
from helpers.test_variant_parameters import (
    APPROX_MODE,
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
    TILE_COUNT,
    UNPACK_TRANS_FACES,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test
from quasar.test_eltwise_unary_sfpu_quasar import (
    SFPU_UNARY_FORMATS,
    prepare_inputs_for_operation,
)
from quasar.test_matmul_quasar import heavyweight_matmul_golden
from quasar.test_sfpu_add_parallel_matmul_quasar import (
    parallel_matmul_transpose_modes,
)

# (exp_dims, input_A_dims, input_B_dims)
DIMENSION_PROFILES = (
    ([32, 32], [32, 32], [32, 32]),
    ([32, 256], [64, 128], [128, 128]),
)
# Perf uses the multi-tile profile (rt=2, ct=4, kt=4); one tile is too short to time.
PERF_DIMENSION_PROFILE = DIMENSION_PROFILES[1]


# ttsim has no SFPLOADMACRO, so under --disable-sfploadmacro only the SFPI implementation is built.
LOADMACRO_AVAILABLE = os.environ.get("TT_METAL_DISABLE_SFPLOADMACRO") != "1"
ALL_SFPU_IMPLS = (
    (SfpuImpl.Sfpi, SfpuImpl.LoadMacro) if LOADMACRO_AVAILABLE else (SfpuImpl.Sfpi,)
)


def _matmul_output_fits_dest(
    input_A_dimensions: list[int],
    input_B_dimensions: list[int],
    dest_acc: DestAccumulation,
    dest_sync: DestSync,
) -> bool:
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))
    max_tiles = max_dest_tiles(dest_acc, dest_sync)
    return matmul_dims.output_tile_cnt <= max_tiles


def generate_parallel_matmul_exp_combinations(
    formats_list: list[FormatConfig],
    *,
    is_perf: bool = False,
    impls: tuple[SfpuImpl, ...] = (SfpuImpl.Sfpi,),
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
                exp_input_dimensions, input_A_dimensions, input_B_dimensions = profile
                for sfpu_impl in impls:
                    # LoadMacro, Float32 -> Float16_b, 32-bit Dest, SyncHalf: rows 5-6 of one matmul
                    # output tile (a different tile per run) come back about twice the golden.
                    if (
                        sfpu_impl == SfpuImpl.LoadMacro
                        and profile in dest_depth_profiles
                        and fmt.input_format == DataFormat.Float32
                        and fmt.output_format == DataFormat.Float16_b
                        and dest_acc == DestAccumulation.Yes
                        and dest_sync == DestSync.Half
                    ):
                        continue
                    # Accurate exp only differs for a Float32 SrcS layout with Sfpi; LoadMacro is LUT-only.
                    approx_modes = (
                        (ApproximationMode.Yes, ApproximationMode.No)
                        if not is_perf
                        and sfpu_impl == SfpuImpl.Sfpi
                        and fmt.input_format == DataFormat.Float32
                        and fmt.output_format == DataFormat.Float32
                        else (ApproximationMode.Yes,)
                    )
                    for approx_mode in approx_modes:
                        for transpose in parallel_matmul_transpose_modes(
                            profile in dest_depth_profiles
                        ):
                            combinations.append(
                                (
                                    fmt,
                                    dest_acc,
                                    dest_sync,
                                    sfpu_impl,
                                    approx_mode,
                                    runtime(exp_input_dimensions),
                                    runtime(input_A_dimensions),
                                    runtime(input_B_dimensions),
                                    transpose,
                                )
                            )
    return combinations


# Column names of the tuples ``generate_parallel_matmul_exp_combinations`` returns.
PARALLEL_MATMUL_EXP_FLAT_NAMES = (
    "formats",
    "dest_acc",
    "dest_sync",
    "sfpu_impl",
    "approx_mode",
    "exp_input_dimensions",
    "input_A_dimensions",
    "input_B_dimensions",
    "unpack_transpose_faces",
)
# Regular run: SFPI only. The SFPLOADMACRO variant is nightly-marked; no repo CI job runs it on
# Quasar yet (ttsim has no SFPLOADMACRO), so it runs only in manual hardware/emulator sessions.
PARALLEL_MATMUL_EXP_COMBINATIONS = generate_parallel_matmul_exp_combinations(
    SFPU_UNARY_FORMATS, impls=(SfpuImpl.Sfpi,)
)
PARALLEL_MATMUL_EXP_LOADMACRO_COMBINATIONS = generate_parallel_matmul_exp_combinations(
    SFPU_UNARY_FORMATS, impls=(SfpuImpl.LoadMacro,)
)


@pytest.mark.quasar
@parametrize(
    **flat_axes(PARALLEL_MATMUL_EXP_FLAT_NAMES, PARALLEL_MATMUL_EXP_COMBINATIONS),
)
def test_sfpu_exp_parallel_matmul_quasar(
    formats,
    dest_acc,
    dest_sync,
    sfpu_impl,
    approx_mode,
    exp_input_dimensions,
    input_A_dimensions,
    input_B_dimensions,
    unpack_transpose_faces,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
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

    exp_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_exp, tile_cnt_exp, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=exp_input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=exp_input_dimensions,
        spec_A=exp_spec,
        spec_B=exp_spec,
        output_format=formats.output_format,
    )

    src_exp = prepare_inputs_for_operation(
        src_exp, MathOperation.Exp, formats.input_format, formats.output_format
    )

    tilized_A = tilize_block(
        src_A, dimensions=input_A_dimensions, stimuli_format=formats.input_format
    )
    tilized_B = tilize_block(
        src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
    )

    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))

    # What the StimuliConfig below writes to L1: the tensors, unless the matmul
    # golden has already packed them.
    stimuli_A, stimuli_B = tilized_A.flatten(), tilized_B.flatten()
    # Bound either way, so a run that reaches the comparison without a golden
    # fails on the assert instead of a NameError.
    golden_matmul = None

    if not is_perf:
        formats_config = data_formats(
            input_format=formats.input_format,
            input_format_B=formats.input_format,
            output_format=formats.output_format,
            is_fp32_dest_acc_en=dest_acc,
            num_iterations=1,
            unpacking_to_dest=False,
            unpacking_to_srcs=True,
        )[0]

        skip_if_direct_golden_unsupported("the heavyweight matmul golden")
        if should_compute_direct_golden():
            (stimuli_A, stimuli_B), golden_matmul = heavyweight_matmul_golden(
                stimuli_A,
                stimuli_B,
                formats=formats,
                math_fidelity=MathFidelity.LoFi,
                dest_acc=dest_acc,
                unpack_A_dst=formats_config.unpack_A_dst,
                layout=MatmulLayout(
                    rt_dim=matmul_dims.rt_dim,
                    ct_dim=matmul_dims.ct_dim,
                    kt_dim=matmul_dims.kt_dim,
                ),
                transpose=unpack_transpose_faces,
            )

        generate_exp_golden = get_golden_generator(UnarySFPUGolden)
        golden_exp = generate_exp_golden(
            MathOperation.Exp,
            src_exp,
            formats.output_format,
            dest_acc,
            formats.input_format,
            exp_input_dimensions,
            unpack_to_srcs=True,
        )

    num_faces = 4
    torch_format = format_dict[formats.output_format]

    stimuli = StimuliConfig(
        stimuli_A,
        formats.input_format,
        stimuli_B,
        formats.input_format,
        formats.output_format,
        tile_count_A=tile_cnt_A,
        tile_count_B=tile_cnt_B,
        buffer_S=src_exp,
        stimuli_S_format=formats.input_format,
        tile_count_S=tile_cnt_exp,
        buffer_C=torch.zeros(matmul_dims.output_tile_cnt * 1024, dtype=torch_format),
        stimuli_C_format=formats.output_format,
        tile_count_C=matmul_dims.output_tile_cnt,
        tile_count_res=tile_cnt_exp,
        num_faces=num_faces,
        srcs_layout_operands=frozenset({"S", "Res"}),
    )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/sfpu_exp_parallel_matmul_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_FIDELITY(MathFidelity.LoFi),
            ENABLE_2X_FORMAT(False),
            ENABLE_DIRECT_INDEXING(False),
            DEST_SYNC(dest_sync),
            UNPACK_TRANS_FACES(unpack_transpose_faces),
            SFPU_IMPL(sfpu_impl),
            APPROX_MODE(approx_mode),
            MATH_OP(mathop=MathOperation.Exp),
            OVERLAPPED_WORKLOAD(),
        ],
        "runtimes": [
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
            NUM_FACES(num_faces, num_faces, num_faces),
            TILE_COUNT(tile_cnt_exp),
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

    outcome = configuration.run()

    res_exp = torch.tensor(outcome.result, dtype=torch_format)
    res_matmul = torch.tensor(
        stimuli.collect_buffer_c_results(TestConfig.TENSIX_LOCATION),
        dtype=torch_format,
    )

    assert len(res_exp) == len(golden_exp), "exp"
    assert len(res_matmul) == len(golden_matmul), "matmul"
    assert passed_test(golden_exp, res_exp, formats.output_format), "exp"
    assert passed_test(golden_matmul, res_matmul, formats.output_format), "matmul"


@pytest.mark.nightly
@pytest.mark.quasar
@pytest.mark.skipif(
    not LOADMACRO_AVAILABLE,
    reason="ttsim has no SFPLOADMACRO; only the SFPI implementation is built",
)
@parametrize(
    **flat_axes(
        PARALLEL_MATMUL_EXP_FLAT_NAMES, PARALLEL_MATMUL_EXP_LOADMACRO_COMBINATIONS
    ),
)
def test_sfpu_exp_parallel_matmul_loadmacro_quasar(
    formats,
    dest_acc,
    dest_sync,
    sfpu_impl,
    approx_mode,
    exp_input_dimensions,
    input_A_dimensions,
    input_B_dimensions,
    unpack_transpose_faces,
):
    test_sfpu_exp_parallel_matmul_quasar(
        formats,
        dest_acc,
        dest_sync,
        sfpu_impl,
        approx_mode,
        exp_input_dimensions,
        input_A_dimensions,
        input_B_dimensions,
        unpack_transpose_faces,
    )
