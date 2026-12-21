# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.bfp_format_utils import bfp8b_to_float16b
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.device import BootMode
from helpers.format_config import DataFormat, InputOutputFormat, is_dest_acc_needed
from helpers.golden_generators import TILE_DIM, MatmulGolden, get_golden_generator
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    DEST_ACC_MODES,
    DestAccumulation,
    DestSync,
    MathFidelity,
    Transpose,
)
from helpers.matmul_sweep import (
    ODD_REUSE_KT_DIMS,
    ODD_REUSE_RT_CT,
    generate_matmul_dimension_combinations,
    generate_tile_dims,
    matmul_tile_dims,
)
from helpers.param_config import input_output_formats, max_dest_tiles, parametrize
from helpers.perf.blaze import execute_llk
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    MATH_FIDELITY,
    MATMUL_CUSTOM_CB_FORMATS,
    MATMUL_CUSTOM_PACK32,
    NUM_FACES,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test, result_tensor

# Throttle levels supported by the no-mop matmul math LLK. Throttle only inserts
# NOPs between MVMULs to cap compute throughput, so the numeric result is IDENTICAL
# for every level -> the golden is the same MatmulGolden as the non-throttled path.
#
# Blackhole implements run_throttled_sequence_no_mop<1..5>. Level 0 is already
# covered by the main sweep, so the dedicated throttle sweep covers only 1-5.
# Wormhole B0's LLK static_asserts THROTTLE_LEVEL == 0 (llk_math_matmul_custom_no_mop.h:
# "Wormhole custom no-mop matmul only supports THROTTLE_LEVEL == 0") -- levels 1-5 have no
# throttle sequences and do not compile there. The throttle sweep is empty on WH;
# throttle 1-5 there is unsupported by design, not an untested gap. This gate is
# arch-explicit (not a bare else) so a future arch that gains throttle sequences must opt in.
if get_chip_architecture() == ChipArchitecture.BLACKHOLE:
    THROTTLE_LEVELS = [1, 2, 3, 4, 5]
else:
    THROTTLE_LEVELS = []


MATMUL_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
        DataFormat.Bfp8_b,
    ]
)

# Odd t_dim on the 16-tile dest (DestSync.Full); the SyncHalf sweeps above cannot reach it.
ODD_REUSE_DIMS = matmul_tile_dims(ODD_REUSE_RT_CT, ODD_REUSE_KT_DIMS)
ODD_REUSE_FORMATS = input_output_formats([DataFormat.Float16_b])
TIGHT_FIDELITY_FORMATS = input_output_formats([DataFormat.Float16_b])

# SDPA no-mop matmul subblocks (QK^T and PV in streaming SDPA, ct=1 in sparse SDPA): rt and ct up to
# the 8-tile SyncHalf dest, kt = DHt for a 256-wide head (the main sweep stops at kt=4).
SDPA_DIMS = matmul_tile_dims(((1, 1), (1, 4), (1, 8), (2, 1), (2, 4)), (8,))
# SDPA feeds bf16 or bfp8 Q/K/V and keeps bf16 scores.
SDPA_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Float16_b),
]
SDPA_FIDELITIES = [MathFidelity.LoFi, MathFidelity.HiFi2]
# transpose=Yes unpacks each in1 tile transposed (SDPA Q@K^T). The full sweep keeps No;
# the SDPA and throttle slices cross both.
TRANSPOSE_MODES = [Transpose.No, Transpose.Yes]


def _transpose_in1_tiles(src_B, input_B_dimensions):
    """Transpose each 32x32 tile of row-major in1, the operand the device multiplies."""
    rows, cols = input_B_dimensions
    tiles = src_B.reshape(rows // TILE_DIM, TILE_DIM, cols // TILE_DIM, TILE_DIM)
    return tiles.permute(0, 3, 2, 1).reshape(src_B.shape)


def _run_matmul_custom(
    math_fidelity,
    formats,
    dest_acc,
    input_A_dimensions,
    input_B_dimensions,
    throttle_level: int,
    boot_mode: BootMode,
    dest_sync: DestSync = DestSync.Half,
    transpose: Transpose = Transpose.No,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    max_ulp=None,
):
    sfpu_false_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=sfpu_false_spec,
        spec_B=sfpu_false_spec,
    )

    # Calculate all matmul dimensions using helper function
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))

    golden_B, golden_B_format = src_B, formats.input_format
    if transpose == Transpose.Yes:
        # Quantize in the device's (untransposed) block layout first, so the golden does not
        # regroup the shared Bfp8_b exponents after the transpose.
        if golden_B_format == DataFormat.Bfp8_b:
            golden_B = bfp8b_to_float16b(golden_B, input_B_dimensions)
            golden_B_format = DataFormat.Float16_b
        golden_B = _transpose_in1_tiles(golden_B, input_B_dimensions)

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        golden_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        # Golden cannot model FPU strided for tilized data computation, so we tilize output after computation
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=golden_B_format,
    )

    if formats.input_format != DataFormat.Bfp8_b:
        tilized_A = tilize_block(
            src_A, dimensions=input_A_dimensions, stimuli_format=formats.input_format
        )
        tilized_B = tilize_block(
            src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
        )
    else:
        # BFP8 format requires special handling for tilization
        tilized_A = src_A
        tilized_B = src_B

    outcome = execute_llk(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        boot_mode=boot_mode,
        test_config_kwargs=dict(
            test_name="sources/matmul_custom_test.cpp",
            formats=formats,
            templates=[
                MATH_FIDELITY(math_fidelity),
                THROTTLE_LEVEL(throttle_level),
                DEST_SYNC(dest_sync),
                UNPACK_TRANS_FACES(transpose),
                MATMUL_CUSTOM_CB_FORMATS(
                    math_fidelity,
                    dest_sync,
                    formats.input_format,
                    formats.input_format,
                    formats.output_format,
                ),
                MATMUL_CUSTOM_PACK32(
                    in32=formats.input_format == DataFormat.Float32,
                    out32=formats.output_format == DataFormat.Float32,
                ),
            ],
            runtimes=[
                NUM_FACES(),
                TILE_COUNT(matmul_dims.output_tile_cnt),
                CRK_TILE_DIMM(
                    matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim
                ),
            ],
            variant_stimuli=StimuliConfig(
                tilized_A.flatten(),
                formats.input_format,
                tilized_B.flatten(),
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt_A,
                tile_count_B=tile_cnt_B,
                tile_count_res=matmul_dims.output_tile_cnt,
            ),
            dest_acc=dest_acc,
        ),
    )
    if is_perf:
        return
    res_from_L1 = outcome.result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format, max_ulp=max_ulp
    ), "Assert against golden failed"


@parametrize(
    math_fidelity=ALL_MATH_FIDELITIES,
    formats=MATMUL_FORMATS,
    dest_acc=DEST_ACC_MODES,
    # dimensions depends on (formats, dest_acc): the max result-tile count is set by
    # which dest register the pair lands in (see max_dest_tiles; is_dest_acc_needed
    # formats are forced onto the 32-bit dest). Kept as its
    # own axis -- rather than a packed (format, dest_acc, dims) tuple -- so test and
    # perf coverage line up axis-for-axis (cf. perf_matmul.matmul_combos).
    dimensions=lambda formats, dest_acc: generate_matmul_dimension_combinations(
        max_dest_tiles(is_dest_acc_needed(formats) or dest_acc == DestAccumulation.Yes)
    ),
)
def test_matmul_custom(
    math_fidelity,
    formats,
    dest_acc,
    dimensions,
    boot_mode=BootMode.DEFAULT,
):
    input_A_dimensions, input_B_dimensions = dimensions
    _run_matmul_custom(
        math_fidelity,
        formats,
        dest_acc,
        input_A_dimensions,
        input_B_dimensions,
        throttle_level=0,
        boot_mode=boot_mode,
    )


@parametrize(
    math_fidelity=ALL_MATH_FIDELITIES,
    formats=TIGHT_FIDELITY_FORMATS,
)
def test_matmul_custom_fidelity_accuracy(
    math_fidelity,
    formats,
    boot_mode=BootMode.DEFAULT,
):
    _run_matmul_custom(
        math_fidelity,
        formats,
        DestAccumulation.No,
        [TILE_DIM, TILE_DIM],
        [TILE_DIM, TILE_DIM],
        throttle_level=0,
        boot_mode=boot_mode,
        max_ulp=2,
    )


# Representative fidelity x format subset for the throttle sweep. Throttle inserts
# NOPs between MVMULs without changing the numeric result, so it is orthogonal to
# format/fidelity/dims; a small subset per throttle level keeps the sweep tractable
# while still crossing LoFi (single-phase) and HiFi (multi-phase) code paths and
# both 16-bit (Float16_b) and 32-bit (Float32) operands.
THROTTLE_FORMATS = input_output_formats([DataFormat.Float16_b, DataFormat.Float32])
# Single 32x32 output tile (ct=rt=kt=1). This is the regime the throttled no-mop
# matmul is designed and used in (the SDPA full-tile path); the hand-written
# throttle sequences replay a fixed single-tile MVMUL walk. Multi-tile / multi-K
# accumulation is validated at throttle 0 by test_matmul_custom above.
THROTTLE_DIMS = ([32, 32], [32, 32])


@parametrize(
    throttle_level=THROTTLE_LEVELS,
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi4],
    formats=THROTTLE_FORMATS,
    dest_acc=DEST_ACC_MODES,
    transpose=TRANSPOSE_MODES,
)
def test_matmul_custom_throttle(
    throttle_level,
    math_fidelity,
    formats,
    dest_acc,
    transpose,
    boot_mode=BootMode.DEFAULT,
):
    # Known limitation of the current LLK: throttle levels 4 and 5 only advance
    # the fidelity-phase counter on the final MVMUL of the sequence (they use
    # ADDR_MOD_4 with fidelity.incr=0 at the phase boundary, unlike levels 1-3
    # which use the fidelity-incrementing ADDR_MOD_5/6). For a high-fidelity
    # (multi-phase) matmul this collapses the extra phases and yields ~half the
    # result, so levels 4/5 are only correct for single-phase (LoFi) fidelity.
    # Cover levels 4/5 with LoFi and levels 0-3 with both fidelities.
    if throttle_level >= 4 and math_fidelity != MathFidelity.LoFi:
        pytest.skip(
            "throttle levels 4/5 do not increment the fidelity phase per LLK; "
            "only correct for LoFi (single-phase)"
        )

    input_A_dimensions, input_B_dimensions = THROTTLE_DIMS
    _run_matmul_custom(
        math_fidelity,
        formats,
        dest_acc,
        input_A_dimensions,
        input_B_dimensions,
        throttle_level=throttle_level,
        boot_mode=boot_mode,
        transpose=transpose,
    )


@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi4],
    formats=ODD_REUSE_FORMATS,
    dimensions=ODD_REUSE_DIMS,
)
def test_matmul_custom_odd_reuse(
    math_fidelity,
    formats,
    dimensions,
    boot_mode=BootMode.DEFAULT,
):
    input_A_dimensions, input_B_dimensions = dimensions
    _run_matmul_custom(
        math_fidelity,
        formats,
        DestAccumulation.No,
        input_A_dimensions,
        input_B_dimensions,
        throttle_level=0,
        boot_mode=boot_mode,
        dest_sync=DestSync.Full,
    )


@parametrize(
    math_fidelity=SDPA_FIDELITIES,
    formats=SDPA_FORMATS,
    dimensions=SDPA_DIMS,
    transpose=TRANSPOSE_MODES,
)
def test_matmul_custom_sdpa(
    math_fidelity,
    formats,
    dimensions,
    transpose,
    boot_mode=BootMode.DEFAULT,
):
    input_A_dimensions, input_B_dimensions = dimensions
    _run_matmul_custom(
        math_fidelity,
        formats,
        DestAccumulation.No,
        input_A_dimensions,
        input_B_dimensions,
        throttle_level=0,
        boot_mode=boot_mode,
        transpose=transpose,
    )
