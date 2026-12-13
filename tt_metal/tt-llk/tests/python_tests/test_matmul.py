# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import struct
from typing import List

import pytest
import torch
from conftest import blackhole_only
from helpers.device import BootMode
from helpers.format_config import (
    DataFormat,
    FormatConfig,
    InputOutputFormat,
    is_dest_acc_needed,
)
from helpers.golden_generators import TILE_DIM, MatmulGolden, get_golden_generator
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    DEST_ACC_MODES,
    DestAccumulation,
    DestSync,
    MathFidelity,
    PerfRunType,
    Transpose,
    format_dict,
)
from helpers.matmul_sweep import (
    generate_matmul_dimension_combinations,
    generate_tile_dims,
    matmul_fits_l1,
)
from helpers.param_config import (
    flat_axes,
    input_output_formats,
    max_dest_tiles,
    parametrize,
)
from helpers.perf.blaze import compile_only
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_INDEX,
    DEST_SYNC,
    IN_TILE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_KERNEL_BROADCAST,
    MATMUL_RECONFIG_AFTER_INIT,
    MATMUL_ROW_MOP,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PARTIAL_FACE,
    PERF_RUN_TYPE,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test
from ttexalens.tt_exalens_lib import read_from_device


def generate_format_aware_matmul_combinations(
    formats_list: List[FormatConfig],
    dest_acc_modes: List[DestAccumulation],
):
    """
    Generate matmul dimension combinations for multiple tiles.

    Rules:
    1. Format outliers (Float16_b->Float16, Bfp8_b->Float16) MUST use dest_acc=Yes
    2. Running matmul tests on DestSync.Half, max tile count is 8
    3. When dest_acc=Yes: max 4 tiles (32-bit dest register)
    4. When dest_acc=No: max 8 tiles (16-bit dest register)

    Returns: List of (formats, dest_acc, ct_dim, rt_dim, kt_dim) tuples
    """
    combinations = []

    for fmt in formats_list:
        for dest_acc in dest_acc_modes:
            max_tiles = max_dest_tiles(
                dest_acc == DestAccumulation.Yes or is_dest_acc_needed(fmt)
            )
            dimensions_list = generate_matmul_dimension_combinations(max_tiles)
            combinations.extend(
                [
                    (
                        fmt,
                        dest_acc,
                        input_B_dims[1] // TILE_DIM,
                        input_A_dims[0] // TILE_DIM,
                        input_A_dims[1] // TILE_DIM,
                    )
                    for input_A_dims, input_B_dims in dimensions_list
                ]
            )

    return combinations


# Generate format-aware combinations
MATMUL_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Float32, DataFormat.Bfp8_b]
)

ALL_MATMUL_COMBINATIONS = generate_format_aware_matmul_combinations(
    MATMUL_FORMATS, DEST_ACC_MODES
)


MATMUL_AXIS_NAMES = ("formats", "dest_acc", "ct_dim", "rt_dim", "kt_dim")


@parametrize(
    math_fidelity=ALL_MATH_FIDELITIES,
    **flat_axes(MATMUL_AXIS_NAMES, ALL_MATMUL_COMBINATIONS),
)
# Note: this test is used to test boot modes, that is why it has them piped as default arguments to the test itself
def test_matmul(
    math_fidelity,
    formats,
    dest_acc,
    ct_dim,
    rt_dim,
    kt_dim,
    boot_mode=BootMode.DEFAULT,
):
    torch_format = format_dict[formats.output_format]

    # A, B and the result are addressed through their real L1 buffers
    if not matmul_fits_l1(formats, rt_dim, ct_dim, kt_dim):
        pytest.skip(f"matmul {rt_dim}x{ct_dim}x{kt_dim} does not fit in L1")

    input_A_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    input_B_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]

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

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        src_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        # Golden cannot model FPU strided for tilized data computation, so we tilize output after computation
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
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

    # The kernel also reads the dest index, block, tile-shape and partial-face params; the perf report has no
    # columns for them, so they stay compile-only. Parameters with one value per variant are templates.
    configuration = TestConfig(
        "sources/matmul_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(DestSync.Half),
            THROTTLE_LEVEL(),
            compile_only(MATMUL_ROW_MOP()),
            LOOP_FACTOR(1),
            UNPACK_TRANS_FACES(Transpose.No),
            NUM_FACES(),
            compile_only(DEST_INDEX()),
            compile_only(PARTIAL_FACE()),
            compile_only(IN_TILE_DIMS()),
            compile_only(NUM_BLOCKS()),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
        ],
        runtimes=[
            TILE_COUNT(matmul_dims.rt_dim * matmul_dims.ct_dim * matmul_dims.kt_dim),
            compile_only(UNPACK_TRANS_WITHIN_FACE(Transpose.No)),
            compile_only(NUM_TILES_IN_BLOCK(matmul_dims.rt_dim * matmul_dims.ct_dim)),
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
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
        boot_mode=boot_mode,
    )

    res_from_L1 = configuration.run().result

    assert len(res_from_L1) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"


# Must match sources/matmul_unpack_step_test.cpp
UNPACK_STEP_RESULT_MAGIC = 0x53544550
UNPACK_STEP_TMP0_SENTINEL = 0x5EEDC0DE


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Bfp8_b]),
    # B's (in1, SrcA) format; when it differs from A's (in0, SrcB), so do their tile sizes.
    in1_format=[DataFormat.Float16_b, DataFormat.Bfp8_b],
    dims=[(4, 1, 3), (1, 4, 3), (2, 2, 2), (2, 3, 2)],
    reconfig_after_init=[False, True],
)
def test_matmul_unpack_step(formats, in1_format, dims, reconfig_after_init):
    """Matmul whose unpack MOP streams operand tiles (reuse_a and !reuse_a, with context switches).

    Blackhole steps the streamed operand's L1 base with CFGSHIFTMASK by a scratch-register step the
    execute loads, so the step does not round-trip through an unpack GPR (the RDCFG -> ADDDMAREG read
    raced). The kernel fills the scratch registers with another op's garbage before the init and
    seeds the unpack temporary TMP0 with a sentinel after it; both the product and the untouched
    sentinel are checked. With reconfig_after_init, the init runs while the tile-size GPRs still hold
    another op's tile size and a srca/srcb reconfig between it and the execute sets the real ones.
    """
    _run_matmul_unpack_step(formats, in1_format, dims, reconfig_after_init, (0, 0))


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    in1_format=[DataFormat.Float16_b, DataFormat.Bfp8_b],
    dims=[(4, 1, 3), (1, 4, 3), (2, 3, 2)],
    kernel_broadcast=[(1, 0), (0, 1)],
)
def test_matmul_unpack_step_kernel_broadcast(
    formats, in1_format, dims, kernel_broadcast
):
    """test_matmul_unpack_step with kernel_broadcast_a or kernel_broadcast_b set to 1."""
    _run_matmul_unpack_step(formats, in1_format, dims, False, kernel_broadcast)


def _broadcast_tile_0(src, dimensions, data_format):
    """Operand stimulus with every 32x32 tile replaced by its tile 0.

    Bfp8_b stimuli are already in tile order (the golden untilizes them); the others are row-major.
    """
    rows, cols = dimensions
    tile_cnt = (rows // TILE_DIM) * (cols // TILE_DIM)
    if data_format == DataFormat.Bfp8_b:
        return src.flatten()[: TILE_DIM * TILE_DIM].repeat(tile_cnt)
    tile_0 = src.reshape(rows, cols)[:TILE_DIM, :TILE_DIM]
    return tile_0.repeat(rows // TILE_DIM, cols // TILE_DIM).flatten()


def _run_matmul_unpack_step(
    formats, in1_format, dims, reconfig_after_init, kernel_broadcast
):
    formats = InputOutputFormat(formats.input, formats.output, in1_format)
    ct_dim, rt_dim, kt_dim = dims
    math_fidelity = MathFidelity.LoFi
    torch_format = format_dict[formats.output_format]
    input_A_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    input_B_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]

    spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format_B,
        input_dimensions_B=input_B_dimensions,
        spec_A=spec,
        spec_B=spec,
    )
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))
    kernel_broadcast_a, kernel_broadcast_b = kernel_broadcast
    golden_tensor = get_golden_generator(MatmulGolden)(
        (
            _broadcast_tile_0(src_A, input_A_dimensions, formats.input_format)
            if kernel_broadcast_a == 1
            else src_A
        ),
        (
            _broadcast_tile_0(src_B, input_B_dimensions, formats.input_format_B)
            if kernel_broadcast_b == 1
            else src_B
        ),
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format_B,
    )
    if formats.input_format != DataFormat.Bfp8_b:
        src_A = tilize_block(
            src_A, dimensions=input_A_dimensions, stimuli_format=formats.input_format
        )
    if formats.input_format_B != DataFormat.Bfp8_b:
        src_B = tilize_block(
            src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format_B
        )

    tile_count = matmul_dims.output_tile_cnt
    configuration = TestConfig(
        "sources/matmul_unpack_step_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(),
            THROTTLE_LEVEL(),
            MATMUL_RECONFIG_AFTER_INIT(reconfig_after_init),
            MATMUL_KERNEL_BROADCAST(kernel_broadcast_a, kernel_broadcast_b),
        ],
        runtimes=[
            NUM_FACES(),
            TILE_COUNT(tile_count),
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            src_A.flatten(),
            formats.input_format,
            src_B.flatten(),
            formats.input_format_B,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            # One more tile for the unpack thread's report.
            tile_count_res=tile_count + 1,
        ),
        dest_acc=DestAccumulation.No,
    )

    res_from_L1 = configuration.run().result
    stim = configuration.variant_stimuli
    raw = read_from_device(
        TestConfig.TENSIX_LOCATION,
        stim.buf_res_addr + tile_count * stim.buf_res_tile_size,
        num_bytes=8,
    )
    magic, tmp0 = struct.unpack_from("<2I", raw, 0)
    assert magic == UNPACK_STEP_RESULT_MAGIC, f"no unpack report (magic {magic:#x})"

    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)[: len(golden_tensor)]
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"

    assert tmp0 == UNPACK_STEP_TMP0_SENTINEL, (
        f"the matmul unpack MOP used an unpack GPR to step the L1 address: TMP0 {tmp0:#010x} "
        f"(seeded {UNPACK_STEP_TMP0_SENTINEL:#010x})"
    )
