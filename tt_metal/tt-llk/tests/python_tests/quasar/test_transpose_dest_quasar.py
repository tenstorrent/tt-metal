# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import List

import pytest
import torch
from helpers.constraints import is_valid_quasar_dest_mode_conversion
from helpers.data_format_inference import unpacks_to_dest
from helpers.format_config import DataFormat, FormatConfig
from helpers.golden_generators import (
    DataCopyGolden,
    TransposeGolden,
    get_golden_generator,
    quantize_mx_tensor_chunked,
)
from helpers.llk_params import (
    DataCopyType,
    DestAccumulation,
    DestSync,
    PerfRunType,
    Transpose,
    UnpackerEngine,
)
from helpers.param_config import (
    BlocksCalculationAlgorithm,
    flat_axes,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
    quasar_dest_sync_modes,
    quasar_mx_smoke,
    runtime,
    select_perf_input_dimensions,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    DATA_COPY_TYPE,
    DEST_INDEX,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_TRANSPOSE_FACES,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
    TemplateParameter,
    generate_input_dim,
)
from helpers.tile_constants import FACE_C_DIM, get_tile_params
from helpers.utils import passed_test, result_tensor

TILE_DIMENSIONS = [32, 32]


@dataclass
class TRANSPOSE_BLOCK(TemplateParameter):
    """One transpose_block call per DEST section instead of transpose_tile per tile."""

    transpose_block: bool = False

    def convert_to_cpp(self) -> str:
        return f"constexpr bool TRANSPOSE_BLOCK = {str(self.transpose_block).lower()};"


# transpose_init per DEST section, as the 32-bit transpose_tile callers re-run it between other ops.
TRANSPOSE_REINIT_NONE = 0  # transpose_init once, in INIT
TRANSPOSE_REINIT_PER_SECTION = 1  # transpose_init before every DEST section
TRANSPOSE_REINIT_AFTER_FOREIGN_INIT = (
    2  # on odd sections another op's math and unpack init runs first
)
# every section first runs transpose_init for an operand in the other 32-bit format (Float32 <-> Int32)
TRANSPOSE_REINIT_FORMAT_SWITCH = 3


@dataclass
class TRANSPOSE_REINIT(TemplateParameter):
    """How often transpose_init runs: one of the TRANSPOSE_REINIT_* modes (the C++ side has the same names)."""

    transpose_reinit: int = TRANSPOSE_REINIT_NONE

    def convert_to_cpp(self) -> str:
        return "\n".join(
            [
                f"constexpr std::uint32_t TRANSPOSE_REINIT_NONE = {TRANSPOSE_REINIT_NONE};",
                f"constexpr std::uint32_t TRANSPOSE_REINIT_PER_SECTION = {TRANSPOSE_REINIT_PER_SECTION};",
                f"constexpr std::uint32_t TRANSPOSE_REINIT_AFTER_FOREIGN_INIT = {TRANSPOSE_REINIT_AFTER_FOREIGN_INIT};",
                f"constexpr std::uint32_t TRANSPOSE_REINIT_FORMAT_SWITCH = {TRANSPOSE_REINIT_FORMAT_SWITCH};",
                f"constexpr std::uint32_t TRANSPOSE_REINIT = {self.transpose_reinit};",
            ]
        )


def generate_qsr_transpose_dest_combinations(
    formats_list: List[FormatConfig],
    *,
    is_perf=False,
):
    """
    Generate transpose dest combinations for Quasar tests.

    Args:
        formats_list: List of input/output format pairs

    Returns:
        List of (format, dest_acc, dest_sync, math_transpose_faces) tuples
    """

    def is_supported_format_conversion(in_fmt, out_fmt):
        """Check if the format conversion is supported by packer. These format conversions are NOT dependent on the dest register mode."""
        # Skip if mixing integer and non-integer formats
        if in_fmt.is_integer() ^ out_fmt.is_integer():
            return False
        return True

    def get_dest_acc_modes(in_fmt):
        """Determine valid dest register modes depending on the input format."""
        # Int32, Float32 (unpack_to_dest) requires 32bit mode dest register
        if in_fmt.is_32_bit():
            return (DestAccumulation.Yes,)
        # Float16_b also runs in a 32-bit Dest, as cumsum does
        # 32-bit Dest datacopy is ELWADD and MOV ops read Src as Tf32, so MOVB2D takes it
        if in_fmt == DataFormat.Float16_b:
            return (DestAccumulation.No, DestAccumulation.Yes)
        # Int8/UInt8 in Src regs and Int32 in dest reg is unsupported for MOVB2D
        return (DestAccumulation.No,)

    # Curated dimensions: some fit in one bank (no switching), some require
    # multiple blocks (triggering dest bank switches with DstSync.Half).
    # DstSync.Half capacity: 8 tiles (16-bit dest) / 4 tiles (32-bit dest)
    # DstSync.Full capacity: 16 tiles (16-bit dest) / 8 tiles (32-bit dest)
    # Yes-mode block counts hold for 32-bit inputs; Float16_b runs one tile per block.
    dimensions_by_mode = {
        (DestAccumulation.No, DestSync.Half): [
            [32, 32],  # 1 tile  → 1 block (no switch)
            [32, 128],  # 4 tiles → 1 block (no switch)
            [32, 256],  # 8 tiles → 1 block (fills half-dest exactly)
            [32, 512],  # 16 tiles → 2 blocks (1 bank switch)
            [64, 384],  # 24 tiles → 3 blocks (2 bank switches)
        ],
        (DestAccumulation.No, DestSync.Full): [
            [32, 32],  # 1 tile  → 1 block
            [32, 512],  # 16 tiles → 1 block (fills full-dest exactly)
            [64, 512],  # 32 tiles → 2 blocks
        ],
        (DestAccumulation.Yes, DestSync.Half): [
            [32, 32],  # 1 tile  → 1 block (no switch)
            [32, 128],  # 4 tiles → 1 block (fills half-dest exactly)
            [32, 256],  # 8 tiles → 2 blocks (1 bank switch)
            [64, 192],  # 12 tiles → 3 blocks (2 bank switches)
            [32, 512],  # 16 tiles → 4 blocks, the 32-bit tile count WH/BH perf runs
        ],
        (DestAccumulation.Yes, DestSync.Full): [
            [32, 32],  # 1 tile  → 1 block
            [32, 256],  # 8 tiles → 1 block (fills full-dest exactly)
            [32, 512],  # 16 tiles → 2 blocks
        ],
    }

    dest_sync_modes = quasar_dest_sync_modes(is_perf=is_perf)
    transpose_faces_modes = (Transpose.No, Transpose.Yes)
    combinations = []
    for fmt in formats_list:
        in_fmt, out_fmt = fmt.input_format, fmt.output_format

        if not is_supported_format_conversion(in_fmt, out_fmt):
            continue

        for dest_acc in get_dest_acc_modes(in_fmt):
            if is_valid_quasar_dest_mode_conversion(in_fmt, out_fmt, dest_acc):
                for dest_sync in dest_sync_modes:
                    for math_transpose_faces in transpose_faces_modes:
                        # Float16_b in a 32-bit Dest: faces on only, as cumsum
                        if (
                            dest_acc == DestAccumulation.Yes
                            and not in_fmt.is_32_bit()
                            and math_transpose_faces == Transpose.No
                        ):
                            continue
                        if is_perf:
                            mode_dimensions = dimensions_by_mode[(dest_acc, dest_sync)]
                            perf_dimensions = select_perf_input_dimensions(
                                mode_dimensions,
                                use_largest_fallback=False,
                            )
                            # Dest-full vs 2-block is selected via PERF_INPUT_DIMENSIONS.
                            # Keep the 3-block / 2-switch case when the mode defines it.
                            three_block = [64, 384]
                            if (
                                three_block in mode_dimensions
                                and three_block not in perf_dimensions
                            ):
                                perf_dimensions.append(three_block)
                            for dimensions in perf_dimensions:
                                combinations.append(
                                    (
                                        fmt,
                                        dest_acc,
                                        dest_sync,
                                        math_transpose_faces,
                                        runtime(dimensions),
                                    )
                                )
                            continue
                        for dimensions in dimensions_by_mode[(dest_acc, dest_sync)]:
                            combinations.append(
                                (
                                    fmt,
                                    dest_acc,
                                    dest_sync,
                                    math_transpose_faces,
                                    runtime(dimensions),
                                )
                            )

    return combinations


TRANSPOSE_DEST_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
        DataFormat.Int32,
        DataFormat.Int8,
        DataFormat.UInt8,
    ],
    # The MX pair here is on the output side: the transpose happens inside Dest at
    # math precision, so the packer re-derives the block exponents from the
    # post-transpose layout. That interaction is specific to this test -- the pack
    # test never transposes -- so it is the pair worth keeping.
) + quasar_mx_smoke(DataFormat.Float16_b, DataFormat.MxInt8)
PERF_TRANSPOSE_DEST_COMBINATIONS = generate_qsr_transpose_dest_combinations(
    TRANSPOSE_DEST_FORMATS,
    is_perf=True,
)


# Column names of the tuples ``generate_qsr_transpose_dest_combinations`` returns.
TRANSPOSE_DEST_FLAT_NAMES = (
    "formats",
    "dest_acc",
    "dest_sync",
    "math_transpose_faces",
    "input_dimensions",
)
ALL_TRANSPOSE_DEST_COMBINATIONS = generate_qsr_transpose_dest_combinations(
    TRANSPOSE_DEST_FORMATS
)


def _is_block_combination(combo):
    """transpose_block differs from a transpose_tile loop only on 32-bit Dest (faces on)."""
    faces = combo[TRANSPOSE_DEST_FLAT_NAMES.index("math_transpose_faces")]
    return combo[0].input_format.is_32_bit() and faces == Transpose.Yes


PERF_TRANSPOSE_DEST_BLOCK_COMBINATIONS = [
    combo for combo in PERF_TRANSPOSE_DEST_COMBINATIONS if _is_block_combination(combo)
]
ALL_TRANSPOSE_DEST_BLOCK_COMBINATIONS = [
    combo for combo in ALL_TRANSPOSE_DEST_COMBINATIONS if _is_block_combination(combo)
]


def run_transpose_dest(
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
    *,
    is_perf=False,
    perf_report=None,
    transpose_block=False,
    transpose_reinit=TRANSPOSE_REINIT_NONE,
):
    data_copy_type = DataCopyType.A2D
    tile_rows, tile_cols = TILE_DIMENSIONS
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(
        [tile_rows, tile_cols]
    )
    num_faces = num_faces_r_dim * num_faces_c_dim

    output_num_blocks, output_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        input_dimensions,
        TILE_DIMENSIONS,
        BlocksCalculationAlgorithm.Standard,
    )

    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc)
    if not unpack_to_dest and dest_acc == DestAccumulation.Yes:
        # production acquires Dest per tile
        output_num_blocks, output_tiles_in_block = tile_cnt_A, 1

    # Generate custom test input stimuli to check large Int32 and Float32 values
    if (
        formats.input_format == DataFormat.Int32
        and formats.output_format == DataFormat.Int32
    ):
        lo, hi = -1_000_000, 1_000_000
        n = src_A.numel()
        src_A = torch.randint(lo, hi, (n,), dtype=torch.int32).reshape_as(src_A)
        src_B = torch.randint(lo, hi, (n,), dtype=torch.int32).reshape_as(src_B)

    if (
        formats.input_format == DataFormat.Float32
        and not formats.output_format.is_mx_format()
    ):
        # The *10000 scaling stresses Int32/Float32 output paths with large
        # values, but MxInt8 cannot represent that dynamic range losslessly
        # (block-exp at ~14, per-element step ~256). Keep small-range stimuli
        # for MX outputs so quantization stays within tolerance.
        n = src_A.numel()
        src_A = (torch.randn(n, dtype=torch.float32) * 10000.0).reshape_as(src_A)
        src_B = (torch.randn(n, dtype=torch.float32) * 10000.0).reshape_as(src_B)

    # For MX output formats, defer the MX quantization until after the transpose.
    # HW transposes inside Dest at math precision (bf16), then pack re-derives
    # block exponents from the post-transpose layout. Quantizing inside
    # DataCopyGolden locks in pre-transpose block exponents that don't follow
    # elements through the 16x16 face transpose, producing wrong shared scales.
    # This matters most for MX-input cases, where the input-dequant roundtrip
    # increases per-block variance and amplifies the order-dependence.
    is_mx_output = formats.output_format.is_mx_format()
    intermediate_format = (
        DataFormat.Float16_b if is_mx_output else formats.output_format
    )

    generate_datacopy_golden = get_golden_generator(DataCopyGolden)
    datacopy_tensor = generate_datacopy_golden(
        src_A,
        intermediate_format,
        num_faces=num_faces,
        input_dimensions=input_dimensions,
        input_format=formats.input_format,
    )

    t_matrix = get_golden_generator(TransposeGolden)
    golden_tensor = t_matrix.transpose_within_faces_multi_tile(
        datacopy_tensor,
        intermediate_format,
        num_tiles=tile_cnt_A,
        untilize=False,
        input_dimensions=input_dimensions,
    )
    if math_transpose_faces == Transpose.Yes:
        golden_tensor = t_matrix.transpose_faces_multi_tile(
            golden_tensor,
            intermediate_format,
            num_tiles=tile_cnt_A,
            tilize=False,
            input_dimensions=input_dimensions,
        )

    if is_mx_output:
        golden_tensor = quantize_mx_tensor_chunked(
            golden_tensor.to(torch.bfloat16), formats.output_format
        )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/transpose_dest_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            DATA_COPY_TYPE(data_copy_type),
            UNPACKER_ENGINE_SEL(
                UnpackerEngine.UnpDest if unpack_to_dest else UnpackerEngine.UnpA
            ),
            DEST_SYNC(dest_sync),
            MATH_TRANSPOSE_FACES(math_transpose_faces),
            TRANSPOSE_BLOCK(transpose_block),
            TRANSPOSE_REINIT(transpose_reinit),
        ],
        "runtimes": [
            generate_input_dim(input_dimensions, input_dimensions),
            TILE_COUNT(tile_cnt_A),
            NUM_FACES(num_faces),
            NUM_TILES_IN_BLOCK(
                output_tiles_in_block,
                input_num_tiles_in_block=output_tiles_in_block,
                output_num_tiles_in_block=output_tiles_in_block,
            ),
            NUM_BLOCKS(
                output_num_blocks,
                input_num_blocks=output_num_blocks,
                output_num_blocks=output_num_blocks,
            ),
            TEST_FACE_DIMS(face_r_dim=face_r_dim, face_c_dim=FACE_C_DIM),
            NUM_FACES_R_DIM(num_faces_r_dim),
            NUM_FACES_C_DIM(num_faces_c_dim),
            DEST_INDEX(),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_A,
            tile_count_res=tile_cnt_A,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
            tile_dimensions=TILE_DIMENSIONS,
            use_dense_tile_dimensions=True,
        ),
        "unpack_to_dest": unpack_to_dest,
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

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
    ), "Assert against golden failed"


_FLOAT_COMBINATIONS = [
    combo
    for combo in ALL_TRANSPOSE_DEST_COMBINATIONS
    if not combo[0].input_format.is_integer()
]
_INT_COMBINATIONS = [
    combo
    for combo in ALL_TRANSPOSE_DEST_COMBINATIONS
    if combo[0].input_format.is_integer()
]


@pytest.mark.quasar
@parametrize(
    **flat_axes(TRANSPOSE_DEST_FLAT_NAMES, _FLOAT_COMBINATIONS),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_transpose_dest_float_quasar(
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
):
    run_transpose_dest(
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
    )


@pytest.mark.quasar
@parametrize(
    **flat_axes(TRANSPOSE_DEST_FLAT_NAMES, _INT_COMBINATIONS),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_transpose_dest_int_quasar(
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
):
    run_transpose_dest(
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
    )


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        TRANSPOSE_DEST_FLAT_NAMES,
        [
            combo
            for combo in ALL_TRANSPOSE_DEST_BLOCK_COMBINATIONS
            if not combo[0].input_format.is_integer()
        ],
    ),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_transpose_dest_block_float_quasar(
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
):
    run_transpose_dest(
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
        transpose_block=True,
    )


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        TRANSPOSE_DEST_FLAT_NAMES,
        [
            combo
            for combo in ALL_TRANSPOSE_DEST_BLOCK_COMBINATIONS
            if combo[0].input_format.is_integer()
        ],
    ),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_transpose_dest_block_int_quasar(
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
):
    run_transpose_dest(
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
        transpose_block=True,
    )


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        TRANSPOSE_DEST_FLAT_NAMES,
        [
            combo
            for combo in ALL_TRANSPOSE_DEST_BLOCK_COMBINATIONS
            if not combo[0].input_format.is_integer()
        ],
    ),
    run_types=[[PerfRunType.L1_TO_L1]],
    # loop_factor 2 gives the one-section dimension sets a second section to re-init before.
    loop_factor=[1, 2],
    transpose_reinit=[
        TRANSPOSE_REINIT_PER_SECTION,
        TRANSPOSE_REINIT_AFTER_FOREIGN_INIT,
        TRANSPOSE_REINIT_FORMAT_SWITCH,
    ],
)
def test_transpose_dest_reinit_float_quasar(
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
    transpose_reinit,
):
    run_transpose_dest(
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
        transpose_reinit=transpose_reinit,
    )


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        TRANSPOSE_DEST_FLAT_NAMES,
        [
            combo
            for combo in ALL_TRANSPOSE_DEST_BLOCK_COMBINATIONS
            if combo[0].input_format.is_integer()
        ],
    ),
    run_types=[[PerfRunType.L1_TO_L1]],
    # loop_factor 2 gives the one-section dimension sets a second section to re-init before.
    loop_factor=[1, 2],
    transpose_reinit=[
        TRANSPOSE_REINIT_PER_SECTION,
        TRANSPOSE_REINIT_AFTER_FOREIGN_INIT,
        TRANSPOSE_REINIT_FORMAT_SWITCH,
    ],
)
def test_transpose_dest_reinit_int_quasar(
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
    transpose_reinit,
):
    run_transpose_dest(
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
        transpose_reinit=transpose_reinit,
    )
