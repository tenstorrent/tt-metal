# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import (
    get_valid_dest_accumulation_modes,
    get_valid_math_fidelities,
)
from helpers.data_format_inference import is_format_combination_outlier
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    BroadcastGolden,
    EltwiseBinaryGolden,
    TransposeGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    BlocksCalculationAlgorithm,
    BroadcastType,
    DestAccumulation,
    DestSync,
    EltwiseBinaryReuseDestType,
    MathFidelity,
    MathOperation,
    PerfRunType,
    Transpose,
)
from helpers.param_config import (
    generate_perf_input_dimensions,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
    select_perf_tile_sizes,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    ACC_TO_DEST,
    BROADCAST_TYPE,
    DEST_SYNC,
    ENABLE_DIRECT_INDEXING,
    IN_FACE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATH_OP,
    NUM_BLOCKS,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    PER_FACE_HANDOFF,
    PER_OPERAND_SRC_FORMATS,
    PER_TILE_RECONFIG,
    REUSE_DEST_TYPE,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
    generate_input_dim,
)
from helpers.tile_constants import FACE_C_DIM, SUPPORTED_TILE_SIZES, get_tile_params
from helpers.tile_shape import construct_tile_shape
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test, result_tensor

ALL_TILE_DIMENSIONS = [list(td) for td in SUPPORTED_TILE_SIZES]

BASE_MATH_OPS = [
    MathOperation.Elwmul,
    MathOperation.Elwadd,
    MathOperation.Elwsub,
]
BASE_PERF_MATH_OPS = [MathOperation.Elwadd, MathOperation.Elwmul]
BFP4_MATH_OPS = [MathOperation.Elwadd, MathOperation.Elwsub]
# Elwadd is already in the base BFP4 perf sweep, so this list stays Elwsub-only.
BFP4_PERF_MATH_OPS = [MathOperation.Elwsub]
# Elwmul is left out: an Int8 product at LoFi keeps only the high multiplier bits.
INT8_MATH_OPS = [MathOperation.Elwadd, MathOperation.Elwsub]
# Int8 -> Int32 is the pair Quasar sweeps too; the packer copies the Int32 Dest unchanged.
INT8_FORMATS = [
    InputOutputFormat(DataFormat.Int8, DataFormat.Int8),
    InputOutputFormat(DataFormat.Int8, DataFormat.Int32),
]
# Operands in different L1 formats, as binary_ng and legacy eltwise feed them: the two
# unpackers read differently sized tiles and the FPU pairs differing SrcA/SrcB formats.
# input_format_B is its own axis because the formats id shows only A and the output.
MIXED_INPUT_FORMATS = [
    InputOutputFormat(
        DataFormat.Float16_b, DataFormat.Float16_b, input_format_B=DataFormat.Bfp8_b
    ),
    InputOutputFormat(
        DataFormat.Bfp8_b, DataFormat.Bfp8_b, input_format_B=DataFormat.Float16_b
    ),
    InputOutputFormat(
        DataFormat.Float16_b, DataFormat.Float16_b, input_format_B=DataFormat.Float32
    ),
    # A Float32 output keeps SrcB's TF32 bits, so it shows which SrcB format math was given.
    InputOutputFormat(
        DataFormat.Float16_b, DataFormat.Float32, input_format_B=DataFormat.Float32
    ),
]
# Float16_b +/- Float32 into a Float32 output: the FPU rounds the sum to about TF32 precision,
# within 2**-10 of the golden for these operand magnitudes, while SrcB read as Float16_b
# instead of TF32 drops 3 mantissa bits, up to 7 * 2**-11 on a SrcB in [0.5, 1).
MIXED_FP32_ADD_ATOL = 2**-9
MIXED_INPUT_FORMATS_B = list(
    dict.fromkeys(formats.input_format_B for formats in MIXED_INPUT_FORMATS)
)
# Pairs that also reconfigure both sources before every tile, as groupnorm/layernorm/sdpa call
# reconfig_data_format(srca, srcb) between ops on Float16_b/Bfp8_b operands.
PER_TILE_RECONFIG_FORMATS = MIXED_INPUT_FORMATS[:2]


def fp32_mul_max_ulp(output_format, acc_to_dest, math_fidelity):
    """ULP budget for a Float16_b x Float32 multiply, and a Float32 x Float32 one on Blackhole.

    The golden masks each source's mantissa (bf16 or TF32-truncated) per fidelity phase and sums
    the phases in fp32 as Dest does, so one tile's product packed as Float32 is bit-exact. That
    makes the check fidelity-exact: a Float32 x Float32 product computed at the wrong fidelity
    misses by far more than the budget, where the default Float32 tolerance would pass it. With
    acc_to_dest every phase of the second tile is a separate multiply that Dest adds onto the
    first tile's sum, rounding after each phase, while the golden adds that tile's finished
    product once. Each rounding is within half an ULP, so the two orders differ by at most
    ceil((phases + 1) / 2) ULPs. A Float16_b output rounds exact fp32 -> bf16 ties away from
    zero where the golden rounds to even: one step either way.
    """
    if output_format != DataFormat.Float32:
        return 1
    if not acc_to_dest:
        return 0
    phases = max(math_fidelity.value, 1)
    return (phases + 2) // 2


def get_mixed_input_formats(dest_acc, input_format_B):
    """Mixed A/B pairs with this SrcB format; a Float32 operand or output needs a 32-bit Dest."""
    return [
        formats
        for formats in MIXED_INPUT_FORMATS
        if formats.input_format_B == input_format_B
        and (
            dest_acc == DestAccumulation.Yes
            or not (
                formats.input_format.is_32_bit()
                or formats.input_format_B.is_32_bit()
                or formats.output_format.is_32_bit()
            )
        )
    ]


def get_mixed_math_fidelities(formats, mathop):
    """Fidelities either operand's format needs."""
    formats_B = InputOutputFormat(formats.input_format_B, formats.output_format)
    wanted = set(get_valid_math_fidelities(formats, mathop)) | set(
        get_valid_math_fidelities(formats_B, mathop)
    )
    return [fidelity for fidelity in ALL_MATH_FIDELITIES if fidelity in wanted]


# Float32 multiply at LoFi/HiFi2 on Wormhole/Blackhole doubles the Float32 multiply cells of the
# base and broadcast sweeps, which pushes the PR smoke past its time limit. Those cells run in the
# nightly-marked twins; the smoke keeps HiFi3/HiFi4.
FP32_MUL_NIGHTLY_FIDELITIES = (MathFidelity.LoFi, MathFidelity.HiFi2)


def get_eltwise_binary_math_fidelities(formats, mathop, *, nightly=False):
    """The smoke's fidelities, or with nightly=True only the Float32 multiply ones it leaves out."""
    return [
        fidelity
        for fidelity in get_valid_math_fidelities(formats, mathop)
        if (
            formats.input_format == DataFormat.Float32
            and mathop == MathOperation.Elwmul
            and fidelity in FP32_MUL_NIGHTLY_FIDELITIES
        )
        == nightly
    ]


def get_fp32_input_formats(dest_acc):
    """The base sweep's pairs with a Float32 SrcA, for the nightly Float32 multiply twins."""
    return [
        formats
        for formats in _get_valid_formats(dest_acc)
        if formats.input_format == DataFormat.Float32
    ]


def get_per_tile_reconfig(formats, math_fidelity):
    """The reconfig writes formats only, so one fidelity covers it; LoFi leaves it least hidden."""
    if formats in PER_TILE_RECONFIG_FORMATS and math_fidelity == MathFidelity.LoFi:
        return [False, True]
    return [False]


def get_eltwise_binary_math_ops(formats, *, is_perf=False):
    """Int8 is an exact integer add/sub. The base sweeps keep multiply."""
    if formats.input_format == DataFormat.Int8:
        return INT8_MATH_OPS
    return BASE_PERF_MATH_OPS if is_perf else BASE_MATH_OPS


def get_eltwise_binary_transpose(formats):
    """Int8 coverage stays on the non-transposed path used by the integer test."""
    if formats.input_format == DataFormat.Int8:
        return [Transpose.No]
    return [Transpose.Yes, Transpose.No]


def _unique_dimensions(dimensions):
    return [list(dim) for dim in dict.fromkeys(tuple(dim) for dim in dimensions)]


# Fills SrcB past its own tile; one datum reaching math breaks the result.
SRCB_POISON = 1024.0
# Float32 mantissa bits 15..13 (TF32's lowest three) for the SrcB bf16-rounding regression.
SRCB_BF16_ROUND_MASK = 0xE000
SRCB_BF16_ROUND_BITS = 0x8000


def _faces(tile, tile_dimensions):
    """Split one tilized tile into its faces, keyed by (face row, face column)."""
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dimensions)
    face_size = face_r_dim * FACE_C_DIM
    return {
        (fr, fc): tile[
            (fr * num_faces_c_dim + fc)
            * face_size : (fr * num_faces_c_dim + fc + 1)
            * face_size
        ].reshape(face_r_dim, FACE_C_DIM)
        for fr in range(num_faces_r_dim)
        for fc in range(num_faces_c_dim)
    }


def _srcb_own_shape_operands(
    src_B_tilized_flat, tile_cnt, tile_dimensions, tile_dimensions_B
):
    """SrcB tiles of their own shape in SrcA-tile-sized L1 slots, poisoned past each tile.

    Returns the L1 stimuli and, for the broadcast golden, an SrcA-shaped copy of each SrcB tile:
    each SrcB face in the SrcA face at the same position, cut to SrcA's face rows, and poison
    elsewhere.
    """
    size_A = tile_dimensions[0] * tile_dimensions[1]
    size_B = tile_dimensions_B[0] * tile_dimensions_B[1]
    assert size_B <= size_A, "SrcB tile must fit in an SrcA tile slot"
    face_r_dim_A = get_tile_params(tile_dimensions)[0]

    stimuli, golden_view = [], []
    for tile in range(tile_cnt):
        tile_B = src_B_tilized_flat[tile * size_A : tile * size_A + size_B]
        poison = torch.full((size_A - size_B,), SRCB_POISON, dtype=tile_B.dtype)
        stimuli.append(torch.cat([tile_B, poison]))

        view = torch.full((size_A,), SRCB_POISON, dtype=tile_B.dtype)
        faces_A = _faces(view, tile_dimensions)
        for position, face_B in _faces(tile_B, tile_dimensions_B).items():
            if position in faces_A:
                rows = min(face_r_dim_A, face_B.shape[0])
                faces_A[position][:rows] = face_B[:rows]
        golden_view.append(view)
    return torch.cat(stimuli), torch.cat(golden_view)


def get_eltwise_binary_tile_dimensions(transpose_srca, broadcast_type):
    """Functional tile shapes, filtered by transpose and broadcast constraints."""
    if transpose_srca == Transpose.Yes:
        return [[32, 32]]
    if broadcast_type in (BroadcastType.Column, BroadcastType.Row):
        return [td for td in ALL_TILE_DIMENSIONS if td != [32, 16]]
    return ALL_TILE_DIMENSIONS


def get_eltwise_binary_perf_tile_dimensions(transpose_srca, broadcast_type):
    return select_perf_tile_sizes(
        get_eltwise_binary_tile_dimensions(transpose_srca, broadcast_type)
    )


def _dest_full_dimensions(dest_acc, dest_sync, formats, tile_dimensions):
    return generate_perf_input_dimensions(
        dest_acc,
        dest_sync,
        construct_tile_shape(tuple(tile_dimensions)),
    )


def get_eltwise_binary_input_dimensions(
    dest_acc,
    dest_sync,
    formats,
    tile_dimensions,
    *,
    existing_dimensions,
):
    """Keep established matrices and add dest-full tall/wide coverage."""
    tile_rows, tile_cols = tile_dimensions
    divisible_existing = [
        dimensions
        for dimensions in existing_dimensions
        if dimensions[0] % tile_rows == 0 and dimensions[1] % tile_cols == 0
    ]
    return _unique_dimensions(
        divisible_existing
        + _dest_full_dimensions(dest_acc, dest_sync, formats, tile_dimensions)
    )


def get_eltwise_binary_perf_input_dimensions(
    dest_acc, dest_sync, formats, tile_dimensions
):
    return _dest_full_dimensions(dest_acc, dest_sync, formats, tile_dimensions)


def get_eltwise_binary_acc_to_dest(input_dimensions, tile_dimensions):
    """Enable pairwise destination accumulation when at least two tiles exist."""
    tile_rows, tile_cols = tile_dimensions
    tile_count = (input_dimensions[0] // tile_rows) * (input_dimensions[1] // tile_cols)
    return [False, True] if tile_count >= 2 and tile_count % 2 == 0 else [False]


def get_eltwise_binary_perf_acc_to_dest(input_dimensions, tile_dimensions):
    return get_eltwise_binary_acc_to_dest(input_dimensions, tile_dimensions)


def _accumulated_output_dimensions(
    input_dimensions, tile_dimensions, num_tiles_per_accumulation
):
    if num_tiles_per_accumulation == 1:
        return input_dimensions

    tile_rows, tile_cols = tile_dimensions
    input_rt = input_dimensions[0] // tile_rows
    input_ct = input_dimensions[1] // tile_cols
    if input_rt % num_tiles_per_accumulation == 0:
        return [
            input_dimensions[0] // num_tiles_per_accumulation,
            input_dimensions[1],
        ]
    if input_ct % num_tiles_per_accumulation == 0:
        return [
            input_dimensions[0],
            input_dimensions[1] // num_tiles_per_accumulation,
        ]
    raise ValueError(
        f"Input dimensions {input_dimensions} contain a tile count that cannot "
        f"be grouped by {num_tiles_per_accumulation}"
    )


def _fp32_dest_pair(formats):
    """Pairs the dest_acc=Yes sweep keeps: Float32 on either side."""
    return (
        formats.input_format == DataFormat.Float32
        or formats.output_format == DataFormat.Float32
    )


def _get_valid_formats(dest_acc):
    """Valid pairs for this dest_acc, minus the ones the packer cannot do."""
    all_formats = input_output_formats(
        [
            DataFormat.Bfp4_b,
            DataFormat.Bfp8_b,
            DataFormat.Float16_b,
            DataFormat.Float32,
        ],
        same=False,
    )
    selected = []
    for formats in all_formats:
        if dest_acc not in get_valid_dest_accumulation_modes(formats):
            continue
        if dest_acc == DestAccumulation.Yes:
            if _fp32_dest_pair(formats) or is_format_combination_outlier(
                formats.input_format, formats.output_format, DestAccumulation.No
            ):
                selected.append(formats)
            continue
        if formats.output_format != DataFormat.Float32:
            selected.append(formats)
    if dest_acc == DestAccumulation.Yes:
        # 16-bit I/O with a 32-bit Dest; Quasar sweeps it too.
        pair = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
        if pair not in selected:
            selected.append(pair)
        selected.extend(INT8_FORMATS)
    return selected


def get_bfp4_formats():
    return [
        formats
        for formats in input_output_formats(
            [
                DataFormat.Bfp4_b,
                DataFormat.Float16_b,
                DataFormat.Bfp8_b,
                DataFormat.Float32,
            ]
        )
        if formats.input_format == DataFormat.Bfp4_b
    ]


def _run_eltwise_binary_test(
    dest_acc,
    dest_sync,
    unpack_to_dest,
    formats,
    broadcast_type,
    mathop,
    math_fidelity,
    transpose_srca,
    input_dimensions,
    tile_dimensions,
    acc_to_dest,
    *,
    tile_dimensions_B=None,
    srcb_bf16_round_bits=False,
    per_tile_reconfig=False,
    match_per_face_handoff=False,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    if transpose_srca == Transpose.Yes and broadcast_type == BroadcastType.Scalar:
        pytest.skip("SrcA transpose is not supported with scalar broadcast")

    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dimensions)
    num_faces = num_faces_r_dim * num_faces_c_dim
    # SrcB takes SrcA's shape unless tile_dimensions_B gives it its own.
    face_r_dim_B, num_faces_r_dim_B, num_faces_c_dim_B = get_tile_params(
        tile_dimensions_B or tile_dimensions
    )

    tile_rows, tile_cols = tile_dimensions
    tile_cnt_A = (input_dimensions[0] // tile_rows) * (input_dimensions[1] // tile_cols)
    tile_cnt_B = tile_cnt_A
    num_tiles_per_accumulation = 2 if acc_to_dest else 1
    tile_cnt_output = tile_cnt_A // num_tiles_per_accumulation
    output_dimensions = _accumulated_output_dimensions(
        input_dimensions, tile_dimensions, num_tiles_per_accumulation
    )

    # Generate stimuli with correct face dimensions for smaller tiles
    src_A, _, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format_B,
        input_dimensions_B=input_dimensions,
        tile_dimensions=tile_dimensions,
    )
    mixed_formats = formats.input_format_B != formats.input_format
    mixed_fp32_srcb = mixed_formats and formats.input_format_B == DataFormat.Float32
    # Blackhole only for now. Wormhole keeps the default tolerance for Float32 x Float32 until a
    # Wormhole run across fidelities, acc_to_dest, transpose and broadcast (HiFi4 repeated, for
    # the HiFi4 + fp32 Dest issue #38306) confirms these budgets there.
    # 32-bit Dest only: the golden sums the phases in fp32, and a 16-bit Dest rounds every phase.
    fp32_operands = (
        get_chip_architecture() == ChipArchitecture.BLACKHOLE
        and dest_acc == DestAccumulation.Yes
        and formats.input_format == DataFormat.Float32
        and formats.input_format_B == DataFormat.Float32
        and formats.output_format in (DataFormat.Float32, DataFormat.Float16_b)
    )
    if srcb_bf16_round_bits:
        # Set the TF32 mantissa's three bits below bf16 to 0b100 and keep the random bits
        # under them: SrcB is never on the bf16 grid, and rounding it to bf16 would carry into
        # the bits the fidelity phases read.
        src_B = (
            (src_B.view(torch.int32) & ~SRCB_BF16_ROUND_MASK) | SRCB_BF16_ROUND_BITS
        ).view(torch.float32)
    elif mixed_fp32_srcb and mathop != MathOperation.Elwmul:
        # SrcB holds TF32 and the add/sub golden uses the Float32 operand as is: TF32-exact
        # stimuli keep it equal to what the FPU reads. The multiply golden truncates SrcB to
        # TF32 itself, so Elwmul keeps the random low bits.
        src_B = (src_B.view(torch.int32) & ~0x1FFF).view(torch.float32)
    int8_inputs = formats.input_format == DataFormat.Int8
    if int8_inputs:
        # Keep values in range so Int8 add/sub can be compared exactly.
        src_A = (src_A % 101) - 50
        src_B = (src_B % 101) - 50

    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        output_dimensions,
        tile_dimensions,
        BlocksCalculationAlgorithm.Standard,
    )
    input_num_tiles_in_block = num_tiles_in_block * num_tiles_per_accumulation

    binary_golden = get_golden_generator(EltwiseBinaryGolden)

    src_A_tilized = tilize_block(
        src_A,
        dimensions=input_dimensions,
        stimuli_format=formats.input_format,
        num_faces=num_faces,
        tile_dimensions=tile_dimensions,
        face_r_dim=face_r_dim,
    )
    src_B_tilized = tilize_block(
        src_B,
        dimensions=input_dimensions,
        stimuli_format=formats.input_format_B,
        num_faces=num_faces,
        tile_dimensions=tile_dimensions,
        face_r_dim=face_r_dim,
    )

    src_A_tilized_flat = src_A_tilized.flatten()
    src_B_tilized_flat = src_B_tilized.flatten()

    stimuli_A = src_A_tilized_flat
    stimuli_B = src_B_tilized_flat
    golden_src_B = src_B_tilized_flat
    if tile_dimensions_B is not None:
        stimuli_B, golden_src_B = _srcb_own_shape_operands(
            src_B_tilized_flat, tile_cnt_B, tile_dimensions, tile_dimensions_B
        )

    # Prepare golden src_A: apply tile-level transpose if enabled
    # Hardware does transpose_faces then transpose_within_faces during unpack
    golden_src_A = src_A_tilized_flat
    if transpose_srca == Transpose.Yes and tile_dimensions == [16, 16]:
        # TransposeGolden takes 32x32 tiles only; one face has no face order to transpose.
        assert not formats.input_format.is_block_float()
        golden_src_A = (
            src_A_tilized_flat.reshape(-1, face_r_dim, FACE_C_DIM)
            .transpose(1, 2)
            .flatten()
        )
    elif transpose_srca == Transpose.Yes:
        transpose_golden = get_golden_generator(TransposeGolden)
        # Apply face transpose — also quantizes BFP formats to float16_b
        golden_src_A = transpose_golden.transpose_faces_multi_tile(
            src_A,
            formats.input_format,
            num_tiles=tile_cnt_A,
            tilize=True,
            untilize=False,
            input_dimensions=tuple(input_dimensions),
        )
        # Apply within-face transpose on already-quantized data.
        # Use Float32 to match hardware source register precision (TF32)
        # and avoid double-quantization — hardware only quantizes once
        # during unpack, then transposes at full precision.
        golden_src_A = transpose_golden.transpose_within_faces_multi_tile(
            golden_src_A,
            (
                DataFormat.Float16_b
                if formats.input_format.is_block_float()
                else formats.input_format
            ),
            num_tiles=tile_cnt_A,
            tilize=False,
            untilize=False,
            input_dimensions=tuple(input_dimensions),
        )

    # Prepare golden src_B: apply broadcast if enabled
    if broadcast_type != BroadcastType.None_:
        broadcast_golden = get_golden_generator(BroadcastGolden)
        golden_src_B = broadcast_golden(
            broadcast_type,
            golden_src_B,
            formats.input_format_B,
            num_faces=num_faces,
            tile_cnt=tile_cnt_A,
            face_r_dim=face_r_dim,
        )

    # Transpose and broadcast already quantized a block-float operand to Float16_b; any other
    # operand keeps its own format, so the golden masks what the source register holds.
    def _prepared_format(fmt):
        return DataFormat.Float16_b if fmt.is_block_float() else fmt

    golden_input_format_A = (
        _prepared_format(formats.input_format)
        if transpose_srca == Transpose.Yes
        else formats.input_format
    )
    golden_input_format_B = (
        _prepared_format(formats.input_format_B)
        if broadcast_type != BroadcastType.None_
        else formats.input_format_B
    )
    golden_tensor = binary_golden(
        mathop,
        golden_src_A,
        golden_src_B,
        formats.output_format,
        math_fidelity,
        input_format=golden_input_format_A,
        input_format_B=golden_input_format_B,
        acc_to_dest=acc_to_dest,
        tile_shape=construct_tile_shape(tuple(tile_dimensions)),
        num_tiles_per_accumulation=num_tiles_per_accumulation,
        dest_acc=dest_acc,
    )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    test_config_kwargs = {
        "test_name": "sources/eltwise_binary_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_FIDELITY(math_fidelity),
            BROADCAST_TYPE(broadcast_type),
            MATH_OP(mathop=mathop),
            DEST_SYNC(dest_sync),
            REUSE_DEST_TYPE(reuse_dest_type=EltwiseBinaryReuseDestType.NONE),
            ACC_TO_DEST(acc_to_dest),
            # Direct indexing is a Quasar-only feature; recorded as off so the perf CSV carries
            # the same column as the Quasar side.
            ENABLE_DIRECT_INDEXING(False),
        ]
        + ([PER_OPERAND_SRC_FORMATS()] if mixed_formats else [])
        + [PER_TILE_RECONFIG(per_tile_reconfig)],
        "runtimes": [
            generate_input_dim(
                input_dimensions,
                input_dimensions,
                tile_dimensions=tile_dimensions,
            ),
            UNPACK_TRANS_FACES(transpose_srca),
            UNPACK_TRANS_WITHIN_FACE(transpose_srca),
            TILE_COUNT(tile_cnt_A),
            NUM_TILES_IN_BLOCK(
                num_tiles_in_block,
                input_num_tiles_in_block=input_num_tiles_in_block,
                output_num_tiles_in_block=num_tiles_in_block,
            ),
            NUM_BLOCKS(
                num_blocks,
                input_num_blocks=num_blocks,
                output_num_blocks=num_blocks,
            ),
            IN_FACE_DIMS(face_r_dim, FACE_C_DIM, face_r_dim_B, FACE_C_DIM),
            NUM_FACES_R_DIM(num_faces_r_dim, num_faces_r_dim_B),
            NUM_FACES_C_DIM(num_faces_c_dim, num_faces_c_dim_B),
            TEST_FACE_DIMS(face_r_dim=face_r_dim),
        ],
        "variant_stimuli": StimuliConfig(
            stimuli_A,
            formats.input_format,
            stimuli_B,
            formats.input_format_B,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_output,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": unpack_to_dest,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    per_face = None
    if match_per_face_handoff:
        per_face = create_test_or_perf_config(
            is_perf=False,
            run_types=run_types,
            test_config_kwargs={
                **test_config_kwargs,
                "templates": test_config_kwargs["templates"] + [PER_FACE_HANDOFF()],
            },
        )
        # Build both first: under --compile-producer `run()` skips once the first variant is built.
        configuration.prepare()
        per_face.prepare()

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)
    if per_face is not None:
        per_face_tensor = result_tensor(
            per_face.run().result, formats.output_format, golden_tensor
        )
        assert torch.equal(
            res_tensor, per_face_tensor
        ), "Per-tile and per-face source hand-off gave different results"

    check_kwargs = {"print_errors": False} if int8_inputs else {}
    if (
        mixed_formats
        and formats.output_format == DataFormat.Float32
        and mathop in (MathOperation.Elwadd, MathOperation.Elwsub)
    ):
        # Tight enough to tell which SrcB format math was configured with.
        check_kwargs = {"custom_atol": MIXED_FP32_ADD_ATOL, "custom_rtol": 0}
    elif mathop == MathOperation.Elwmul and (mixed_fp32_srcb or fp32_operands):
        check_kwargs = {
            "max_ulp": fp32_mul_max_ulp(
                formats.output_format, acc_to_dest, math_fidelity
            )
        }
    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        **check_kwargs,
    ), "Assert against golden failed"


@parametrize(
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    dest_sync=[DestSync.Half],
    unpack_to_dest=[False],
    formats=lambda dest_acc: _get_valid_formats(dest_acc),
    mathop=lambda formats: get_eltwise_binary_math_ops(formats),
    math_fidelity=lambda formats, mathop: get_eltwise_binary_math_fidelities(
        formats, mathop
    ),
    transpose_srca=get_eltwise_binary_transpose,
    tile_dimensions=lambda transpose_srca: get_eltwise_binary_tile_dimensions(
        transpose_srca, BroadcastType.None_
    ),
    input_dimensions=lambda dest_acc, dest_sync, formats, tile_dimensions: get_eltwise_binary_input_dimensions(
        dest_acc,
        dest_sync,
        formats,
        tile_dimensions,
        existing_dimensions=[[256, 32]],
    ),
    acc_to_dest=get_eltwise_binary_acc_to_dest,
)
def test_eltwise_binary(
    dest_acc,
    dest_sync,
    unpack_to_dest,
    formats,
    mathop,
    math_fidelity,
    transpose_srca,
    input_dimensions,
    tile_dimensions,
    acc_to_dest,
):
    _run_eltwise_binary_test(
        dest_acc,
        dest_sync,
        unpack_to_dest,
        formats,
        BroadcastType.None_,
        mathop,
        math_fidelity,
        transpose_srca,
        input_dimensions,
        tile_dimensions,
        acc_to_dest,
    )


# Float32 multiply at LoFi/HiFi2 runs nightly; see FP32_MUL_NIGHTLY_FIDELITIES.
@pytest.mark.nightly
@parametrize(
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    dest_sync=[DestSync.Half],
    unpack_to_dest=[False],
    formats=get_fp32_input_formats,
    mathop=[MathOperation.Elwmul],
    math_fidelity=lambda formats, mathop: get_eltwise_binary_math_fidelities(
        formats, mathop, nightly=True
    ),
    transpose_srca=get_eltwise_binary_transpose,
    tile_dimensions=lambda transpose_srca: get_eltwise_binary_tile_dimensions(
        transpose_srca, BroadcastType.None_
    ),
    input_dimensions=lambda dest_acc, dest_sync, formats, tile_dimensions: get_eltwise_binary_input_dimensions(
        dest_acc,
        dest_sync,
        formats,
        tile_dimensions,
        existing_dimensions=[[256, 32]],
    ),
    acc_to_dest=get_eltwise_binary_acc_to_dest,
)
def test_eltwise_binary_fp32_mul_low_fidelity(
    dest_acc,
    dest_sync,
    unpack_to_dest,
    formats,
    mathop,
    math_fidelity,
    transpose_srca,
    input_dimensions,
    tile_dimensions,
    acc_to_dest,
):
    _run_eltwise_binary_test(
        dest_acc,
        dest_sync,
        unpack_to_dest,
        formats,
        BroadcastType.None_,
        mathop,
        math_fidelity,
        transpose_srca,
        input_dimensions,
        tile_dimensions,
        acc_to_dest,
    )


@parametrize(
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_format_B=MIXED_INPUT_FORMATS_B,
    formats=get_mixed_input_formats,
    mathop=lambda formats: get_eltwise_binary_math_ops(formats),
    math_fidelity=lambda formats, mathop: get_mixed_math_fidelities(formats, mathop),
    transpose_srca=get_eltwise_binary_transpose,
    tile_dimensions=lambda transpose_srca: get_eltwise_binary_tile_dimensions(
        transpose_srca, BroadcastType.None_
    ),
    input_dimensions=lambda dest_acc, formats, tile_dimensions: get_eltwise_binary_input_dimensions(
        dest_acc,
        DestSync.Half,
        formats,
        tile_dimensions,
        existing_dimensions=[[256, 32]],
    ),
    acc_to_dest=get_eltwise_binary_acc_to_dest,
    per_tile_reconfig=get_per_tile_reconfig,
)
def test_eltwise_binary_mixed_formats(
    dest_acc,
    input_format_B,
    formats,
    mathop,
    math_fidelity,
    transpose_srca,
    input_dimensions,
    tile_dimensions,
    acc_to_dest,
    per_tile_reconfig,
):
    _run_eltwise_binary_test(
        dest_acc,
        DestSync.Half,
        False,
        formats,
        BroadcastType.None_,
        mathop,
        math_fidelity,
        transpose_srca,
        input_dimensions,
        tile_dimensions,
        acc_to_dest,
        per_tile_reconfig=per_tile_reconfig,
    )


@skip_for_wormhole
@skip_for_quasar
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float16, DataFormat.Float16),
    ],
    mathop=BASE_MATH_OPS,
    math_fidelity=lambda mathop: (
        ALL_MATH_FIDELITIES if mathop == MathOperation.Elwmul else [MathFidelity.LoFi]
    ),
    transpose_srca=[Transpose.No, Transpose.Yes],
    tile_dimensions=[[32, 32], [16, 16]],
    acc_to_dest=[False, True],
)
def test_eltwise_binary_per_tile_handoff(
    formats, mathop, math_fidelity, transpose_srca, tile_dimensions, acc_to_dest
):
    """Blackhole's per-tile source hand-off gives the per-face one's exact result.

    The golden tolerance is wide enough to pass with a fidelity phase missing; bit equality is
    not. The fourth HiFi4 phase is below half a bf16 step, so only the Float16 Dest shows it.
    The 16x16 tiles unpack several one-face tiles after one init, so a face counter that is
    not reset between tiles reads the wrong face.
    """
    _run_eltwise_binary_test(
        dest_acc=DestAccumulation.No,
        dest_sync=DestSync.Half,
        unpack_to_dest=False,
        formats=formats,
        broadcast_type=BroadcastType.None_,
        mathop=mathop,
        math_fidelity=math_fidelity,
        transpose_srca=transpose_srca,
        input_dimensions=[8 * tile_dimensions[0], tile_dimensions[1]],
        tile_dimensions=tile_dimensions,
        acc_to_dest=acc_to_dest,
        match_per_face_handoff=True,
    )


@parametrize(
    formats=[
        formats
        for formats in MIXED_INPUT_FORMATS
        if formats.input_format_B == DataFormat.Float32
    ],
    math_fidelity=ALL_MATH_FIDELITIES,
)
def test_eltwise_binary_mixed_fp32_srcb_bf16_round_bits(formats, math_fidelity):
    """Float16_b x Float32 multiply with SrcB bits a bf16 rounding would change.

    Functional-only regression: the FPU reads the Float32 SrcB as truncated TF32 in every
    fidelity phase. A golden that rounds SrcB to bf16 misses those bits.
    """
    _run_eltwise_binary_test(
        dest_acc=DestAccumulation.Yes,
        dest_sync=DestSync.Half,
        unpack_to_dest=False,
        formats=formats,
        broadcast_type=BroadcastType.None_,
        mathop=MathOperation.Elwmul,
        math_fidelity=math_fidelity,
        transpose_srca=Transpose.No,
        input_dimensions=[64, 32],
        tile_dimensions=[32, 32],
        acc_to_dest=False,
        srcb_bf16_round_bits=True,
    )


@parametrize(
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    dest_sync=[DestSync.Half],
    unpack_to_dest=[False],
    formats=get_bfp4_formats(),
    math_fidelity=lambda formats: get_valid_math_fidelities(formats),
    transpose_srca=Transpose.No,
    mathop=BFP4_MATH_OPS,
    tile_dimensions=lambda transpose_srca: get_eltwise_binary_tile_dimensions(
        transpose_srca, BroadcastType.None_
    ),
    input_dimensions=lambda dest_acc, dest_sync, formats, tile_dimensions: get_eltwise_binary_input_dimensions(
        dest_acc,
        dest_sync,
        formats,
        tile_dimensions,
        existing_dimensions=[[32, 32], [64, 32], [32, 64], [256, 32]],
    ),
    acc_to_dest=get_eltwise_binary_acc_to_dest,
)
def test_eltwise_binary_bfp4_b(
    dest_acc,
    dest_sync,
    unpack_to_dest,
    formats,
    math_fidelity,
    transpose_srca,
    mathop,
    input_dimensions,
    tile_dimensions,
    acc_to_dest,
):
    return _run_eltwise_binary_test(
        dest_acc,
        dest_sync,
        unpack_to_dest,
        formats,
        BroadcastType.None_,
        mathop,
        math_fidelity,
        transpose_srca,
        input_dimensions,
        tile_dimensions,
        acc_to_dest,
    )
