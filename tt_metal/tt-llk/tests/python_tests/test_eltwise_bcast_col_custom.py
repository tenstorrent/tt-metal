# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import logging
from dataclasses import dataclass

import pytest
import torch
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    BroadcastGolden,
    EltwiseBinaryGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    BroadcastType,
    DestAccumulation,
    DestSync,
    EltwiseBinaryReuseDestType,
    MathFidelity,
    MathOperation,
    PerfRunType,
    Transpose,
    format_dict,
)
from helpers.param_config import (
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    max_dest_tiles,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    ACC_TO_DEST,
    BROADCAST_TYPE,
    DEST_SYNC,
    IN_FACE_DIMS,
    INPUT_DIMENSIONS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATH_OP,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    PERF_RUN_TYPE,
    REUSE_DEST_TYPE,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
    TemplateParameter,
    generate_input_dim,
)
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    FACE_C_DIM,
    get_tile_params,
)
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import passed_test, result_tensor

logger = logging.getLogger(__name__)


@dataclass
class CT_DIM(TemplateParameter):
    ct_dim: int

    def convert_to_cpp(self) -> str:
        return f"constexpr std::uint32_t CT_DIM = {self.ct_dim};"


@dataclass
class PRESERVE_SRC_ZERO_FLAG(TemplateParameter):
    """Math sets the Src zero flag to keep before the custom init, as a preceding copy_init does."""

    bcast_preserve: bool = False

    def convert_to_cpp(self) -> str:
        return f"constexpr bool PRESERVE_SRC_ZERO_FLAG = {str(self.bcast_preserve).lower()};"


@dataclass
class BCAST_COL_COMPENSATED(TemplateParameter):
    """Math runs LayerNorm Welford's compensated subtraction instead of the reuse op."""

    bcast_compensated: bool = False

    def convert_to_cpp(self) -> str:
        return f"constexpr bool COMPENSATED = {str(self.bcast_compensated).lower()};"


@dataclass
class BCAST_COL_REINIT_PER_BLOCK(TemplateParameter):
    """Unpack and math re-run their inits once per dest section inside TILE_LOOP."""

    bcast_reinit_per_block: bool = False

    def convert_to_cpp(self) -> str:
        return f"constexpr bool REINIT_PER_BLOCK = {str(self.bcast_reinit_per_block).lower()};"


# Tile shape of the srcA operand: 32x32 is a full tile (num_faces=4), 16x32 a "tiny tile" (one
# face-row, num_faces=2). Shared with the perf module so the two sweeps stay aligned.
BCAST_COL_CUSTOM_TILE_DIMENSIONS = [[32, 32], [16, 32]]
# (ct_dim, num_blocks, rows_per_section): rows_per_section tile rows of ct_dim column tiles per
# dest section, num_blocks sections. The multi-block shapes fill a half-sync section (8 tiles at
# dest_acc=No, 4 at Yes) and span four, so each section is reused and dest bank switching and the
# section clear are exercised at both Dest widths. The two-row shapes are SDPA's softmax sub block
# (sbh=2 rows of sbw tiles in one section): row r subtracts srcB tile r into dest slots from
# r * ct_dim. Production issues them only for SUB, so MUL keeps one row per section.
BCAST_COL_CUSTOM_BLOCK_SHAPES = (
    [(ct_dim, 1, 1) for ct_dim in range(1, 9)]
    + [(4, 4, 1), (8, 4, 1)]
    + [(2, 1, 2), (4, 1, 2)]
)


def get_bcast_col_custom_block_shapes(dest_acc, mathop):
    """The shapes whose blocks fill at most one dest section, and a multi-block shape only when
    it fills the section (the split the harness derives). dest_acc=No keeps (8, 4, 1) and both
    two-row shapes; dest_acc=Yes halves the section to 4 tiles, which drops sections above 4
    tiles and keeps (4, 4, 1) and (2, 1, 2)."""
    capacity = max_dest_tiles(dest_acc, DestSync.Half)
    return [
        (ct_dim, num_blocks, rows)
        for ct_dim, num_blocks, rows in BCAST_COL_CUSTOM_BLOCK_SHAPES
        if ct_dim * rows <= capacity
        and (num_blocks == 1 or ct_dim * rows == capacity)
        and (rows == 1 or mathop == MathOperation.Elwsub)
    ]


def get_bcast_col_custom_ct_dims(mathop, dest_acc):
    return list(
        dict.fromkeys(
            ct_dim
            for ct_dim, _, _ in get_bcast_col_custom_block_shapes(dest_acc, mathop)
        )
    )


def get_bcast_col_custom_num_blocks(mathop, dest_acc, ct_dim):
    return list(
        dict.fromkeys(
            num_blocks
            for ct, num_blocks, _ in get_bcast_col_custom_block_shapes(dest_acc, mathop)
            if ct == ct_dim
        )
    )


def get_bcast_col_custom_rows_per_section(mathop, dest_acc, ct_dim, num_blocks):
    return [
        rows
        for ct, nb, rows in get_bcast_col_custom_block_shapes(dest_acc, mathop)
        if (ct, nb) == (ct_dim, num_blocks)
    ]


def get_bcast_col_custom_compensated(mathop):
    """The compensated op is a subtraction (LayerNorm Welford's x - mean)."""
    return [False, True] if mathop == MathOperation.Elwsub else [False]


def get_bcast_col_custom_dest_accs(formats, compensated):
    """Float32 operands and the compensated op need a 32-bit Dest (its MOVB2D seed writes
    32-bit rows; production requires fp32 dest); Float16_b otherwise runs at both widths.
    """
    if compensated or formats.input_format == DataFormat.Float32:
        return [DestAccumulation.Yes]
    return [DestAccumulation.No, DestAccumulation.Yes]


def get_bcast_col_custom_tile_dimensions(compensated):
    """The compensated op reads its split statistic from faces 1 and 3, so it needs 32x32 tiles."""
    return [[32, 32]] if compensated else BCAST_COL_CUSTOM_TILE_DIMENSIONS


def get_bcast_col_custom_reinit_per_block(
    mathop, compensated, num_blocks, rows_per_section
):
    """Re-init per dest section where production does: SDPA's SUB block (several rows or
    sections) and LayerNorm's compensated block. Elsewhere the inits stay in INIT."""
    if mathop == MathOperation.Elwsub and (
        compensated or num_blocks > 1 or rows_per_section > 1
    ):
        return [False, True]
    return [False]


# Float16_b at both Dest widths, plus Float32 in and out at dest_acc=Yes (32-bit SrcA/SrcB unpack).
BCAST_COL_CUSTOM_FORMATS = input_output_formats([DataFormat.Float16_b]) + (
    input_output_formats([DataFormat.Float32], same=True)
)


_CPP_SOURCE = "sources/eltwise_bcast_col_custom_test.cpp"

# srcB columns of the compensated op's split statistic: the anchor in the first column of the
# left faces (0/2) and anchor - mean in the first column of the right faces (1/3).
STAT_ANCHOR_COL = 0
STAT_ANCHOR_MINUS_MEAN_COL = FACE_C_DIM

# The Float32 -> Tf32 unpack into SrcA/SrcB keeps 10 of the 23 mantissa bits and truncates the rest.
TF32_MANTISSA_BITS = 10
TF32_DROPPED_BITS = 23 - TF32_MANTISSA_BITS
# The compensated op's srcA sits within this many TF32 steps of the row's anchor.
TF32_CANCELLATION_STEPS = 16


def _truncate_to_tf32(values):
    """What the Float32 -> Tf32 unpack leaves of each value."""
    mask = ~((1 << TF32_DROPPED_BITS) - 1)
    return (values.to(torch.float32).view(torch.int32) & mask).view(torch.float32)


def tf32_exact_sub_operands(
    input_dimensions_A, input_dimensions_B, compensated, seed=0
):
    """Float32 SUB operands whose result is exact from TF32 sources but not from 16-bit ones.

    Each row gets a sign and a binade 2^e. Its srcA values and srcB values are
    sign * (1 + k / 2^10) * 2^e for a random 10-bit k, so A - anchor is an integer multiple
    below 2^10 of the row's TF32 step 2^(e - 10). For the compensated op, srcA sits within
    TF32_CANCELLATION_STEPS steps of the anchor (the cancellation Welford guards against) and
    the correction is a signed multiple of the same step with 9 or 10 significant bits. Every
    partial result is then an integer below 2^11 times the step, exact in TF32 and in the
    Float32 Dest, so the result must match the golden bit for bit. A Float16_b unpack keeps
    7 mantissa bits and moves most results by whole TF32 steps. Every value also carries
    random bits below its TF32 mantissa, which the unpack must truncate.
    """
    generator = torch.Generator().manual_seed(seed)
    rows = input_dimensions_A[0]
    one = 1 << TF32_MANTISSA_BITS

    def randint(low, high, shape):
        return torch.randint(low, high, shape, generator=generator).double()

    exponent = randint(-8, 9, (rows, 1))
    step = torch.pow(2.0, exponent - TF32_MANTISSA_BITS)
    sign = torch.where(torch.rand((rows, 1), generator=generator) < 0.5, -1.0, 1.0)
    sign = sign.double()

    src_B = sign * (one + randint(0, one, (rows, input_dimensions_B[1]))) * step
    anchor_k = src_B[:, STAT_ANCHOR_COL : STAT_ANCHOR_COL + 1] / (sign * step) - one
    if compensated:
        offset = randint(
            -TF32_CANCELLATION_STEPS,
            TF32_CANCELLATION_STEPS + 1,
            (rows, input_dimensions_A[1]),
        )
        src_A = sign * (one + (anchor_k + offset).clamp(0, one - 1)) * step
        correction_sign = torch.where(
            torch.rand((rows,), generator=generator) < 0.5, -1.0, 1.0
        )
        src_B[:, STAT_ANCHOR_MINUS_MEAN_COL] = (
            correction_sign.double() * randint(one // 4, one, (rows,)) * step[:, 0]
        )
    else:
        src_A = sign * (one + randint(0, one, tuple(input_dimensions_A))) * step

    def with_sub_tf32_bits(values):
        bits = values.to(torch.float32).view(torch.int32)
        noise = torch.randint(
            0,
            1 << TF32_DROPPED_BITS,
            bits.shape,
            generator=generator,
            dtype=torch.int32,
        )
        return (bits | noise).view(torch.float32).flatten()

    return with_sub_tf32_bits(src_A), with_sub_tf32_bits(src_B)


def create_eltwise_bcast_col_custom_config(
    formats,
    mathop,
    dest_acc,
    math_fidelity,
    broadcast_type,
    ct_dim,
    tile_count,
    variant_stimuli,
    *,
    loop_factor=1,
    is_perf=False,
    run_types=None,
    preserve_src_zero_flag=False,
    num_faces=None,
    face_r_dim=None,
    num_blocks=None,
    num_tiles_in_block=None,
    rows_per_section=1,
    compensated=False,
    reinit_per_block=False,
):
    """Build the shared functional/performance bcast-column configuration."""
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]
    if not is_perf and run_types != [PerfRunType.L1_TO_L1]:
        raise ValueError("Functional bcast-column runs only support L1_TO_L1")
    if not is_perf and loop_factor != 1:
        raise ValueError("Functional bcast-column runs require loop_factor=1")
    geometry = (num_faces, face_r_dim, num_blocks, num_tiles_in_block)
    if None in geometry:
        raise ValueError("Bcast-column geometry is incomplete")

    templates = [
        MATH_FIDELITY(math_fidelity),
        MATH_OP(mathop=mathop),
        BROADCAST_TYPE(broadcast_type),
        CT_DIM(ct_dim),
        # BLOCK_RT_DIM is the kernel's tile rows per dest section.
        INPUT_DIMENSIONS(
            full_rt_dim=rows_per_section,
            full_ct_dim=ct_dim,
            block_ct_dim=ct_dim,
            block_rt_dim=rows_per_section,
        ),
        PRESERVE_SRC_ZERO_FLAG(preserve_src_zero_flag),
        BCAST_COL_COMPENSATED(compensated),
        BCAST_COL_REINIT_PER_BLOCK(reinit_per_block),
    ]
    runtimes = [
        TILE_COUNT(tile_count),
        LOOP_FACTOR(loop_factor),
        NUM_FACES(num_faces, num_faces, num_faces),
        TEST_FACE_DIMS(face_r_dim),
        NUM_BLOCKS(num_blocks),
        NUM_TILES_IN_BLOCK(num_tiles_in_block),
    ]

    return create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs={
            "test_name": _CPP_SOURCE,
            "formats": formats,
            "templates": templates,
            "runtimes": runtimes,
            "variant_stimuli": variant_stimuli,
            "dest_acc": dest_acc,
        },
    )


def _canonical_bcast_col_config(
    formats,
    mathop,
    math_fidelity,
    dest_acc,
    src_A_tilized,
    src_B_tilized,
    input_dimensions_A,
    tile_dims,
    num_blocks,
    num_tiles_in_block,
):
    """Run the canonical ``_llk_math_eltwise_binary_<op, COL>`` kernel on the same tilized operands
    and return its raw (tilized) result; the canonical unpack reads one srcB tile per srcA tile, so the
    single srcB tile is repeated ct_dim times."""
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dims)
    num_faces = num_faces_r_dim * num_faces_c_dim
    ct_dim = input_dimensions_A[1] // tile_dims[1]
    configuration = TestConfig(
        "sources/eltwise_binary_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            BROADCAST_TYPE(BroadcastType.Column),
            MATH_OP(mathop=mathop),
            DEST_SYNC(DestSync.Half),
            REUSE_DEST_TYPE(reuse_dest_type=EltwiseBinaryReuseDestType.NONE),
            ACC_TO_DEST(False),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
        ],
        runtimes=[
            generate_input_dim(
                input_dimensions_A, input_dimensions_A, tile_dimensions=tile_dims
            ),
            UNPACK_TRANS_FACES(Transpose.No),
            UNPACK_TRANS_WITHIN_FACE(Transpose.No),
            TILE_COUNT(ct_dim),
            NUM_TILES_IN_BLOCK(
                num_tiles_in_block,
                input_num_tiles_in_block=num_tiles_in_block,
                output_num_tiles_in_block=num_tiles_in_block,
            ),
            NUM_BLOCKS(
                num_blocks, input_num_blocks=num_blocks, output_num_blocks=num_blocks
            ),
            IN_FACE_DIMS(face_r_dim, FACE_C_DIM, face_r_dim, FACE_C_DIM),
            NUM_FACES_R_DIM(num_faces_r_dim, num_faces_r_dim),
            NUM_FACES_C_DIM(num_faces_c_dim, num_faces_c_dim),
            TEST_FACE_DIMS(face_r_dim=face_r_dim),
            LOOP_FACTOR(1),
        ],
        variant_stimuli=StimuliConfig(
            src_A_tilized,
            formats.input_format,
            src_B_tilized.repeat(ct_dim),
            formats.input_format,
            formats.output_format,
            tile_count_A=ct_dim,
            tile_count_B=ct_dim,
            tile_count_res=ct_dim,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
            tile_dimensions=tile_dims,
            use_dense_tile_dimensions=True,
        ),
        dest_acc=dest_acc,
    )
    return configuration


def _run_eltwise_bcast_col_custom(
    formats,
    mathop,
    dest_acc,
    math_fidelity,
    broadcast_type,
    tile_dimensions,
    ct_dim,
    num_blocks,
    rows_per_section,
    *,
    compensated=False,
    reinit_per_block=False,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    if mathop != MathOperation.Elwmul and math_fidelity != MathFidelity.LoFi:
        pytest.skip("Fidelity does not affect Elwadd and Elwsub operations")
    # The MUL instantiation of the blocked bcast-col reuse scaffold exists only on Blackhole
    # (Wormhole has just the SUB-named wrapper).
    if (
        mathop == MathOperation.Elwmul
        and get_chip_architecture() != ChipArchitecture.BLACKHOLE
    ):
        pytest.skip("MUL bcast-col reuse scaffold is Blackhole-only")

    tile_dims = list(tile_dimensions)
    tile_rows = tile_dims[0]
    # rows_per_section tile rows; srcB holds one column tile per row.
    input_dimensions_A = [rows_per_section * tile_rows, ct_dim * num_blocks * 32]
    input_dimensions_B = [rows_per_section * tile_rows, 32]

    # 32x32 tile => num_faces=4, 16x32 tiny tile => num_faces=2.
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dims)
    num_faces = num_faces_r_dim * num_faces_c_dim

    full_ct_dim = input_dimensions_A[1] // 32
    logger.info(
        "Running full_ct_dim=%d  srcA=%s  srcB=%s  num_faces=%d  face_r_dim=%d",
        full_ct_dim,
        input_dimensions_A,
        input_dimensions_B,
        num_faces,
        face_r_dim,
    )

    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions_A,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions_B,
        tile_dimensions=tile_dims,
    )
    # Float32 SUB: operands that expose a source register narrower than TF32.
    tf32_exact_sub = (
        formats.input_format == DataFormat.Float32 and mathop == MathOperation.Elwsub
    )
    if tf32_exact_sub:
        src_A, src_B = tf32_exact_sub_operands(
            input_dimensions_A, input_dimensions_B, compensated
        )

    src_A_tilized = tilize_block(
        src_A,
        input_dimensions_A,
        formats.input_format,
        num_faces=num_faces,
        tile_dimensions=tile_dims,
        face_r_dim=face_r_dim,
    ).flatten()
    src_B_tilized = tilize_block(
        src_B,
        input_dimensions_B,
        formats.input_format,
        num_faces=num_faces,
        tile_dimensions=tile_dims,
        face_r_dim=face_r_dim,
    ).flatten()

    broadcast_golden = get_golden_generator(BroadcastGolden)
    src_B_broadcasted_tilized = broadcast_golden(
        broadcast_type,
        src_B_tilized,
        formats.input_format,
        num_faces=num_faces,
        tile_cnt=tile_cnt_B,
        face_r_dim=face_r_dim,
    )

    src_B_golden = untilize_block(
        src_B_broadcasted_tilized,
        formats.input_format,
        input_dimensions_B,
        num_faces=num_faces,
        tile_dimensions=tile_dims,
        face_r_dim=face_r_dim,
    ).flatten()

    src_B_2d = src_B_golden.view(input_dimensions_B[0], input_dimensions_B[1])
    src_B_expanded = src_B_2d.repeat(1, input_dimensions_A[1] // input_dimensions_B[1])
    src_B_golden_expanded = src_B_expanded.flatten()

    generate_golden = get_golden_generator(EltwiseBinaryGolden)
    golden_tensor = generate_golden(
        mathop, src_A, src_B_golden_expanded, formats.output_format, math_fidelity
    )
    if compensated or tf32_exact_sub:
        # srcB's anchor column is what the column broadcast subtracts. For the compensated op
        # srcB is the split statistic, and the op computes (A - anchor) + (anchor - mean).
        # Float32 operands are seen as TF32; the golden is exact in float64.
        seen_A, seen_B = (
            (_truncate_to_tf32(src_A), _truncate_to_tf32(src_B))
            if tf32_exact_sub
            else (src_A, src_B)
        )
        stat = seen_B.view(input_dimensions_B).double()
        golden = (
            seen_A.view(input_dimensions_A).double()
            - stat[:, STAT_ANCHOR_COL : STAT_ANCHOR_COL + 1]
        )
        if compensated:
            golden = (
                golden
                + stat[:, STAT_ANCHOR_MINUS_MEAN_COL : STAT_ANCHOR_MINUS_MEAN_COL + 1]
            )
        golden_tensor = golden.flatten().to(format_dict[formats.output_format])

    # The swept (ct_dim, num_blocks, rows_per_section) must give the (num_blocks,
    # num_tiles_in_block = ct_dim * rows_per_section) split the harness derives for this width.
    expected_split = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half, dest_acc, formats, input_dimensions_A, tile_dimensions=tile_dims
    )
    num_tiles_in_block = ct_dim * rows_per_section
    assert tuple(expected_split) == (num_blocks, num_tiles_in_block), (
        f"(ct_dim={ct_dim}, num_blocks={num_blocks}, rows_per_section={rows_per_section}) "
        f"does not match the derived (num_blocks, num_tiles_in_block)={expected_split}"
    )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    configuration = create_eltwise_bcast_col_custom_config(
        formats,
        mathop,
        dest_acc,
        math_fidelity,
        broadcast_type,
        full_ct_dim,
        tile_cnt_A,
        StimuliConfig(
            src_A_tilized,
            formats.input_format,
            src_B_tilized,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
            tile_dimensions=tile_dims,
            use_dense_tile_dimensions=True,
        ),
        loop_factor=loop_factor,
        is_perf=is_perf,
        run_types=run_types or [PerfRunType.L1_TO_L1],
        preserve_src_zero_flag=False,
        num_faces=num_faces,
        face_r_dim=face_r_dim,
        num_blocks=num_blocks,
        num_tiles_in_block=num_tiles_in_block,
        rows_per_section=rows_per_section,
        compensated=compensated,
        reinit_per_block=reinit_per_block,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    canonical = None
    if mathop == MathOperation.Elwmul:
        assert (
            rows_per_section == 1
        ), "the canonical MUL reference repeats one srcB tile"
        canonical = _canonical_bcast_col_config(
            formats,
            mathop,
            math_fidelity,
            dest_acc,
            src_A_tilized,
            src_B_tilized,
            input_dimensions_A,
            tile_dims,
            num_blocks,
            num_tiles_in_block,
        )
        # Build both first: under --compile-producer `run()` skips once the first variant is built.
        configuration.prepare()
        canonical.prepare()
    res_from_L1 = configuration.run().result
    res_tilized = result_tensor(res_from_L1, formats.output_format)

    res_from_L1 = untilize_block(
        res_from_L1,
        formats.output_format,
        input_dimensions_A,
        num_faces=num_faces,
        tile_dimensions=tile_dims,
        face_r_dim=face_r_dim,
    ).flatten()

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    # Spot-check: log a few elements per tile to verify srcA <op> bcast(srcB)
    tile_elems = tile_rows * 32
    for t in range(ct_dim):
        tile_start = t * tile_elems
        a_sample = src_A[tile_start : tile_start + 4].tolist()
        b_sample = src_B_golden_expanded[tile_start : tile_start + 4].tolist()
        g_sample = golden_tensor[tile_start : tile_start + 4].tolist()
        r_sample = res_tensor[tile_start : tile_start + 4].tolist()
        logger.info(
            "  tile %d: srcA[:4]=%s  bcast_srcB[:4]=%s  golden[:4]=%s  result[:4]=%s",
            t,
            a_sample,
            b_sample,
            g_sample,
            r_sample,
        )

    # Elwmul: atol/rtol 0.05 cannot tell LoFi from HiFi, a 2 step budget can.
    # Float32 SUB: every step is exact from TF32 sources, so the result is bit-exact; atol/rtol
    # 0.05 would also pass a Float16_b unpack.
    if mathop == MathOperation.Elwmul:
        gate = {"max_ulp": 2}
    elif tf32_exact_sub:
        gate = {"max_ulp": 0}
    else:
        gate = {}
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format, **gate
    ), "Assert against golden failed"

    # Elwmul: the step budget cannot tell HiFi3/HiFi4 from a 2-phase walk; the canonical bcast-col
    # MUL kernel on the same operands is bit-identical to this scaffold at every fidelity, so match it.
    if mathop == MathOperation.Elwmul:
        ref_tilized = torch.tensor(
            canonical.run().result,
            dtype=format_dict[formats.output_format],
        )
        mismatched = int((res_tilized != ref_tilized).sum())
        assert (
            mismatched == 0
        ), f"{mismatched} of {res_tilized.numel()} elements differ from the canonical bcast-col MUL at {math_fidelity.name}"


@parametrize(
    formats=BCAST_COL_CUSTOM_FORMATS,
    mathop=[MathOperation.Elwsub, MathOperation.Elwmul],
    compensated=get_bcast_col_custom_compensated,
    dest_acc=get_bcast_col_custom_dest_accs,
    math_fidelity=ALL_MATH_FIDELITIES,
    broadcast_type=[BroadcastType.Column],
    tile_dimensions=get_bcast_col_custom_tile_dimensions,
    ct_dim=get_bcast_col_custom_ct_dims,
    num_blocks=get_bcast_col_custom_num_blocks,
    rows_per_section=get_bcast_col_custom_rows_per_section,
    reinit_per_block=get_bcast_col_custom_reinit_per_block,
)
def test_eltwise_bcast_col_custom(
    formats,
    mathop,
    compensated,
    dest_acc,
    math_fidelity,
    broadcast_type,
    tile_dimensions,
    ct_dim,
    num_blocks,
    rows_per_section,
    reinit_per_block,
):
    _run_eltwise_bcast_col_custom(
        formats,
        mathop,
        dest_acc,
        math_fidelity,
        broadcast_type,
        tile_dimensions,
        ct_dim,
        num_blocks,
        rows_per_section,
        compensated=compensated,
        reinit_per_block=reinit_per_block,
    )


# Smallest positive bf16 denormal, 2^-133; bf16 denormals are its multiples 1..127 (7 mantissa bits).
BF16_DENORMAL_MIN = 2.0**-133
BF16_DENORMAL_MANTISSAS = 1 << 7
# SrcA value on the denormal rows. MUL: large, so a kept denormal gives a visibly nonzero product. SUB: a small
# normal value, so subtracting a kept denormal changes the result for most mantissas.
DENORMAL_ROW_SRCA = {MathOperation.Elwmul: 2.0**100, MathOperation.Elwsub: 2.0**-120}


@pytest.mark.parametrize("mathop", [MathOperation.Elwmul, MathOperation.Elwsub])
def test_eltwise_bcast_col_custom_flushes_denormal_srcb_after_keep_flag(mathop):
    """The init must restore the Src zero flag a preceding datacopy left at keep.

    Even rows broadcast a bf16 denormal from SrcB, which a bf16 FPU op flushes to zero, so those rows must
    come out exactly as for a zero SrcB: 0 for MUL against 2^100, SrcA itself for SUB from 2^-120. Odd rows
    are normal and check the rest of the op.
    """
    if (
        mathop == MathOperation.Elwmul
        and get_chip_architecture() != ChipArchitecture.BLACKHOLE
    ):
        pytest.skip("MUL bcast-col reuse scaffold is Blackhole-only")

    formats = input_output_formats([DataFormat.Float16_b])[0]
    math_fidelity = MathFidelity.LoFi
    dest_acc = DestAccumulation.No
    tile_rows, ct_dim = DEFAULT_TILE_R_DIM, 2
    tile_dims = [tile_rows, DEFAULT_TILE_C_DIM]
    input_dimensions_A = [tile_rows, ct_dim * DEFAULT_TILE_C_DIM]
    input_dimensions_B = tile_dims
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dims)
    num_faces = num_faces_r_dim * num_faces_c_dim
    denormal_rows = torch.arange(tile_rows) % 2 == 0

    torch.manual_seed(0)
    src_A = torch.randn(input_dimensions_A)
    src_A[denormal_rows] = DENORMAL_ROW_SRCA[mathop]
    # One value per row, so the column broadcast reads it whichever column it takes.
    row_values = torch.randn(tile_rows)
    row_values[denormal_rows] = (
        BF16_DENORMAL_MIN
        * torch.randint(1, BF16_DENORMAL_MANTISSAS, (int(denormal_rows.sum()),)).float()
    )
    src_B = row_values[:, None].expand(input_dimensions_B).clone()
    src_A = src_A.to(torch.bfloat16)
    src_B = src_B.to(torch.bfloat16)
    # LoFi golden on the bf16 operands; on the denormal rows SrcB is flushed to zero.
    golden = (
        get_golden_generator(EltwiseBinaryGolden)(
            mathop,
            src_A.flatten(),
            src_B.repeat(1, ct_dim).flatten(),
            formats.output_format,
            math_fidelity,
        )
        .reshape(input_dimensions_A)
        .clone()
    )
    flushed = (
        torch.zeros_like(src_A[denormal_rows])
        if mathop == MathOperation.Elwmul
        else src_A[denormal_rows]
    )
    golden[denormal_rows] = flushed.to(golden.dtype)
    src_A = src_A.flatten()
    src_B = src_B.flatten()

    def _tilize(t, dims):
        return tilize_block(
            t,
            dims,
            formats.input_format,
            num_faces=num_faces,
            tile_dimensions=tile_dims,
            face_r_dim=face_r_dim,
        ).flatten()

    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half,
        dest_acc,
        formats,
        input_dimensions_A,
        tile_dimensions=tile_dims,
    )
    configuration = create_eltwise_bcast_col_custom_config(
        formats,
        mathop,
        dest_acc,
        math_fidelity,
        BroadcastType.Column,
        ct_dim,
        ct_dim,
        StimuliConfig(
            _tilize(src_A, input_dimensions_A),
            formats.input_format,
            _tilize(src_B, input_dimensions_B),
            formats.input_format,
            formats.output_format,
            tile_count_A=ct_dim,
            tile_count_B=1,
            tile_count_res=ct_dim,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
            tile_dimensions=tile_dims,
            use_dense_tile_dimensions=True,
        ),
        preserve_src_zero_flag=True,
        num_faces=num_faces,
        face_r_dim=face_r_dim,
        num_blocks=num_blocks,
        num_tiles_in_block=num_tiles_in_block,
    )
    res = untilize_block(
        configuration.run().result,
        formats.output_format,
        input_dimensions_A,
        num_faces=num_faces,
        tile_dimensions=tile_dims,
        face_r_dim=face_r_dim,
    ).flatten()
    res = torch.tensor(res, dtype=torch.bfloat16).reshape(input_dimensions_A)

    diff = (res[denormal_rows].float() - flushed.float()).abs()
    assert (
        torch.count_nonzero(diff) == 0
    ), f"denormal SrcB rows were not flushed: max |difference| {diff.max().item():.3e}"
    assert passed_test(
        golden.flatten(), res.flatten(), formats.output_format
    ), "Assert against golden failed"
