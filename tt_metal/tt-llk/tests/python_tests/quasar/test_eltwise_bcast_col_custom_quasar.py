# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Quasar bring-up test for the SDPA blocked bcast-col SUB LLK.

Exercises _llk_unpack_AB_sub_bcast_col_custom_ / _llk_math_sub_bcast_cols_reuse_custom_:
one SrcB tile is unpacked in COL layout and held while it is subtracted (column-broadcast)
from each of ``ct_dim`` SrcA column tiles, each difference landing in its own dest slot.

The (ct_dim, num_blocks, rows_per_section) cases are ordered so the first failure localises the bug. Math
emits its ELWSUB stream directly (no MOP) with CLR_NONE in every slot instead of
per-face CLR_SRCB_VLD, walking the COL faces via the SrcB increments in ADDR_MOD_5/6/7
(+8, -8, +8, +24); the ct_dim=1 case exercises exactly that with SrcB reuse switched off. If
ct_dim=1 fails the face walk itself is wrong; if it passes and ct_dim=2 fails, the
per-tile SETRWC(CLR_A, ..., SET_AB) is not holding SrcB across tiles.

perf_eltwise_bcast_col_custom_quasar.py reuses this sweep through the same runner.
"""

import logging

import pytest
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.format_config import DataFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    EltwiseBinarySpec,
    get_golden,
)
from helpers.llk_params import (
    BroadcastType,
    DestAccumulation,
    DestSync,
    MathFidelity,
    MathOperation,
    PerfRunType,
)
from helpers.param_config import (
    DEST_SYNC_TILE_LIMITS,
    input_output_formats,
    parametrize,
    quasar_dest_sync_modes,
    runtime,
    select_perf_tile_sizes,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import (
    BootMode,
    should_compute_direct_golden,
    skip_if_direct_golden_unsupported,
)
from helpers.test_variant_parameters import (
    BCAST_COL_REINIT_PER_BLOCK,
    BROADCAST_TYPE,
    DEST_SYNC,
    INPUT_DIMENSIONS,
    LOOP_FACTOR,
    MATH_OP,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    TEST_FACE_DIMS,
    TILE_COUNT,
)
from helpers.tile_constants import FACE_C_DIM, MAX_NUM_FACES, get_tile_params
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test, result_tensor

logger = logging.getLogger(__name__)

# The two shapes the LLK supports: a full 32x32 tile (4 faces of 16x16 in a 2x2 grid) and the 16x32
# tiny tile (1x2 faces). The math walk covers a face-row with four 8-row ops and reads the face-row's
# first SrcB face twice, so it needs two full 16-row faces per face-row. This rules out narrow
# (32x16) and short-face shapes by construction; see validate_tensor_shape_sub_bcast_col_custom_.
TILE_DIMENSIONS = [[32, 32], [16, 32]]

BCAST_COL_CUSTOM_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Float32], same=True
)
# Perf measures the Float16_b operands at a 16-bit Dest: the Quasar SDPA forces a bf16 Dest
# (fp32_dest_acc_en=false) and keeps its QK intermediate, the op's operands, in Float16_b.
BCAST_COL_CUSTOM_PERF_FORMATS = [
    fmt for fmt in BCAST_COL_CUSTOM_FORMATS if fmt.input_format == DataFormat.Float16_b
]

# (ct_dim, num_blocks, rows_per_section), ascending by reuse depth so the first red variant is
# diagnostic. A dest section holds rows_per_section tile rows of ct_dim column tiles; num_blocks
# sections span the srcA columns. ct_dim=8 fills a 16-bit half-dest exactly at 32x32
# (MAX_TILES_IN_HALF_DEST); the 2-block case adds dest-section switching and a per-block SrcB
# re-unpack. The two-row shapes are the Quasar SDPA softmax sub block, sbh=2 rows of sbw tiles in
# one section (determine_largest_subblock_size picks (2, 4) first at dst_size=8): row r subtracts
# srcB tile r into dest slots from r * ct_dim. The 4- and 8-row shapes are the taller sub blocks it
# picks once a short K chunk narrows sbw. A 32-bit dest halves the capacity and a 2-face tile
# doubles it, so the deepest shapes are filtered per (dest_sync, dest_acc, tile) below.
_BLOCK_SHAPES = [
    (1, 1, 1),
    (2, 1, 1),
    (4, 1, 1),
    (8, 1, 1),
    (8, 2, 1),
    (2, 1, 2),
    (4, 1, 2),
    (2, 1, 4),
    (1, 1, 8),
]


def _block_shapes_fitting_dest(
    dest_sync: DestSync, dest_acc: DestAccumulation, tile_dimensions: list
):
    """Keep only the shapes whose ct_dim * rows_per_section tiles all fit in one dest section.

    Math lands every tile of a block in its own dest slot starting at index 0, so the section's
    tile count is bounded by the section capacity: 8 tiles for Half / 16 for Full on a 16-bit
    dest, halved to 4 / 8 when ``dest_acc=Yes`` widens dest to 32 bits. A tile with fewer than
    the full 2x2 face grid owns proportionally fewer dest rows, so proportionally more of them fit.
    """
    _, num_faces_r, num_faces_c = get_tile_params(tile_dimensions)
    capacity_divisor = 2 if dest_acc == DestAccumulation.Yes else 1
    max_tiles = (
        DEST_SYNC_TILE_LIMITS[dest_sync]
        * (MAX_NUM_FACES // (num_faces_r * num_faces_c))
        // capacity_divisor
    )
    return [shape for shape in _BLOCK_SHAPES if shape[0] * shape[2] <= max_tiles]


def bcast_col_custom_ct_dims(dest_sync, dest_acc, tile_dimensions):
    """The distinct ct_dim values of the shapes that fit, in sweep order."""
    return list(
        dict.fromkeys(
            ct
            for ct, _, _ in _block_shapes_fitting_dest(
                dest_sync, dest_acc, tile_dimensions
            )
        )
    )


def bcast_col_custom_num_blocks(dest_sync, dest_acc, tile_dimensions, ct_dim):
    return list(
        dict.fromkeys(
            num_blocks
            for ct, num_blocks, _ in _block_shapes_fitting_dest(
                dest_sync, dest_acc, tile_dimensions
            )
            if ct == ct_dim
        )
    )


def bcast_col_custom_rows_per_section(
    dest_sync, dest_acc, tile_dimensions, ct_dim, num_blocks
):
    return [
        rows
        for ct, nb, rows in _block_shapes_fitting_dest(
            dest_sync, dest_acc, tile_dimensions
        )
        if (ct, nb) == (ct_dim, num_blocks)
    ]


def bcast_col_custom_reinit_per_block(num_blocks, rows_per_section):
    """Re-init per dest section where SDPA does: it calls sub_bcast_cols_init_short_custom before
    every sub block, so the shapes with several rows or sections also run with the unpack and
    math inits inside the block loop. Elsewhere the inits stay in INIT."""
    if num_blocks > 1 or rows_per_section > 1:
        return [False, True]
    return [False]


def bcast_col_custom_dest_accs(formats, *, is_perf=False):
    """Every valid Dest width; perf keeps the 16-bit Dest the Quasar SDPA runs."""
    modes = get_valid_dest_accumulation_modes(formats)
    if is_perf:
        return [mode for mode in modes if mode == DestAccumulation.No]
    return modes


def bcast_col_custom_tile_dimensions(*, is_perf=False):
    """Both supported tile shapes; perf keeps the PERF_TILE_SIZES classes among them (32x32)."""
    if is_perf:
        return [list(tile) for tile in select_perf_tile_sizes(TILE_DIMENSIONS)]
    return TILE_DIMENSIONS


@pytest.mark.quasar
@parametrize(
    formats=BCAST_COL_CUSTOM_FORMATS,
    dest_acc=lambda formats: bcast_col_custom_dest_accs(formats),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    tile_dimensions=runtime(bcast_col_custom_tile_dimensions()),
    ct_dim=runtime(bcast_col_custom_ct_dims),
    num_blocks=runtime(bcast_col_custom_num_blocks),
    rows_per_section=runtime(bcast_col_custom_rows_per_section),
    reinit_per_block=bcast_col_custom_reinit_per_block,
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_eltwise_bcast_col_custom_quasar(
    formats,
    dest_acc,
    dest_sync,
    tile_dimensions,
    ct_dim,
    num_blocks,
    rows_per_section,
    reinit_per_block,
    run_types,
    loop_factor,
    boot_mode=BootMode.DEFAULT,
    *,
    is_perf=False,
    perf_report=None,
):
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    full_ct_dim = ct_dim * num_blocks
    num_tiles_in_block = ct_dim * rows_per_section
    face_r_dim, num_faces_r, num_faces_c = get_tile_params(tile_dimensions)
    num_faces_total = num_faces_r * num_faces_c

    # srcA is rows_per_section tile rows of ct_dim*num_blocks column tiles; srcB holds one
    # column tile per row, reused across that row's tiles.
    input_dimensions_A = [
        tile_dimensions[0] * rows_per_section,
        tile_dimensions[1] * full_ct_dim,
    ]
    input_dimensions_B = [tile_dimensions[0] * rows_per_section, tile_dimensions[1]]

    logger.info(
        "tile=%s ct_dim=%d num_blocks=%d rows_per_section=%d srcA=%s srcB=%s",
        tile_dimensions,
        ct_dim,
        num_blocks,
        rows_per_section,
        input_dimensions_A,
        input_dimensions_B,
    )

    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions_A,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions_B,
        tile_dimensions=tile_dimensions,
    )

    src_A_tilized = tilize_block(
        src_A,
        dimensions=input_dimensions_A,
        stimuli_format=formats.input_format,
        num_faces=num_faces_total,
        tile_dimensions=tile_dimensions,
        face_r_dim=face_r_dim,
    ).flatten()
    src_B_tilized = tilize_block(
        src_B,
        dimensions=input_dimensions_B,
        stimuli_format=formats.input_format,
        num_faces=num_faces_total,
        tile_dimensions=tile_dimensions,
        face_r_dim=face_r_dim,
    ).flatten()

    # What the StimuliConfig below writes to L1: the tensors, unless the golden
    # has already packed them.
    stimuli_A, stimuli_B = src_A_tilized, src_B_tilized
    # Bound either way, so a run mode that reaches the comparison without a
    # golden fails on the assert instead of a NameError.
    golden_tensor = None
    if not is_perf:
        skip_if_direct_golden_unsupported("the heavyweight eltwise golden")
    if not is_perf and should_compute_direct_golden():
        golden = get_golden(
            EltwiseBinarySpec(
                MathOperation.Elwsub,
                MathFidelity.LoFi,
                broadcast=BroadcastType.Column,
            ),
            QUASAR,
        )
        stimuli_A, stimuli_B = golden.pack_stimuli(
            [src_A_tilized, src_B_tilized],
            formats.input_format,
            num_faces=num_faces_total,
            face_r_dim=face_r_dim,
        )
        # The kernel holds tile row r's B tile in SrcB across that row's
        # full_ct_dim A tiles, so the golden reads it once per A tile.
        tile_bytes = len(stimuli_B) // tile_cnt_B
        b_per_a_tile = b"".join(
            stimuli_B[row * tile_bytes : (row + 1) * tile_bytes] * full_ct_dim
            for row in range(tile_cnt_B)
        )
        golden_tensor = golden.run(
            [stimuli_A, b_per_a_tile],
            formats.input_format,
            formats.output_format,
            dest_acc=(dest_acc == DestAccumulation.Yes),
            num_faces=num_faces_total,
            face_r_dim=face_r_dim,
            num_faces_r_dim=num_faces_r,
        )

    test_config_kwargs = {
        "test_name": "sources/quasar/eltwise_sub_bcast_col_custom_quasar_test.cpp",
        "formats": formats,
        "templates": [
            MATH_OP(mathop=MathOperation.Elwsub),
            BROADCAST_TYPE(BroadcastType.Column),
            DEST_SYNC(dest_sync),
            BCAST_COL_REINIT_PER_BLOCK(reinit_per_block),
            LOOP_FACTOR(loop_factor),
        ],
        "runtimes": [
            # BLOCK_RT_DIM is the kernel's tile rows per dest section.
            INPUT_DIMENSIONS(
                full_rt_dim=rows_per_section,
                full_ct_dim=full_ct_dim,
                block_ct_dim=ct_dim,
                block_rt_dim=rows_per_section,
            ),
            NUM_TILES_IN_BLOCK(
                num_tiles_in_block,
                input_num_tiles_in_block=num_tiles_in_block,
                output_num_tiles_in_block=num_tiles_in_block,
            ),
            NUM_BLOCKS(
                num_blocks,
                input_num_blocks=num_blocks,
                output_num_blocks=num_blocks,
            ),
            NUM_FACES(num_faces_total),
            NUM_FACES_R_DIM(num_faces_r, num_faces_r),
            NUM_FACES_C_DIM(num_faces_c, num_faces_c),
            TEST_FACE_DIMS(face_r_dim=face_r_dim, face_c_dim=FACE_C_DIM),
            TILE_COUNT(tile_cnt_A),
        ],
        "variant_stimuli": StimuliConfig(
            stimuli_A,
            formats.input_format,
            stimuli_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            num_faces=num_faces_total,
            face_r_dim=face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        "unpack_to_dest": False,
        "dest_acc": dest_acc,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
        boot_mode=boot_mode,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"
