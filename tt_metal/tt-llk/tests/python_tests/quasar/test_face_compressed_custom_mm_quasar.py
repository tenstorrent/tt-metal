# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar test for the face version of the compressed_custom_mm LLK.

Exercises _llk_unpack_face_compressed_custom_mm_ with the math of the tile version. This is the
Quasar version of the Blackhole face_compressed_mm (test_matmul_face_compressed.py): in0
[rt_dim, kt_dim] tiles of [M, 32] with M in {1, 2, 4, 8, 16, 32}, times in1
[kt_dim * 32, ct_dim * 32], where every 16x16 face of an in1 tile has its own MX format and all-zero
faces are not stored.

The inputs, the golden, the result check and the test source are those of
test_compressed_custom_mm_quasar.py, whose runner this test calls. Only the packing of in1 and the
unpack kernel differ, and the sweep tests put the metadata one word into its buffer, see
FACE_KERNEL_WORD_ALIGNED. As there, all tests run on a 16-bit and on a 32-bit Dest, each in both
Dest sync modes, and the sweeps split the K tiles over two calls of the op where kt_dim is even. The
widest shape of the sweep is the one of the tile test whose output takes three Dest sections, run as
one block of calls per section. The two in0 block tests have the [16, 32] and [32, 32] in0 tiles and
the tile-rows of the in0 block tests there.
"""

import pytest
from helpers.compressed_mx_utils import (
    ZERO_FACE,
    assign_random,
    assign_uniform,
    assign_with_zero_rows,
    face_grid,
    pack_face_compressed_in1,
)
from helpers.compressed_utils import (
    DEEPSEEK_T420,
    expand_tiles_to_faces,
    generate_refined_face_assignment,
)
from helpers.format_config import DataFormat
from helpers.golden_generators import TILE_DIM
from helpers.param_config import parametrize, runtime
from helpers.test_variant_parameters import COMPRESSED_MM_PER_FACE
from quasar.test_compressed_custom_mm_quasar import (
    BFP_CODE_TO_MX,
    CALL_MODES,
    COMPRESSED_CUSTOM_MM_DEEPSEEK_IN0_BLOCK_SWEEP,
    COMPRESSED_CUSTOM_MM_IN0_BLOCK_SWEEP,
    DEEPSEEK_SHAPES,
    DEEPSEEK_STIMULI_SPEC,
    DEST_ACC_MODES,
    DEST_SYNC_MODES,
    IN0_BLOCK_WEIGHT_ASSIGNMENTS,
    IN0_START_TILE,
    call_modes,
    run_compressed_custom_mm,
    sweep_shapes,
)
from test_matmul_face_compressed import FACE_SWITCH_MULTS

# Quasar ttsim models neither the unpacker ARG FIFO nor the vector unit of the RISC-V. A build with the
# vector extension stops there at its first vector instruction, so the op cannot run on ttsim.
TTSIM_SKIP_REASON = (
    "Quasar ttsim does not implement the unpacker ARG FIFO, and the vector unit of the RISC-V is out "
    "of its scope (UnsupportedFunctionality: rv32_v_alu: babyrisc non-compliant V extension is "
    "explicitly out of scope)."
)

# The metadata buffer is 16 B aligned in L1, and the kernel asks for a word-aligned metadata address.
# One word into the buffer the metadata is word-aligned and no more.
WORD_ALIGNED_META_OFFSET_BYTES = 4
# What the buffer holds in front of the metadata. A word of it is not a valid entry.
META_FILLER_BYTE = b"\xff"


def _face_kernel(meta_offset_bytes):
    """What the runner of the tile test needs to run this kernel instead.

    The template parameter makes the test source call the face version and tells it that the
    metadata starts meta_offset_bytes into its buffer, which is where the packing here puts it.
    The unpack thread pushes its ARG FIFO entries with vector stores.
    """

    def pack_in1(in1, kt_dim, ct_dim, assignment, ct_dim_per_block=None):
        stream, metadata, in1_dequant = pack_face_compressed_in1(
            in1, kt_dim, ct_dim, assignment, ct_dim_per_block
        )
        filler = META_FILLER_BYTE * meta_offset_bytes
        return stream, filler + metadata, in1_dequant

    return dict(
        kernel_templates=[COMPRESSED_MM_PER_FACE(meta_offset_bytes)],
        pack_in1=pack_in1,
        requires_vector_ext=True,
        ttsim_skip_reason=TTSIM_SKIP_REASON,
    )


# The DeepSeek tests have the metadata at the start of its buffer. The sweep test and the in0 block
# test have it one word in, so the group loads and the tail loads of the kernel also read from an
# address that is not 16 B aligned, for every tail length.
FACE_KERNEL = _face_kernel(meta_offset_bytes=0)
FACE_KERNEL_WORD_ALIGNED = _face_kernel(WORD_ALIGNED_META_OFFSET_BYTES)


def _assign_tile_matched(kt_dim, ct_dim):
    """The zero_rows mix of the tile test, every face in the format of its tile."""
    tiles = assign_with_zero_rows(kt_dim, ct_dim)
    # expand_tiles_to_faces is the helper of the Blackhole face test and works on integer codes, so
    # it expands the index of every tile here, and the entries are looked up by that index.
    tile_of_face = expand_tiles_to_faces(range(kt_dim * ct_dim), kt_dim, ct_dim)
    return [tiles[tile] for tile in tile_of_face]


# How the weight faces get their formats: one format for all of them, a random mix with zero faces,
# a mix where every odd face row is zero (the lower half of every tile), a mix where whole tiles and
# whole k-rows are zero, and zero faces only, where the stream is the shared face of zeros and nothing
# else. The generators of the tile test are run on the face grid here.
WEIGHT_ASSIGNMENTS = {
    "mxint8": lambda kt, ct: assign_uniform(*face_grid(kt, ct), DataFormat.MxInt8),
    "mxint4": lambda kt, ct: assign_uniform(*face_grid(kt, ct), DataFormat.MxInt4),
    "mxint2": lambda kt, ct: assign_uniform(*face_grid(kt, ct), DataFormat.MxInt2),
    "mixed": lambda kt, ct: assign_random(*face_grid(kt, ct)),
    "zero_rows": lambda kt, ct: assign_with_zero_rows(*face_grid(kt, ct)),
    "tile_matched": _assign_tile_matched,
    "all_zero": lambda kt, ct: assign_uniform(*face_grid(kt, ct), ZERO_FACE),
}

# (ct_dim, kt_dim, M) on top of the shapes of the tile test. The face kernel takes tiles in groups of
# 8, and the tiles left over at the end go through a path of their own with one branch per count.
# The shapes of the tile test leave 0, 1 or 7 tiles and the DeepSeek shapes 0 or 4, so these leave
# 2, 3, 5 and 6: two of them have no full group in front of the tail, two have one. Split over two
# calls, the (2, 4, 2) shape of the tile test and the last shape here end every call on a tail, of 4
# and of 7 tiles.
TAIL_SHAPES = [
    (2, 1, 1),  #  2 tiles
    (11, 1, 2),  # 8 + 3
    (5, 1, 4),  #  5
    (7, 2, 8),  # 8 + 6
]


def face_sweep_shapes(dest_acc, dest_sync):
    """The shapes of the tile test for one Dest width and sync mode, and TAIL_SHAPES.

    The outputs of TAIL_SHAPES fit the Dest section of every width and sync mode.
    """
    return sweep_shapes(dest_acc, dest_sync) + TAIL_SHAPES


# The sweeps of the tests, at module level as those of the tile test.
FACE_COMPRESSED_CUSTOM_MM_SWEEP = dict(
    dest_acc=DEST_ACC_MODES,
    dest_sync=DEST_SYNC_MODES,
    weight_assignment=runtime(list(WEIGHT_ASSIGNMENTS)),
    ct_kt_rows=runtime(face_sweep_shapes),
    calls=runtime(lambda ct_kt_rows: call_modes(ct_kt_rows[1])),
)
FACE_COMPRESSED_CUSTOM_MM_DEEPSEEK_SWEEP = dict(
    dest_acc=DEST_ACC_MODES,
    dest_sync=DEST_SYNC_MODES,
    shape=runtime(DEEPSEEK_SHAPES),
    switch_mult=runtime(FACE_SWITCH_MULTS),
    calls=runtime(lambda shape: call_modes(shape[1] // TILE_DIM)),
)
# The in0 blocks of the tile test, with its two weight mixes run on the face grid. The grid has two
# face rows per K tile, so the zero_rows mix differs from the mixed one for every shape, also with one
# K tile, where the tile test leaves it out.
FACE_COMPRESSED_CUSTOM_MM_IN0_BLOCK_SWEEP = dict(
    COMPRESSED_CUSTOM_MM_IN0_BLOCK_SWEEP,
    weight_assignment=runtime(IN0_BLOCK_WEIGHT_ASSIGNMENTS),
)
# The DeepSeek in0 block test runs the sweep of the one in the tile test, at the densest of
# FACE_SWITCH_MULTS. The formats of the faces go through the same unpack path whatever in0 is, so the
# densities are not swept again.
DEEPSEEK_IN0_BLOCK_SWITCH_MULT = max(FACE_SWITCH_MULTS)


@pytest.mark.quasar
@parametrize(**FACE_COMPRESSED_CUSTOM_MM_SWEEP)
def test_face_compressed_custom_mm_quasar(
    dest_acc, dest_sync, weight_assignment, ct_kt_rows, calls
):
    ct_dim, kt_dim, in0_tile_rows = ct_kt_rows
    assignment = WEIGHT_ASSIGNMENTS[weight_assignment](kt_dim, ct_dim)
    run_compressed_custom_mm(
        ct_dim,
        kt_dim,
        in0_tile_rows,
        assignment,
        dest_acc,
        dest_sync,
        in0_start_tile=IN0_START_TILE,
        **CALL_MODES[calls],
        **FACE_KERNEL_WORD_ALIGNED,
    )


# The DEEPSEEK_T420 weight mix of the Blackhole test_matmul_face_compressed_deepseek at its three
# densities of format changes inside a tile, FACE_SWITCH_MULTS (1.0 is none: every face has the format
# of its tile). Each BFP format is mapped to the MX format of the same width, as in the tile test.
@pytest.mark.quasar
@parametrize(**FACE_COMPRESSED_CUSTOM_MM_DEEPSEEK_SWEEP)
def test_face_compressed_custom_mm_quasar_deepseek(
    dest_acc, dest_sync, shape, switch_mult, calls
):
    M, K, N = shape
    codes = generate_refined_face_assignment(
        K, N, DEEPSEEK_T420, switch_mult=switch_mult
    )
    run_compressed_custom_mm(
        N // TILE_DIM,
        K // TILE_DIM,
        M,
        [BFP_CODE_TO_MX[code] for code in codes],
        dest_acc,
        dest_sync,
        spec=DEEPSEEK_STIMULI_SPEC,
        **CALL_MODES[calls],
        **FACE_KERNEL,
    )


@pytest.mark.quasar
@parametrize(**FACE_COMPRESSED_CUSTOM_MM_IN0_BLOCK_SWEEP)
def test_face_compressed_custom_mm_quasar_in0_block(
    dest_acc, dest_sync, ct_rt_kt_rows, weight_assignment, calls
):
    ct_dim, rt_dim, kt_dim, in0_tile_rows = ct_rt_kt_rows
    assignment = WEIGHT_ASSIGNMENTS[weight_assignment](kt_dim, ct_dim)
    run_compressed_custom_mm(
        ct_dim,
        kt_dim,
        in0_tile_rows,
        assignment,
        dest_acc,
        dest_sync,
        in0_start_tile=IN0_START_TILE,
        rt_dim=rt_dim,
        **CALL_MODES[calls],
        **FACE_KERNEL_WORD_ALIGNED,
    )


# The DeepSeek weight grids under [32, 32] in0 tiles, in one and in two tile-rows, as in the tile test.
@pytest.mark.quasar
@parametrize(**COMPRESSED_CUSTOM_MM_DEEPSEEK_IN0_BLOCK_SWEEP)
def test_face_compressed_custom_mm_quasar_deepseek_in0_block(
    dest_acc, dest_sync, weight_grid, rt_dim
):
    K, N = weight_grid
    in0_tile_rows = TILE_DIM
    codes = generate_refined_face_assignment(
        K, N, DEEPSEEK_T420, switch_mult=DEEPSEEK_IN0_BLOCK_SWITCH_MULT
    )
    run_compressed_custom_mm(
        N // TILE_DIM,
        K // TILE_DIM,
        in0_tile_rows,
        [BFP_CODE_TO_MX[code] for code in codes],
        dest_acc,
        dest_sync,
        spec=DEEPSEEK_STIMULI_SPEC,
        rt_dim=rt_dim,
        **FACE_KERNEL,
    )
