# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar test for the face version of the compressed_custom_mm LLK.

Exercises _llk_unpack_face_compressed_custom_mm_ with the math of the tile version. This is the
Quasar version of the Blackhole face_compressed_mm (test_matmul_face_compressed.py): in0
[M, kt_dim * 32] with M in {1, 2, 4, 8}, times in1 [kt_dim * 32, ct_dim * 32], where every 16x16 face
of an in1 tile has its own MX format and all-zero faces are not stored.

The inputs, the golden, the result check and the test source are those of
test_compressed_custom_mm_quasar.py, whose runner this test calls. Only the packing of in1 and the
unpack kernel differ.
"""

import pytest
from helpers.compressed_mx_utils import (
    FACES_PER_TILE_SIDE,
    ZERO_FACE,
    assign_random,
    assign_uniform,
    assign_with_zero_rows,
    pack_face_compressed_in1,
)
from helpers.compressed_utils import (
    DEEPSEEK_T420,
    FMT_CODE,
    expand_tiles_to_faces,
    generate_refined_face_assignment,
)
from helpers.format_config import DataFormat
from helpers.golden_generators import TILE_DIM
from helpers.llk_params import DestAccumulation
from helpers.param_config import parametrize, runtime
from helpers.stimuli_generator import StimuliSpec
from helpers.test_variant_parameters import COMPRESSED_MM_PER_FACE
from quasar.test_compressed_custom_mm_quasar import (
    DEEPSEEK_SHAPES,
    IN0_START_TILE,
    run_compressed_custom_mm,
    sweep_shapes,
)

# The face test runs on a 16-bit Dest, with the shapes the tile test has for that width.
DEST_ACC = DestAccumulation.No
CT_KT_ROWS = sweep_shapes(DEST_ACC)

# Quasar ttsim models neither the unpacker ARG FIFO nor the vector unit of the RISC-V. A build with the
# vector extension stops there at its first vector instruction, so the op cannot run on ttsim.
TTSIM_SKIP_REASON = (
    "Quasar ttsim does not implement the unpacker ARG FIFO, and the vector unit of the RISC-V is out "
    "of its scope (UnsupportedFunctionality: rv32_v_alu: babyrisc non-compliant V extension is "
    "explicitly out of scope)."
)

# What the runner of the tile test needs to run this kernel instead. The template parameter makes
# the test source call the face version, and the unpack thread pushes its ARG FIFO entries with
# vector stores.
FACE_KERNEL = dict(
    dest_acc=DEST_ACC,
    kernel_templates=[COMPRESSED_MM_PER_FACE()],
    pack_in1=pack_face_compressed_in1,
    requires_vector_ext=True,
    ttsim_skip_reason=TTSIM_SKIP_REASON,
)


def _face_grid(kt_dim, ct_dim):
    """Rows and columns of the face grid of a kt_dim x ct_dim weight grid."""
    return FACES_PER_TILE_SIDE * kt_dim, FACES_PER_TILE_SIDE * ct_dim


def _assign_tile_matched(kt_dim, ct_dim):
    """The zero_rows mix of the tile test, every face in the format of its tile."""
    tiles = assign_with_zero_rows(kt_dim, ct_dim)
    # expand_tiles_to_faces is the helper of the Blackhole face test and works on integer codes, so
    # it expands the index of every tile here, and the entries are looked up by that index.
    tile_of_face = expand_tiles_to_faces(range(kt_dim * ct_dim), kt_dim, ct_dim)
    return [tiles[tile] for tile in tile_of_face]


# How the weight faces get their formats: one format for all of them, a random mix with zero faces,
# a mix where every odd face row is zero (the lower half of every tile), and a mix where whole tiles
# and whole k-rows are zero. The generators of the tile test are run on the face grid here.
WEIGHT_ASSIGNMENTS = {
    "mxint8": lambda kt, ct: assign_uniform(*_face_grid(kt, ct), DataFormat.MxInt8),
    "mxint4": lambda kt, ct: assign_uniform(*_face_grid(kt, ct), DataFormat.MxInt4),
    "mxint2": lambda kt, ct: assign_uniform(*_face_grid(kt, ct), DataFormat.MxInt2),
    "mixed": lambda kt, ct: assign_random(*_face_grid(kt, ct)),
    "zero_rows": lambda kt, ct: assign_with_zero_rows(*_face_grid(kt, ct)),
    "tile_matched": _assign_tile_matched,
}

# (ct_dim, kt_dim, M) on top of the shapes of the tile test. The face kernel takes tiles in groups of
# 8, and the tiles left over at the end go through a path of their own with one branch per count.
# The shapes of the tile test leave 0, 1 or 7 tiles and the DeepSeek shapes 0 or 4, so these leave
# 2, 3, 5 and 6: two of them have no full group in front of the tail, two have one.
TAIL_SHAPES = [
    (2, 1, 1),  #  2 tiles
    (11, 1, 2),  # 8 + 3
    (5, 1, 4),  #  5
    (7, 2, 8),  # 8 + 6
]

# The DEEPSEEK_T420 weight mix of the Blackhole test_matmul_face_compressed_deepseek at the same three
# densities of format changes inside a tile (1.0 is none: every face has the format of its tile), each
# BFP format mapped to the MX format of the same width.
FACE_SWITCH_MULTS = [1.0, 2.0, 3.0]
_BFP_CODE_TO_MX = {
    FMT_CODE["bfp8"]: DataFormat.MxInt8,
    FMT_CODE["bfp4"]: DataFormat.MxInt4,
    FMT_CODE["bfp2"]: DataFormat.MxInt2,
    FMT_CODE["bfp0"]: ZERO_FACE,
}


@pytest.mark.quasar
@parametrize(
    weight_assignment=runtime(list(WEIGHT_ASSIGNMENTS)),
    ct_kt_rows=runtime(CT_KT_ROWS + TAIL_SHAPES),
)
def test_face_compressed_custom_mm_quasar(weight_assignment, ct_kt_rows):
    ct_dim, kt_dim, in0_rows = ct_kt_rows
    assignment = WEIGHT_ASSIGNMENTS[weight_assignment](kt_dim, ct_dim)
    run_compressed_custom_mm(
        ct_dim,
        kt_dim,
        in0_rows,
        assignment,
        in0_start_tile=IN0_START_TILE,
        **FACE_KERNEL,
    )


@pytest.mark.quasar
@parametrize(
    shape=runtime(DEEPSEEK_SHAPES),
    switch_mult=runtime(FACE_SWITCH_MULTS),
)
def test_face_compressed_custom_mm_quasar_deepseek(shape, switch_mult):
    M, K, N = shape
    codes = generate_refined_face_assignment(
        K, N, DEEPSEEK_T420, switch_mult=switch_mult
    )
    run_compressed_custom_mm(
        N // TILE_DIM,
        K // TILE_DIM,
        M,
        [_BFP_CODE_TO_MX[code] for code in codes],
        # Zero-mean inputs: with [0, 1] every output of a long K lands near K / 4 and PCC says little.
        spec=StimuliSpec.uniform(low=-1.0, high=1.0),
        **FACE_KERNEL,
    )
