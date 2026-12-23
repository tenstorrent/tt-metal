# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
SFPU ops that name no tile shape must address Dest the way the copy that filled it did.

A Dest section takes three tiles of the swept shape at indices 0, 1 and 2. The kernel runs
one SFPU chain on them through the macros the Compute API uses, then packs all three:

* negate and add: negate tiles 0 and 1 in place and add them into index 0 or 1;
* where: select between tiles 1 and 2 by tile 0, into index 0 or 1;
* 32x32-only kernel: negate the 32x32 Dest slot at index 0 or 1 with a kernel that takes
  trisc::Tile32x32Only.

On a tile shorter than 32x32 the result is only right when the SFPU ops size a Dest index by
the stride the last math init recorded (tt-metal #68137), and the tiles and faces a call does
not name only keep their data when its vector mode stays inside the tile. The tagged kernel
must do the opposite: keep the index size and the faces of a 32x32 tile, so it works on the
64 Dest rows of its slot whatever tiles the copy put there.
"""

from dataclasses import dataclass
from enum import Enum

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.llk_params import (
    DataCopyType,
    DestAccumulation,
    DestSync,
    UnpackerEngine,
    VectorMode,
    format_dict,
)
from helpers.param_config import input_output_formats, parametrize, runtime
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DATA_COPY_TYPE,
    DEST_SYNC,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    SFPU_TILE_INDICES,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
    RuntimeParameter,
    TemplateParameter,
)
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor

TILES_PER_BLOCK = 3
# Three Dest sections walk bank 0 -> 1 -> 0 under SyncHalf.
NUM_SECTIONS = 3

# (format, Dest width, unpack to Dest): both ways of filling a 16-bit Dest and a 32-bit Dest.
# The FPU datacopy into a 32-bit Dest is the copy_tile route of a bfloat16 operand.
DEST_FILL_VARIANTS = [
    (DataFormat.Float16_b, DestAccumulation.No, False),
    (DataFormat.Float16_b, DestAccumulation.No, True),
    (DataFormat.Float16_b, DestAccumulation.Yes, False),
    (DataFormat.Float32, DestAccumulation.Yes, True),
]

# 64-, 32- and 16-row Dest slots: four faces, two faces side by side or stacked, one face.
TILE_DIMENSIONS = [[32, 32], [16, 32], [32, 16], [16, 16]]

FACE_ELEMENTS = 16 * 16
FACES_OF_32X32_TILE = 4
# R and C select faces of a 32x32 tile only; a smaller tile is walked whole.
SELECTED_FACES_OF_32X32_TILE = {VectorMode.R: (0, 1), VectorMode.C: (0, 2)}


class SfpuDestChain(Enum):
    """SFPU chain of the kernel; the values are the SFPU_DEST_CHAIN_* constants of the C++ source."""

    NEGATE_ADD = 0
    WHERE = 1
    TILE32X32_ONLY = 2


@dataclass
class SFPU_DEST_CHAIN(TemplateParameter):
    """Compile-time SFPU chain: negate and add, where through the replayed face walk, or a 32x32-only kernel."""

    sfpu_dest_chain: SfpuDestChain = SfpuDestChain.NEGATE_ADD

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr std::uint32_t SFPU_DEST_CHAIN = {self.sfpu_dest_chain.value};"
        )


@dataclass
class SFPU_VECTOR_MODE(RuntimeParameter):
    """Vector mode of every SFPU call of the chain, as the ckernel::VectorMode value."""

    sfpu_vector_mode: VectorMode = VectorMode.RC

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr std::uint32_t SFPU_VECTOR_MODE = {self.sfpu_vector_mode.value};"
        )

    def convert_to_struct_fields(self) -> tuple[str, str]:
        return "std::uint32_t SFPU_VECTOR_MODE;", "I"


def _processed_mask(vector_mode: VectorMode, num_faces: int) -> torch.Tensor:
    """1-D bool mask of the datums of a flat tile that an SFPU call in `vector_mode` works on."""
    faces = range(num_faces)
    if num_faces == FACES_OF_32X32_TILE:
        faces = SELECTED_FACES_OF_32X32_TILE.get(vector_mode, faces)
    mask = torch.zeros(num_faces * FACE_ELEMENTS, dtype=torch.bool)
    for face in faces:
        mask[face * FACE_ELEMENTS : (face + 1) * FACE_ELEMENTS] = True
    return mask


def _tile32x32_slot_masks(
    vector_mode: VectorMode, dst_tile_idx: int, num_faces: int
) -> dict[int, torch.Tensor]:
    """
    Per tile of a section, the 1-D bool mask of the datums an SFPU call on the 32x32 Dest slot
    `dst_tile_idx` works on. The slot is four faces from face 4 * dst_tile_idx of the section on;
    the tiles of the swept shape lie in Dest back to back, `num_faces` faces each.
    """
    slot_faces = SELECTED_FACES_OF_32X32_TILE.get(
        vector_mode, range(FACES_OF_32X32_TILE)
    )
    masks = {}
    for slot_face in slot_faces:
        tile_idx, face = divmod(
            FACES_OF_32X32_TILE * dst_tile_idx + slot_face, num_faces
        )
        if tile_idx >= TILES_PER_BLOCK:
            continue
        mask = masks.setdefault(
            tile_idx, torch.zeros(num_faces * FACE_ELEMENTS, dtype=torch.bool)
        )
        mask[face * FACE_ELEMENTS : (face + 1) * FACE_ELEMENTS] = True
    return masks


@pytest.mark.quasar
@parametrize(
    dest_fill=DEST_FILL_VARIANTS,
    chain=list(SfpuDestChain),
    tile_dimensions=runtime(TILE_DIMENSIONS),
    dst_tile_idx=runtime([0, 1]),
    vector_mode=runtime([VectorMode.RC, VectorMode.R, VectorMode.C]),
)
def test_sfpu_dest_tile_shape_quasar(
    dest_fill, chain, tile_dimensions, dst_tile_idx, vector_mode
):
    data_format, dest_acc, unpack_to_dest = dest_fill
    formats = input_output_formats([data_format], same=True)[0]
    tile_shape = construct_tile_shape(tile_dimensions)
    num_faces = tile_shape.total_num_faces()

    tile_cnt = NUM_SECTIONS * TILES_PER_BLOCK
    input_dimensions = [tile_dimensions[0] * tile_cnt, tile_dimensions[1]]

    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        tile_dimensions=tile_dimensions,
    )
    assert tile_cnt_A == tile_cnt

    # Tiles are stored face by face, so a face is a run of FACE_ELEMENTS datums of a flat tile.
    tiles = src_A.reshape(tile_cnt, -1).clone()
    if chain == SfpuDestChain.WHERE:
        # Every other datum of the condition tile selects the false operand.
        tiles[0::TILES_PER_BLOCK, 0::2] = 0
        src_A = tiles.flatten()
    tiles = tiles.to(torch.float32)

    tile_0, tile_1, tile_2 = (tiles[i::TILES_PER_BLOCK] for i in range(TILES_PER_BLOCK))
    # Per tile index the chain writes: the result and the 1-D mask of the datums it replaces.
    if chain == SfpuDestChain.TILE32X32_ONLY:
        masks = _tile32x32_slot_masks(vector_mode, dst_tile_idx, num_faces)
        processed = {
            tile_idx: (-tiles[tile_idx::TILES_PER_BLOCK], mask)
            for tile_idx, mask in masks.items()
        }
    else:
        mask = _processed_mask(vector_mode, num_faces)
        if chain == SfpuDestChain.WHERE:
            results = {dst_tile_idx: torch.where(tile_0 != 0, tile_1, tile_2)}
        else:
            results = {0: -tile_0, 1: -tile_1, dst_tile_idx: -(tile_0 + tile_1)}
        processed = {tile_idx: (result, mask) for tile_idx, result in results.items()}

    # A datum outside the processed faces, or of a tile the chain does not write, keeps its input.
    golden_tiles = tiles.clone()
    untouched = torch.ones_like(golden_tiles, dtype=torch.bool)
    for tile_idx, (result, mask) in processed.items():
        golden_tiles[tile_idx::TILES_PER_BLOCK, mask] = result[:, mask]
        untouched[tile_idx::TILES_PER_BLOCK, mask] = False

    golden_tensor = golden_tiles.flatten().to(format_dict[formats.output_format])

    configuration = TestConfig(
        "sources/quasar/sfpu_dest_tile_shape_quasar_test.cpp",
        formats,
        templates=[
            DATA_COPY_TYPE(DataCopyType.A2D),
            UNPACKER_ENGINE_SEL(
                UnpackerEngine.UnpDest if unpack_to_dest else UnpackerEngine.UnpA
            ),
            DEST_SYNC(DestSync.Half),
            SFPU_DEST_CHAIN(chain),
        ],
        runtimes=[
            TILE_COUNT(tile_cnt),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(tile_shape.face_r_dim),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
            NUM_BLOCKS(NUM_SECTIONS),
            SFPU_TILE_INDICES(
                src0_tile_idx=0, src1_tile_idx=1, dst_tile_idx=dst_tile_idx
            ),
            SFPU_VECTOR_MODE(vector_mode),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt,
            tile_count_B=tile_cnt,
            tile_count_res=tile_cnt,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        unpack_to_dest=unpack_to_dest,
        dest_acc=dest_acc,
    )

    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    # Copy and pack are exact for these formats, so data the chain must not write reads back bit for bit.
    untouched = untouched.flatten()
    assert torch.equal(
        res_tensor[untouched], golden_tensor[untouched]
    ), "The SFPU chain wrote outside the tiles and faces it names"

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"
