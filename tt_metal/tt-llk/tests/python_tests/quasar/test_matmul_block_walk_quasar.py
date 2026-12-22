# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar test for the experimental matmul's walk over a block of Dest tiles and for the Dest section post.

Exercises the block functions of experimental/llk_math_matmul_reuse.h (_llk_math_matmul_reuse_block_init_,
_llk_math_matmul_reuse_next_tile_, _llk_math_matmul_reuse_block_rel_init_ and _llk_math_matmul_reuse_block_at_) and
experimental/llk_math_dest_section_post.h (_llk_math_dest_section_post_). A BLOCK is the accumulators of one Dest
section, in consecutive Dest tiles in the order of a serpentine over the section's output tiles. For every K tile the
math thread runs one product a tile with nothing written between two of them: a product's closing instruction releases
the source register(s) the next one reloads and moves the Dest counter on. The counter comes back to the block's first
tile with the block's last product, or the thread points it there again. The output equals the ordinary matmul of the
two inputs, so the golden is MatmulGolden. Input 0 goes to L1 row-major and is tilized as it is loaded, as in
test_matmul_tilize_in0_quasar.

A walk (Walk) has a column count and a K tile count, a number of Dest sections, and the block of the even and of the
odd sections: its tile-rows and its first Dest tile in its section. With dest_sync Half the sections of the two
parities are the two halves of Dest, so a walk gives each half its own block. BlockAddressing is how the math thread
addresses a block. The first two are the ways of the Quasar conv2d codegen kernels, whose accumulators start from a
row broadcast that this test leaves out; the third is the other use the two headers describe:

- AT_SECTION_BASE: the block-closing modifier of _llk_math_matmul_reuse_block_init_ clears the Dest counter, so a block
  starts at its section's first tile. _llk_math_dest_section_done_ hands a section over and, with dest_sync Half, moves
  the Dest section base to the other half.
- AT_DEST_ROW: the modifier of _llk_math_matmul_reuse_block_rel_init_, programmed once for blocks of modifier_tiles
  tiles, takes the counter back by a block. _llk_math_matmul_reuse_block_at_ points the counter at a block wherever
  it lies in Dest, and _llk_math_dest_section_post_<true> hands a section over with the Dest section base left alone.
  A block of another size than the modifier's does not close: the counter is pointed at it again after every K tile.
- AT_DEST_ROW_REPROGRAMMED: the same, with the modifier programmed again ahead of every section after the first, for
  that section's block. The call waits for the products issued before it, so the hand-over behind it is
  _llk_math_dest_section_post_<false>.

The walks: a single tile, a full section, three full sections (Dest half 0 -> 1 -> 0), an odd row width (two products
of a row release SrcA) and one column (every product releases SrcB), with blocks of every size from 1 to 8 tiles. At a
Dest row also blocks up to the last tile of their half and blocks in the middle of it, and walks in which the block of
the even sections alone, of the odd sections alone and of no section is of the modifier's size. A block is walked for
two or three K tiles, as a wrong close shows in the K tile after it; the single tile at the section base is walked for
one, where it shows in the section after it.

Fidelity changes the phase loop of _llk_math_matmul_reuse_next_tile_, so it is swept on Float16 (Float16_b caps at
LoFi), on the stimuli of test_matmul_tilize_in0_quasar, on which every phase shows. With dest_sync Full a section is
the whole of Dest: blocks of 12 and 16 tiles, the most a block has (no section base moves there, so the post does
what _llk_math_dest_section_done_ does). The Dest is 16-bit throughout: the two block inits refuse a 32-bit one. MX
formats are not covered, as in test_matmul_tilize_in0_quasar.

Functional only: the walk is the building block of the Quasar conv2d codegen kernels, whose performance is measured at
the op level.
"""

from dataclasses import dataclass
from enum import IntEnum

import pytest
from helpers.constraints import get_valid_math_fidelities
from helpers.data_format_inference import data_formats
from helpers.device import BootMode
from helpers.format_config import DataFormat
from helpers.golden_generators import MatmulGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, DestSync, MathFidelity
from helpers.matmul_sweep import generate_tile_dims
from helpers.param_config import (
    input_output_formats,
    max_dest_tiles,
    parametrize,
    runtime,
)
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    MATH_FIDELITY,
    RuntimeParameter,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test, result_tensor
from quasar.test_matmul_tilize_in0_quasar import _fidelity_stimuli

TILE_DIM = 32


class BlockAddressing(IntEnum):
    """How the math thread addresses a section's block (see the module docstring); the values are the test source's."""

    AT_SECTION_BASE = 0
    AT_DEST_ROW = 1
    AT_DEST_ROW_REPROGRAMMED = 2


@dataclass
class BLOCK_WALK(RuntimeParameter):
    """A walk's sections and blocks as the test source reads them: of the even and of the odd sections, the tile-rows
    and the block's first Dest tile in its section."""

    block_addressing: int
    modifier_tiles: int
    num_sections: int
    block_rows_even: int
    block_rows_odd: int
    block_first_tile_even: int
    block_first_tile_odd: int

    def convert_to_cpp(self) -> str:
        rows = f"{self.block_rows_even}, {self.block_rows_odd}"
        first_tiles = f"{self.block_first_tile_even}, {self.block_first_tile_odd}"
        return "\n".join(
            [
                f"constexpr std::uint32_t BLOCK_ADDRESSING = {self.block_addressing};",
                f"constexpr std::uint32_t MODIFIER_TILES = {self.modifier_tiles};",
                f"constexpr std::uint32_t NUM_SECTIONS = {self.num_sections};",
                f"constexpr std::uint32_t BLOCK_ROWS[2] = {{{rows}}};",
                f"constexpr std::uint32_t BLOCK_FIRST_TILE[2] = {{{first_tiles}}};",
            ]
        )

    def convert_to_struct_fields(self) -> tuple[str, str]:
        return (
            "std::uint32_t BLOCK_ADDRESSING;\n"
            "std::uint32_t MODIFIER_TILES;\n"
            "std::uint32_t NUM_SECTIONS;\n"
            "std::uint32_t BLOCK_ROWS[2];\n"
            "std::uint32_t BLOCK_FIRST_TILE[2];",
            "IIIIIII",
        )


@dataclass(frozen=True)
class Walk:
    """One walk (see the module docstring). block_rows and first_tiles are (even sections, odd sections);
    modifier_tiles is the block size of AT_DEST_ROW's block-closing modifier."""

    name: str
    addressing: BlockAddressing
    ct: int
    kt: int
    num_sections: int
    block_rows: tuple
    first_tiles: tuple = (0, 0)
    modifier_tiles: int = 0

    def dimensions(self):
        rt = sum(self.block_rows[section % 2] for section in range(self.num_sections))
        return (
            [rt * TILE_DIM, self.kt * TILE_DIM],
            [self.kt * TILE_DIM, self.ct * TILE_DIM],
        )

    def runtime_parameter(self, dest_acc, dest_sync):
        """The walk for the test source, checked against the Dest sections of dest_sync."""
        section_tiles = max_dest_tiles(dest_acc, dest_sync)
        parities = range(min(self.num_sections, 2))
        for parity in parities:
            tiles = self.block_rows[parity] * self.ct
            assert (
                tiles >= 1 and self.first_tiles[parity] + tiles <= section_tiles
            ), f"{self.name}: a block of {tiles} tiles from tile {self.first_tiles[parity]} on is not in a Dest section"

        modifier_tiles = self.modifier_tiles
        if self.addressing == BlockAddressing.AT_SECTION_BASE:
            assert all(
                self.first_tiles[parity] == 0 for parity in parities
            ), f"{self.name}: a block closed by a clear starts at its section's first tile"
        else:
            if self.addressing == BlockAddressing.AT_DEST_ROW_REPROGRAMMED:
                # The first section's block; the test source programs each later section's ahead of it.
                modifier_tiles = self.block_rows[0] * self.ct
            # The modifier takes blocks of up to the whole of Dest.
            assert (
                1 <= modifier_tiles <= max_dest_tiles(dest_acc, DestSync.Full)
            ), f"{self.name}: no block-closing modifier for {modifier_tiles} tiles"

        return BLOCK_WALK(
            block_addressing=int(self.addressing),
            modifier_tiles=modifier_tiles,
            num_sections=self.num_sections,
            block_rows_even=self.block_rows[0],
            block_rows_odd=self.block_rows[1],
            block_first_tile_even=self.first_tiles[0],
            block_first_tile_odd=self.first_tiles[1],
        )


def _run_matmul_block_walk(
    math_fidelity, formats, dest_acc, dest_sync, walk, boot_mode, stimuli=None
):
    """`stimuli`: row-major (A, B) in place of the uniform ones."""
    input_A_dimensions, input_B_dimensions = walk.dimensions()

    stimuli_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=stimuli_spec,
        spec_B=stimuli_spec,
        output_format=formats.output_format,
    )
    if stimuli is not None:
        src_A, src_B = (operand.flatten() for operand in stimuli)

    # Input 0 stays row-major: the unpacker tilizes it. Input 1 is tiled.
    tilized_B = tilize_block(
        src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
    )

    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))

    pack_src_format = data_formats(
        input_format=formats.input_format,
        input_format_B=formats.input_format_B,
        output_format=formats.output_format,
        is_fp32_dest_acc_en=dest_acc,
        num_iterations=1,
        unpacking_to_dest=False,
        register_format_hint=formats.register_format_hint,
    )[0].pack_src

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        src_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
        math_format=pack_src_format,
        dest_acc=dest_acc,
    )

    configuration = TestConfig(
        test_name="sources/quasar/matmul_block_walk_quasar_test.cpp",
        formats=formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(dest_sync),
        ],
        runtimes=[
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
            walk.runtime_parameter(dest_acc, dest_sync),
        ],
        variant_stimuli=StimuliConfig(
            src_A.flatten(),
            formats.input_format,
            tilized_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=matmul_dims.output_tile_cnt,
        ),
        unpack_to_dest=False,
        dest_acc=dest_acc,
        boot_mode=boot_mode,
    )

    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"


AT_SECTION_BASE = BlockAddressing.AT_SECTION_BASE
AT_DEST_ROW = BlockAddressing.AT_DEST_ROW
AT_DEST_ROW_REPROGRAMMED = BlockAddressing.AT_DEST_ROW_REPROGRAMMED

# The walks of dest_sync Half, whose sections hold 8 tiles (see the module docstring), as
# Walk(name, addressing, ct, kt, num_sections, block_rows, first_tiles, modifier_tiles).
WALKS = [
    # One product a section: with one K tile a block's close shows in the section after it.
    Walk("base_single_tile", AT_SECTION_BASE, 1, 1, 3, (1, 1)),
    Walk("base_full_section", AT_SECTION_BASE, 2, 2, 1, (4, 0)),
    Walk("base_three_full_sections", AT_SECTION_BASE, 2, 2, 3, (4, 4)),
    Walk("base_odd_width", AT_SECTION_BASE, 3, 3, 3, (2, 1)),
    Walk("base_one_column", AT_SECTION_BASE, 1, 2, 2, (7, 2)),
    # A block of one tile: its modifier moves the counter by nothing.
    Walk("row_single_tile", AT_DEST_ROW, 1, 2, 2, (1, 1), (0, 0), 1),
    Walk("row_three_full_sections", AT_DEST_ROW, 2, 2, 3, (4, 4), (0, 0), 8),
    # Blocks up to the last tile of their half; the odd sections' is not of the modifier's size.
    Walk("row_last_tiles", AT_DEST_ROW, 2, 3, 3, (2, 1), (4, 6), 4),
    # The even sections' block is not of the modifier's size, the odd sections' is.
    Walk("row_odd_sections_close", AT_DEST_ROW, 2, 2, 3, (1, 3), (3, 1), 6),
    # No block is of the modifier's size.
    Walk("row_never_closes", AT_DEST_ROW, 3, 2, 2, (2, 1), (1, 5), 5),
    Walk("row_one_column", AT_DEST_ROW, 1, 3, 2, (5, 3), (3, 5), 5),
    Walk("reprogrammed_three", AT_DEST_ROW_REPROGRAMMED, 2, 2, 3, (3, 1), (0, 6)),
    Walk("reprogrammed_four", AT_DEST_ROW_REPROGRAMMED, 3, 2, 4, (1, 2), (5, 1)),
    # The modifier programmed again for the size it has.
    Walk("reprogrammed_same_size", AT_DEST_ROW_REPROGRAMMED, 2, 2, 2, (4, 4)),
]


# The block functions are for a 16-bit Dest: dest_acc No.
@pytest.mark.quasar
@parametrize(
    math_fidelity=[MathFidelity.LoFi],
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DestAccumulation.No],
    dest_sync=[DestSync.Half],
    walk=runtime(WALKS),
)
def test_matmul_block_walk_quasar(
    math_fidelity,
    formats,
    dest_acc,
    dest_sync,
    walk,
    boot_mode=BootMode.DEFAULT,
):
    _run_matmul_block_walk(math_fidelity, formats, dest_acc, dest_sync, walk, boot_mode)


# A product replays the fidelity phases itself: both ways of closing a block, on stimuli on which each phase shows.
FIDELITY_WALKS = [
    Walk("base", AT_SECTION_BASE, 3, 2, 2, (2, 1)),
    Walk("row", AT_DEST_ROW, 3, 2, 2, (2, 1), (2, 5), 6),
]


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16]),
    math_fidelity=lambda formats: get_valid_math_fidelities(formats),
    dest_acc=[DestAccumulation.No],
    dest_sync=[DestSync.Half],
    walk=runtime(FIDELITY_WALKS),
)
def test_matmul_block_walk_quasar_fidelity(
    formats,
    math_fidelity,
    dest_acc,
    dest_sync,
    walk,
    boot_mode=BootMode.DEFAULT,
):
    _run_matmul_block_walk(
        math_fidelity,
        formats,
        dest_acc,
        dest_sync,
        walk,
        boot_mode,
        stimuli=_fidelity_stimuli(*walk.dimensions(), formats.input_format),
    )


# Sections that are the whole of Dest. The Dest-row walks: 16 tiles in the even sections, 12 up to Dest's last tile in
# the odd ones. The modifier for 16 tiles is the one that ends any tile; that for 12 is not, and wraps past Dest's end.
WHOLE_DEST_WALKS = [
    Walk("base", AT_SECTION_BASE, 2, 2, 2, (8, 8)),
    Walk("row_closes_16", AT_DEST_ROW, 2, 2, 2, (8, 6), (0, 4), 16),
    Walk("row_closes_12", AT_DEST_ROW, 2, 2, 2, (8, 6), (0, 4), 12),
]


@pytest.mark.quasar
@parametrize(
    math_fidelity=[MathFidelity.LoFi],
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DestAccumulation.No],
    dest_sync=[DestSync.Full],
    walk=runtime(WHOLE_DEST_WALKS),
)
def test_matmul_block_walk_quasar_whole_dest(
    math_fidelity,
    formats,
    dest_acc,
    dest_sync,
    walk,
    boot_mode=BootMode.DEFAULT,
):
    _run_matmul_block_walk(math_fidelity, formats, dest_acc, dest_sync, walk, boot_mode)
