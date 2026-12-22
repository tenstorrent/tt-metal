# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar test for the row broadcast by two rows into the accumulators of the experimental matmul.

Exercises the loads of experimental/llk_unpack_matmul_tilize_in0.h that put the first rows of two tiles into SrcB at
once (_llk_unpack_matmul_tilize_in0_load_bcast_rows_ from two tiles, _load_packed_bcast_rows_ from one tile that holds
such rows packed) and the row broadcast into a block's Dest tiles of experimental/llk_math_matmul_reuse.h
(_llk_math_matmul_reuse_bcast_rows_init_, _start_, _tile_, _done_, _wait_ and _done_at_), under the matmul of
test_matmul_tilize_in0_quasar.py. The conv2d codegen kernels start their accumulators from the bias this way.

The accumulators of an output grid (rt, ct, kt) are taken in blocks of block_rows tile-rows by two columns, in the
order the kernels' products take them (sources/quasar/matmul_bcast_rows_quasar_test.cpp has the walk). A block has one
load: a row of a third buffer C for each of its two columns, and every accumulator starts from its column's row in all
of its 32 rows. The golden is MatmulGolden plus those rows. C is random all over and in the range of the products'
sums, so a load that read another tile, face or row, a copy of the other row, a Dest tile that got no row and a product
that ran into another Dest tile than its own all fail the comparison.

A block's rows come from the first rows of two tiles of C, or from one tile that holds them packed, at a face and at
rows that differ from block to block; packed_blocks says which blocks take which. Odd blocks lead with their second
column, which swaps the two rows of the load. C is a buffer of its own or, with rows_in1, lies behind input 1's tiles in
input 1's buffer: the loads name the buffer descriptor they read through.

test_matmul_bcast_rows_quasar: a block is the first tiles of a Dest section (start and done).
test_matmul_bcast_rows_quasar_at: a block starts at the Dest tile the counter is pointed at (wait and done_at), in
either half of Dest, with up to four blocks a section, each with a load of its own.
START_CASES and AT_CASES have the walks of each.

The row broadcast into a block's tiles is for a 16-bit Dest, so there is no Dest accumulation axis, and the fidelity
stays LoFi: the copies have no fidelity phases, and those of the products are not this test's subject. Float16 runs one
walk of each form beside Float16_b: the rows are copied as they lie in SrcB, whatever the register format. MX formats
are not covered, as in test_matmul_tilize_in0_quasar.py.

What the test cannot show is that _start_ and _wait_ hold the copies back until the rows are in SrcB: on the functional
simulator a copy waits for SrcB by itself, so the results are the same without that wait.

Functional only: the walk is the building block of the Quasar conv2d codegen kernels, whose performance is measured at
the op level.
"""

from dataclasses import dataclass

import pytest
import torch
from helpers.data_format_inference import data_formats
from helpers.device import BootMode
from helpers.format_config import DataFormat
from helpers.golden_generators import MatmulGolden, get_golden_generator
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    format_dict,
)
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
    NUM_FACES,
    TILE_COUNT,
    RuntimeParameter,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test, result_tensor

# The tilize-in0 unpack and the row broadcast work on full 32x32 tiles only.
NUM_FACES_PER_TILE = 4
TILE_DIM = 32
FACE_DIM = 16
DEST_SYNC_MODE = DestSync.Half
DEST_ACC = DestAccumulation.No  # the row broadcast into a block's tiles: a 16-bit Dest
BLOCK_COLS = 2  # a block's output columns: one load holds a row for each
# Rows packed in a tile of C: a row is two rows of a face, and a block's second column's two follow its first's.
PACKED_ROW_HALVES = 2
PACKED_BLOCK_ROWS = PACKED_ROW_HALVES * BLOCK_COLS
PACKED_ROW_STARTS = FACE_DIM - PACKED_BLOCK_ROWS + 1  # the rows a block's can start at


@dataclass
class BLOCK_WALK(RuntimeParameter):
    """How the accumulators are taken in blocks, and where a block's rows lie in C.

    block_rows: a block's output tile-rows. section_blocks: the blocks of a Dest section. block_at: 0, a block is the
    first tiles of a section (start and done); 1, it starts where the Dest counter is pointed (wait and done_at).
    packed_blocks: bit b % 2 set, block b loads its rows packed, from rows r and r + 1 of face (packed_face + b) % 4
    of its second tile of C, r = (packed_row + 4 b) % 13 + 2 d for its column d; else from the first rows of its two
    tiles. rows_in1: 1, C's tiles lie behind input 1's in its buffer and are loaded through its buffer descriptor.
    """

    block_rows: int
    section_blocks: int
    block_at: int
    packed_blocks: int
    packed_face: int
    packed_row: int
    rows_in1: int

    def blocks(self, rt, ct):
        """(first output tile-row, first output column) of each block, in the walk's order."""
        return [
            (row0, col0)
            for row0 in range(0, rt, self.block_rows)
            for col0 in range(0, ct, BLOCK_COLS)
        ]

    def check(self, rt, ct):
        """The blocks are whole and the sections uniform: the kernel has no partial block."""
        section_tiles = max_dest_tiles(DEST_ACC, DEST_SYNC_MODE)
        blocks = len(self.blocks(rt, ct))
        assert rt % self.block_rows == 0 and ct % BLOCK_COLS == 0, "whole blocks"
        assert blocks % self.section_blocks == 0, "whole sections"
        assert (
            self.section_blocks * self.block_rows * BLOCK_COLS <= section_tiles
        ), "a section's blocks fit a Dest section"
        # The sections are the halves of Dest in turn. An odd number of them would leave the packer on the second half
        # for the next program of a session, and most test kernels on the dest dvalid scheme take it as they find it.
        assert blocks // self.section_blocks % 2 == 0, "an even number of sections"
        assert self.block_at or self.section_blocks == 1, "start: a block a section"
        assert self.packed_face < NUM_FACES_PER_TILE, "a face of a tile"
        assert self.packed_row < PACKED_ROW_STARTS, "the rows of a face"

    def rows(self, c_tiles, rt, ct):
        """[rt, ct, 32]: the row of C that the accumulator of each output tile starts from.

        c_tiles: C as it lies in L1, [tile, face, row of the face, datum].
        """
        rows = torch.empty(rt, ct, TILE_DIM, dtype=c_tiles.dtype)
        for b, (row0, col0) in enumerate(self.blocks(rt, ct)):
            for d in range(BLOCK_COLS):
                if (self.packed_blocks >> (b % 2)) & 1:
                    tile = b * BLOCK_COLS + 1
                    face = (self.packed_face + b) % NUM_FACES_PER_TILE
                    row = (self.packed_row + PACKED_BLOCK_ROWS * b) % PACKED_ROW_STARTS
                    row += PACKED_ROW_HALVES * d
                    halves = (c_tiles[tile, face, row], c_tiles[tile, face, row + 1])
                else:
                    tile = b * BLOCK_COLS + d
                    halves = (c_tiles[tile, 0, 0], c_tiles[tile, 1, 0])
                rows[row0 : row0 + self.block_rows, col0 + d] = torch.cat(halves)
        return rows

    def convert_to_cpp(self) -> str:
        return "\n".join(
            [
                f"constexpr std::uint32_t BLOCK_ROWS = {self.block_rows};",
                f"constexpr std::uint32_t SECTION_BLOCKS = {self.section_blocks};",
                f"constexpr std::uint32_t BLOCK_AT = {self.block_at};",
                f"constexpr std::uint32_t PACKED_BLOCKS = {self.packed_blocks};",
                f"constexpr std::uint32_t PACKED_FACE = {self.packed_face};",
                f"constexpr std::uint32_t PACKED_ROW = {self.packed_row};",
                f"constexpr std::uint32_t ROWS_IN1 = {self.rows_in1};",
            ]
        )

    def convert_to_struct_fields(self) -> tuple[str, str]:
        return (
            "std::uint32_t BLOCK_ROWS;\n"
            "std::uint32_t SECTION_BLOCKS;\n"
            "std::uint32_t BLOCK_AT;\n"
            "std::uint32_t PACKED_BLOCKS;\n"
            "std::uint32_t PACKED_FACE;\n"
            "std::uint32_t PACKED_ROW;\n"
            "std::uint32_t ROWS_IN1;",
            "IIIIIII",
        )


def _run_matmul_bcast_rows(math_fidelity, formats, dest_acc, case, boot_mode):
    (rt, ct, kt), walk = case
    input_A_dimensions = [rt * TILE_DIM, kt * TILE_DIM]
    input_B_dimensions = [kt * TILE_DIM, ct * TILE_DIM]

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

    # Input 0 stays row-major: the unpacker tilizes it. Input 1 is tiled.
    tilized_B = tilize_block(
        src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
    )

    # C as it lies in L1, two tiles a block: every value 1 to 4 times the mean sum of products (kt * 32 terms of mean
    # 1/4), so neither a missing product nor another value of C stays within the tolerance.
    c_tile_cnt = BLOCK_COLS * len(walk.blocks(rt, ct))
    generator = torch.Generator().manual_seed(1)
    c_tiles = (kt * TILE_DIM / 4) * 4 ** torch.rand(
        c_tile_cnt, NUM_FACES_PER_TILE, FACE_DIM, FACE_DIM, generator=generator
    )
    c_tiles = c_tiles.to(format_dict[formats.input_format])
    buffer_B, buffer_C = tilized_B.flatten(), c_tiles.flatten()
    if walk.rows_in1:
        # The rows behind input 1's tiles, and other values where a load through C's own descriptor would read.
        buffer_B = torch.cat([buffer_B, buffer_C])
        tile_cnt_B += c_tile_cnt
        buffer_C = buffer_C.flip(0)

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
    # Every row of an output tile starts from the tile's row of C.
    rows = walk.rows(c_tiles, rt, ct)[:, None, :, :].expand(rt, TILE_DIM, ct, TILE_DIM)
    rows = tilize_block(
        rows.reshape(rt * TILE_DIM, ct * TILE_DIM),
        dimensions=[rt * TILE_DIM, ct * TILE_DIM],
        stimuli_format=formats.output_format,
    )
    golden_tensor = (
        golden_tensor.to(torch.float64) + rows.flatten().to(torch.float64)
    ).to(golden_tensor.dtype)

    configuration = TestConfig(
        test_name="sources/quasar/matmul_bcast_rows_quasar_test.cpp",
        formats=formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(DEST_SYNC_MODE),
        ],
        runtimes=[
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
            TILE_COUNT(matmul_dims.output_tile_cnt),
            NUM_FACES(NUM_FACES_PER_TILE, NUM_FACES_PER_TILE, NUM_FACES_PER_TILE),
            walk,
        ],
        variant_stimuli=StimuliConfig(
            src_A.flatten(),
            formats.input_format,
            buffer_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=matmul_dims.output_tile_cnt,
            num_faces=NUM_FACES_PER_TILE,
            buffer_C=buffer_C,
            stimuli_C_format=formats.input_format,
            tile_count_C=c_tile_cnt,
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


def _cases(block_at, walks):
    """(grid, BLOCK_WALK) for each row of `walks` and each of its packed_blocks values. A row is: the (rt, ct, kt)
    output grid, block_rows, section_blocks, rows_in1, the (face, row) at which the first packed block's rows lie, and
    the packed_blocks values: 0, every block's rows from two tiles; 3, every block's packed; 1 and 2, the two loads in
    turn.
    """
    cases = []
    for grid, block_rows, section_blocks, rows_in1, packed_at, loads in walks:
        for packed_blocks in loads:
            face, row = packed_at if packed_blocks else (0, 0)
            walk = BLOCK_WALK(
                block_rows, section_blocks, block_at, packed_blocks, face, row, rows_in1
            )
            walk.check(grid[0], grid[1])
            cases.append((grid, walk))
    return cases


# A block the first tiles of a Dest section: two sections of one block of two tiles; two of three tile-rows, the second
# of which leads with its second column; four of two tile-rows over two K steps, the rows read through input 1's buffer
# descriptor; and four whole sections (the Dest banks in turn, twice). The packed rows start at the first rows of a
# tile, at the face and rows the conv2d kernels keep theirs (face 3, row 10), at the last rows of a face, and in between.
START_CASES = _cases(
    block_at=0,
    walks=[
        ((2, 2, 1), 1, 1, 0, (0, 0), (0, 3)),
        ((3, 4, 1), 3, 1, 0, (3, 10), (0, 3, 2)),
        ((8, 2, 2), 2, 1, 1, (1, 12), (0, 3, 1)),
        ((16, 2, 1), 4, 1, 0, (2, 5), (0, 3)),
    ],
)

# Blocks where the Dest counter is pointed: two sections of two blocks over two K steps (the last block ends at the
# last tile of Dest); four sections of four blocks (four loads a section), the rows read through input 1's buffer
# descriptor; four of one block of three tile-rows; and four whole sections.
AT_CASES = _cases(
    block_at=1,
    walks=[
        ((4, 4, 2), 2, 2, 0, (0, 0), (0, 3, 1)),
        ((4, 8, 1), 1, 4, 1, (3, 10), (0, 3, 2)),
        ((6, 4, 1), 3, 1, 0, (1, 12), (0, 3)),
        ((16, 2, 1), 4, 1, 0, (2, 5), (0, 3)),
    ],
)

# One walk of each form with the two loads in turn.
FLOAT16_CASES = _cases(0, [((8, 2, 2), 2, 1, 1, (3, 10), (2,))]) + _cases(
    1, [((4, 4, 2), 2, 2, 0, (3, 10), (2,))]
)


@pytest.mark.quasar
@parametrize(
    math_fidelity=[MathFidelity.LoFi],
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DEST_ACC],
    case=runtime(START_CASES),
)
def test_matmul_bcast_rows_quasar(
    math_fidelity,
    formats,
    dest_acc,
    case,
    boot_mode=BootMode.DEFAULT,
):
    _run_matmul_bcast_rows(math_fidelity, formats, dest_acc, case, boot_mode)


@pytest.mark.quasar
@parametrize(
    math_fidelity=[MathFidelity.LoFi],
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DEST_ACC],
    case=runtime(AT_CASES),
)
def test_matmul_bcast_rows_quasar_at(
    math_fidelity,
    formats,
    dest_acc,
    case,
    boot_mode=BootMode.DEFAULT,
):
    _run_matmul_bcast_rows(math_fidelity, formats, dest_acc, case, boot_mode)


@pytest.mark.quasar
@parametrize(
    math_fidelity=[MathFidelity.LoFi],
    formats=input_output_formats([DataFormat.Float16]),
    dest_acc=[DEST_ACC],
    case=runtime(FLOAT16_CASES),
)
def test_matmul_bcast_rows_quasar_float16(
    math_fidelity,
    formats,
    dest_acc,
    case,
    boot_mode=BootMode.DEFAULT,
):
    _run_matmul_bcast_rows(math_fidelity, formats, dest_acc, case, boot_mode)
