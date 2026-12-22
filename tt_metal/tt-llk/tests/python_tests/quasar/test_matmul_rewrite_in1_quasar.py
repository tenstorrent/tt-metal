# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar test for the hand-back of an input 1 tile in the experimental matmul whose input 0 is tilized.

Exercises _llk_unpack_matmul_tilize_in0_rewrite_in1_init_ and _llk_unpack_matmul_tilize_in0_rewrite_in1_
(experimental/llk_unpack_matmul_tilize_in0.h): UNPACKER0 hands a SrcA bank that the math thread released back to it,
with the input 1 tile the bank still holds, by unpacking the first row of that tile into it again. The kernel runs the
sweep of the conv2d codegen kernels (conv2d_sweep.hpp) over a matmul of two output columns: a K step's two input 1
tiles are loaded once, into SrcA's two banks, and its products take them in turn down the rows of a pass (a Dest
section), so a product that takes a tile after its bank was released reads it from a hand-back. The product equals the
ordinary matmul, so the golden is MatmulGolden.

A hand-back writes one row, so the stimuli make a row show (_stimuli): input 0 holds zeros and ones, and every tile of
input 1's buffer zeros and ones under a first row of 8 to 15. A first row from another tile, row or face, or written
to another place, then moves outputs by more than the tolerance, and every sum is exact in Float16_b.

The kernel sets UNPACKER0's face and row counters ahead of every pass, as an earlier operation can leave them: the
loads and the hand-backs take them clear, which is the init's part.

Cases are SWEEP_CASES: passes of two to four rows (one to three hand-backs a K step), one to three K steps (the
hand-backs name other tiles and reach both banks), one to three Dest sections (bank 0 -> 1 -> 0), either output column
first, both orders of the unpack thread's stream, and input 1's tiles at the front of their buffer or spread through
it. The math thread writes the Dest address of every product (_llk_math_matmul_reuse_tile_), with a 16-bit and a
32-bit Dest, or runs the products as the kernels do (`next_tile`: _llk_math_matmul_reuse_next_tile_, a 16-bit Dest).
Formats and fidelity are not swept: a hand-back takes the unpacker as the loads' set-up left it, which
test_matmul_tilize_in0_quasar covers.

Functional only: the sweep is the building block of the Quasar conv2d codegen kernels, whose performance is measured
at the op level.
"""

from dataclasses import dataclass

import pytest
import torch
from helpers.constraints import (
    get_valid_dest_accumulation_modes,
    get_valid_math_fidelities,
)
from helpers.data_format_inference import data_formats
from helpers.device import BootMode
from helpers.format_config import DataFormat, is_dest_acc_needed
from helpers.golden_generators import MatmulGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, DestSync, format_dict
from helpers.matmul_sweep import generate_tile_dims
from helpers.param_config import (
    flat_axes,
    input_output_formats,
    max_dest_tiles,
    parametrize,
    runtime,
)
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    MATH_FIDELITY,
    NUM_FACES,
    RuntimeParameter,
    TemplateParameter,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test, result_tensor

# The tilize-in0 unpack produces full 32x32 tiles only.
NUM_FACES_PER_TILE = 4
TILE_DIM = 32
DEST_SYNC_MODE = DestSync.Half
# The output columns: the two input 1 tiles that a K step's products take in turn.
PASS_COLS = 2


@dataclass
class SWEEP(RuntimeParameter):
    """A pass is `pass_rows` output rows, and a row's first product takes output column `lead`. `in1_first`: the next
    K step's input 1 tiles follow a K step's last hand-back, ahead of its first input 0 tiles (conv2d_sweep's
    weights_first). K step k's input 1 tile of output column c is tile in1_tile0 + k * in1_k_step + c of input 1's
    buffer.
    """

    pass_rows: int
    lead: int
    in1_first: int
    in1_tile0: int
    in1_k_step: int

    def in1_tile(self, k, col):
        return self.in1_tile0 + k * self.in1_k_step + col

    def in1_buffer_tiles(self, kt_dim):
        """Tiles of input 1's buffer: up to the last one of the product."""
        return self.in1_tile(kt_dim - 1, PASS_COLS - 1) + 1

    def convert_to_cpp(self) -> str:
        return "\n".join(
            [
                f"constexpr std::uint32_t PASS_ROWS = {self.pass_rows};",
                f"constexpr std::uint32_t SWEEP_LEAD = {self.lead};",
                f"constexpr std::uint32_t IN1_FIRST = {self.in1_first};",
                f"constexpr std::uint32_t IN1_TILE0 = {self.in1_tile0};",
                f"constexpr std::uint32_t IN1_K_STEP = {self.in1_k_step};",
            ]
        )

    def convert_to_struct_fields(self) -> tuple[str, str]:
        return (
            "std::uint32_t PASS_ROWS;\n"
            "std::uint32_t SWEEP_LEAD;\n"
            "std::uint32_t IN1_FIRST;\n"
            "std::uint32_t IN1_TILE0;\n"
            "std::uint32_t IN1_K_STEP;",
            "IIIII",
        )


@dataclass
class NEXT_TILE(TemplateParameter):
    """Builds the test with the products the kernels run: no Dest address written between two of them."""

    def convert_to_cpp(self) -> str:
        return "#define MATMUL_REWRITE_IN1_NEXT_TILE"


SWEEP_AXES = (
    "formats",
    "dest_acc",
    "next_tile",
    "rt_dim",
    "kt_dim",
    "pass_rows",
    "lead",
    "in1_first",
    "in1_tile0",
    "in1_k_step",
)

# (rt_dim, kt_dim, pass_rows, lead, in1_first, in1_tile0, in1_k_step)
SWEEP_CASES = [
    (2, 1, 2, 0, 0, 0, 2),  # one hand-back, of the buffer's first tile
    (2, 2, 2, 1, 1, 0, 2),  # of its last tile; a K step's hand-back into either bank
    (6, 2, 2, 1, 0, 1, 3),  # three Dest sections; other tiles between the K steps' own
    (3, 2, 3, 1, 0, 0, 2),  # two hand-backs a K step
    (3, 3, 3, 0, 1, 2, 5),
    (4, 1, 4, 1, 1, 0, 2),  # three hand-backs a K step
    (4, 3, 4, 0, 0, 0, 2),
    (8, 2, 4, 0, 1, 1, 3),  # two full Dest sections
    (12, 1, 4, 1, 0, 0, 2),  # three: bank 0 -> 1 -> 0
]


def _sweep_combinations(formats_list):
    """SWEEP_CASES whose pass fits a Dest section, for every Dest width a format takes and both ways of the products
    (those of the kernels are for a 16-bit Dest)."""
    combinations = []
    for formats in formats_list:
        for dest_acc in get_valid_dest_accumulation_modes(formats):
            wide_dest = is_dest_acc_needed(formats) or dest_acc == DestAccumulation.Yes
            capacity = max_dest_tiles(wide_dest, DEST_SYNC_MODE)
            for next_tile in [False] if wide_dest else [False, True]:
                for case in SWEEP_CASES:
                    rt_dim, _, pass_rows = case[:3]
                    assert pass_rows >= 2, "a pass of one row has no hand-back"
                    assert rt_dim % pass_rows == 0, "a sweep is whole passes"
                    if pass_rows * PASS_COLS <= capacity:
                        combinations.append(
                            (formats, dest_acc, next_tile)
                            + tuple(runtime(value) for value in case)
                        )
    return combinations


def _stimuli(rt_dim, kt_dim, sweep, stimuli_format):
    """Row-major A, input 1's buffer in tiles, and row-major B: the buffer's tiles of the product.

    A holds zeros and ones. Every tile of input 1's buffer holds zeros and ones under a first row of 8 to 15, so a
    first row that came from another tile, row or face, or went to another place, moves an output by 7 or more where
    A has a one, or by the difference of two first rows. An output is a whole number, kt_dim * (31 + 15) at most: under
    256 it is exact in Float16_b, whatever the order of its sum.
    """
    assert kt_dim * (TILE_DIM - 1 + 15) < 256, "the outputs are exact in Float16_b"
    buffer_tiles = sweep.in1_buffer_tiles(kt_dim)
    generator = torch.Generator().manual_seed(0)
    src_A = torch.randint(
        0, 2, (rt_dim * TILE_DIM, kt_dim * TILE_DIM), generator=generator
    )
    tiles = torch.randint(0, 2, (buffer_tiles, TILE_DIM, TILE_DIM), generator=generator)
    tiles[:, 0, :] = torch.randint(8, 16, (buffer_tiles, TILE_DIM), generator=generator)
    src_B = torch.cat(
        [
            torch.cat(
                [tiles[sweep.in1_tile(k, col)] for col in range(PASS_COLS)], dim=1
            )
            for k in range(kt_dim)
        ],
        dim=0,
    )
    torch_format = format_dict[stimuli_format]
    buffer_B = tilize_block(
        torch.cat(list(tiles), dim=1).to(torch_format),
        dimensions=[TILE_DIM, buffer_tiles * TILE_DIM],
        stimuli_format=stimuli_format,
    )
    return src_A.to(torch_format), buffer_B, src_B.to(torch_format)


def _run_matmul_rewrite_in1(
    math_fidelity, formats, dest_acc, next_tile, rt_dim, kt_dim, sweep, boot_mode
):
    input_A_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    input_B_dimensions = [kt_dim * TILE_DIM, PASS_COLS * TILE_DIM]

    # Input 0 stays row-major: the unpacker tilizes it. Input 1's buffer is tiled.
    src_A, buffer_B, src_B = _stimuli(rt_dim, kt_dim, sweep, formats.input_format)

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
        src_A.flatten(),
        src_B.flatten(),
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
        test_name="sources/quasar/matmul_rewrite_in1_quasar_test.cpp",
        formats=formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(DEST_SYNC_MODE),
        ]
        + ([NEXT_TILE()] if next_tile else []),
        runtimes=[
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
            NUM_FACES(NUM_FACES_PER_TILE, NUM_FACES_PER_TILE, NUM_FACES_PER_TILE),
            sweep,
        ],
        variant_stimuli=StimuliConfig(
            src_A.flatten(),
            formats.input_format,
            buffer_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=matmul_dims.tile_cnt_in0,
            tile_count_B=sweep.in1_buffer_tiles(kt_dim),
            tile_count_res=matmul_dims.output_tile_cnt,
            num_faces=NUM_FACES_PER_TILE,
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


@pytest.mark.quasar
@parametrize(
    math_fidelity=lambda formats: get_valid_math_fidelities(formats),
    **flat_axes(
        SWEEP_AXES,
        _sweep_combinations(input_output_formats([DataFormat.Float16_b])),
    ),
)
def test_matmul_rewrite_in1_quasar(
    math_fidelity,
    formats,
    dest_acc,
    next_tile,
    rt_dim,
    kt_dim,
    pass_rows,
    lead,
    in1_first,
    in1_tile0,
    in1_k_step,
    boot_mode=BootMode.DEFAULT,
):
    _run_matmul_rewrite_in1(
        math_fidelity,
        formats,
        dest_acc,
        next_tile,
        rt_dim,
        kt_dim,
        SWEEP(pass_rows, lead, in1_first, in1_tile0, in1_k_step),
        boot_mode,
    )
