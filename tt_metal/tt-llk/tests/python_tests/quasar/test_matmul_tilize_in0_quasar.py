# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar test for the experimental matmul whose input 0 is tilized from row-major L1.

Exercises experimental/llk_unpack_matmul_tilize_in0.h (UNPACKER1 tilizes each input 0 tile into SrcB as it loads it,
at the row pitch of the row-major source) with experimental/llk_math_matmul_reuse.h (one product at a time, releasing
only the source register the next product reloads): a serpentine over a Dest section that releases SrcA along a row,
SrcB at a row change and both at the end of a K step. Input 0 goes to L1 as it is, row-major; input 1 tiled. The
product equals the ordinary matmul of the two, so the golden is MatmulGolden.

Dimensions are output grids (rt, ct, kt): a single tile, a full-width row, a full-height column, a snake that turns on
an odd row width, and one output three Dest sections tall (bank 0 -> 1 -> 0). Fidelity changes the math's phase loop,
so it is swept on Float16 (Float16_b caps at LoFi). MX formats are not covered: the metal API above these functions
rejects MxFp4 sources and 2x register formats.

Input 0's row pitch is a separate argument from K: the conv2d codegen kernels read their windows with a pitch of one
stick, or of a stick's own channels (TAPS), while K spans several entries or taps. test_matmul_tilize_in0_quasar_row_pitch
places A in a larger buffer: rows wider than K with every tile starting mid-row, and a pitch of one face row (half a tile
row, so a tile's rows overlap, as in a 16-channel TAPS window) with K tiles that start at no tile boundary.

Functional only: the walk is the building block of the Quasar conv2d codegen kernels, whose performance is measured at
the op level.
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
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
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

# The tilize-in0 unpack produces full 32x32 tiles only.
NUM_FACES_PER_TILE = 4
TILE_DIM = 32
DEST_SYNC_MODE = DestSync.Half
FACE_ROW_DATUMS = 16
ROW_DATUMS = 32  # the unit of input 0 positions: a row one tile wide
TILE_DATUMS = TILE_DIM * TILE_DIM


@dataclass
class IN0_LAYOUT(RuntimeParameter):
    """Where input 0's tiles lie in its buffer: tile (r, k) starts col0 + r * tile_row_rows + k * k_step_rows rows one
    tile wide (32 datums) in, and its rows are row_pitch_faces face rows (16 datums) apart.
    """

    row_pitch_faces: int
    tile_row_rows: int
    k_step_rows: int
    col0: int

    @staticmethod
    def dense(kt):
        """A row-major [rt * 32, kt * 32] A."""
        return IN0_LAYOUT(
            row_pitch_faces=kt * TILE_DIM // FACE_ROW_DATUMS,
            tile_row_rows=kt * TILE_DIM,
            k_step_rows=1,
            col0=0,
        )

    def datum_index(self, rt, kt):
        """[rt * 32, kt * 32] buffer index of every datum of A."""
        y = torch.arange(TILE_DIM)
        x = torch.arange(TILE_DIM)
        r = torch.arange(rt)
        k = torch.arange(kt)
        tile_start = (
            self.col0 + r[:, None] * self.tile_row_rows + k[None, :] * self.k_step_rows
        ) * ROW_DATUMS
        index = (
            tile_start[:, None, :, None]
            + y[None, :, None, None] * self.row_pitch_faces * FACE_ROW_DATUMS
            + x[None, None, None, :]
        )
        return index.reshape(rt * TILE_DIM, kt * TILE_DIM)

    def convert_to_cpp(self) -> str:
        return "\n".join(
            [
                f"constexpr std::uint32_t IN0_ROW_PITCH_FACES = {self.row_pitch_faces};",
                f"constexpr std::uint32_t IN0_TILE_ROW_ROWS = {self.tile_row_rows};",
                f"constexpr std::uint32_t IN0_K_STEP_ROWS = {self.k_step_rows};",
                f"constexpr std::uint32_t IN0_COL0 = {self.col0};",
            ]
        )

    def convert_to_struct_fields(self) -> tuple[str, str]:
        return (
            "std::uint32_t IN0_ROW_PITCH_FACES;\n"
            "std::uint32_t IN0_TILE_ROW_ROWS;\n"
            "std::uint32_t IN0_K_STEP_ROWS;\n"
            "std::uint32_t IN0_COL0;",
            "IIII",
        )


def _grid_dimensions(rt, ct, kt):
    return ([rt * TILE_DIM, kt * TILE_DIM], [kt * TILE_DIM, ct * TILE_DIM])


def _output_grids(dest_acc, formats):
    """(rt, ct, kt) output grids for a Dest section of `capacity` tiles (see the module docstring)."""
    capacity = max_dest_tiles(
        is_dest_acc_needed(formats) or dest_acc == DestAccumulation.Yes,
        DEST_SYNC_MODE,
    )
    grids = [
        (1, 1, 1),
        (1, capacity, 2),
        (capacity, 1, 2),
        (2, 2, 3),
        (2, 3, 2),
        (3 * capacity // 2, 2, 2),
    ]
    return [_grid_dimensions(*grid) for grid in grids]


def _run_matmul_tilize_in0(
    math_fidelity,
    formats,
    dest_acc,
    input_A_dimensions,
    input_B_dimensions,
    boot_mode,
    in0_layout=None,
):
    rt = input_A_dimensions[0] // TILE_DIM
    kt = input_A_dimensions[1] // TILE_DIM
    if in0_layout is None:
        in0_layout = IN0_LAYOUT.dense(kt)
        buffer_A_dimensions = input_A_dimensions
    else:
        # A's buffer: whole tiles of datums, up to the last one A reads
        a_index = in0_layout.datum_index(rt, kt)
        buffer_tiles = -(-(int(a_index.max()) + 1) // TILE_DATUMS)
        buffer_A_dimensions = [buffer_tiles * TILE_DIM, TILE_DIM]

    stimuli_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    buffer_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=buffer_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=stimuli_spec,
        spec_B=stimuli_spec,
        output_format=formats.output_format,
    )
    # A as the unpacker reads it out of its buffer (the buffer itself for a dense A)
    src_A = buffer_A.flatten()[in0_layout.datum_index(rt, kt)].flatten()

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
        test_name="sources/quasar/matmul_tilize_in0_quasar_test.cpp",
        formats=formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(DEST_SYNC_MODE),
        ],
        runtimes=[
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
            TILE_COUNT(matmul_dims.output_tile_cnt),
            NUM_FACES(NUM_FACES_PER_TILE, NUM_FACES_PER_TILE, NUM_FACES_PER_TILE),
            in0_layout,
        ],
        variant_stimuli=StimuliConfig(
            buffer_A.flatten(),
            formats.input_format,
            tilized_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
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
    math_fidelity=[MathFidelity.LoFi],
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    dimensions=runtime(lambda formats, dest_acc: _output_grids(dest_acc, formats)),
)
def test_matmul_tilize_in0_quasar(
    math_fidelity,
    formats,
    dest_acc,
    dimensions,
    boot_mode=BootMode.DEFAULT,
):
    input_A_dimensions, input_B_dimensions = dimensions
    _run_matmul_tilize_in0(
        math_fidelity,
        formats,
        dest_acc,
        input_A_dimensions,
        input_B_dimensions,
        boot_mode,
    )


# The reuse math replays the fidelity phases per product.
@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16]),
    math_fidelity=lambda formats: get_valid_math_fidelities(formats),
    dest_acc=[DestAccumulation.No],
    dimensions=runtime([_grid_dimensions(2, 3, 2)]),
)
def test_matmul_tilize_in0_quasar_fidelity(
    formats,
    math_fidelity,
    dest_acc,
    dimensions,
    boot_mode=BootMode.DEFAULT,
):
    input_A_dimensions, input_B_dimensions = dimensions
    _run_matmul_tilize_in0(
        math_fidelity,
        formats,
        dest_acc,
        input_A_dimensions,
        input_B_dimensions,
        boot_mode,
    )


# Input 0 out of a larger buffer (see the module docstring), as (rt, ct, kt) grid and IN0_LAYOUT:
# rows 5 tiles wide (pitch 10 face rows) with each tile one tile column in, and a one-face-row pitch, K tiles 16 rows
# apart (512 datums, so each tile's 16.5 rows of reads overlap the next one's) and tile-rows at an odd offset.
ROW_PITCH_CASES = [
    (
        (2, 3, 2),
        IN0_LAYOUT(row_pitch_faces=10, tile_row_rows=160, k_step_rows=1, col0=1),
    ),
    (
        (2, 2, 3),
        IN0_LAYOUT(row_pitch_faces=1, tile_row_rows=53, k_step_rows=16, col0=3),
    ),
]


@pytest.mark.quasar
@parametrize(
    math_fidelity=[MathFidelity.LoFi],
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DestAccumulation.No],
    case=runtime(ROW_PITCH_CASES),
)
def test_matmul_tilize_in0_quasar_row_pitch(
    math_fidelity,
    formats,
    dest_acc,
    case,
    boot_mode=BootMode.DEFAULT,
):
    grid, in0_layout = case
    input_A_dimensions, input_B_dimensions = _grid_dimensions(*grid)
    _run_matmul_tilize_in0(
        math_fidelity,
        formats,
        dest_acc,
        input_A_dimensions,
        input_B_dimensions,
        boot_mode,
        in0_layout=in0_layout,
    )
