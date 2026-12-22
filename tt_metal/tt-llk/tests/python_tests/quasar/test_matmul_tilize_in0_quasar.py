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
so it is swept on Float16 (Float16_b caps at LoFi), on stimuli that give every phase a share of the output well over
the tolerance (_fidelity_stimuli): on uniform ones a phase that did not run goes unseen. MX formats are not covered:
the metal API above these functions rejects MxFp4 sources and 2x register formats.

Input 0's row pitch is a separate argument from K: the conv2d codegen kernels read their windows with a pitch of one
stick, or of a stick's own channels (TAPS), while K spans several entries or taps. test_matmul_tilize_in0_quasar_row_pitch
places A in a larger buffer: rows wider than K with every tile starting mid-row, and a pitch of one face row (half a tile
row, so a tile's rows overlap, as in a 16-channel TAPS window) with K tiles that start at no tile boundary.

test_matmul_tilize_in0_quasar_bcast_row starts every Dest section from a broadcast row, as the conv2d kernels start
their accumulators from the bias: the first row of a tile of a third buffer C, copied down every row of the section's
tiles of one output column by the row broadcast that runs under the matmul's set-up (one load of the tile for all of
them, the products following with no init). The output is the matmul plus C's rows. C's rows are well over the
products' sums and its other rows hold other values, so a broadcast that did not run, read another row or missed a
Dest tile fails the comparison.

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
    TemplateParameter,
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


@dataclass
class BCAST_ROW(TemplateParameter):
    """Builds the test with the row broadcast: every Dest section starts from buffer C's rows."""

    def convert_to_cpp(self) -> str:
        return "#define MATMUL_TILIZE_IN0_BCAST_ROW"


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


def _fidelity_stimuli(input_A_dimensions, input_B_dimensions, stimuli_format):
    """Row-major A and B on which each fidelity phase adds well over passed_test's tolerance to some outputs.

    A phase multiplies the high 8 or the low 3 mantissa bits of A by those of B (FidelityMasking), so on uniform
    values the phases after LoFi move an output by under 1 %. Here every value is 2^e * (1 + t / 1024) with t < 32 and
    A's signs along K run +, -, -, +: the leading ones cancel in each output and the tails t remain. The tails of four
    values along K (8 d, d in 1..2, is in the high bits; x and y in 4..7 are the low bits):

        even row of A, even column of B   (8 d + x, 0, 0, y)   e = 2
        odd row of A                      (x, x, 0, 0)         e = 6, last K tile only
        odd column of B                   (x, 0, x, 0)         e = 6, last K tile only

    Even row x even column: about half LoFi's, a quarter from each mixed phase. Even x odd and odd x even: half
    LoFi's, half one mixed phase's. Odd x odd: low x low alone, 0 below HiFi4. Those tails are in the last K tile
    because on ttsim a low x low sum already in Dest came back rounded after the next K step's leading ones (4096 a
    product) were added to it, though they cancel.
    """
    rows, k = input_A_dimensions
    cols = input_B_dimensions[1]
    units = k // 4
    generator = torch.Generator().manual_seed(0)

    def high(*shape):
        return 8 * torch.randint(1, 3, shape, generator=generator)

    def low(*shape):
        return torch.randint(4, 8, shape, generator=generator)

    last_k_tile = torch.arange(units) >= units - TILE_DIM // 4
    odd_row = (torch.arange(rows) % 2 == 1)[:, None]
    odd_col = (torch.arange(cols) % 2 == 1)[None, :]
    zero_A = torch.zeros(rows, units, dtype=torch.int64)
    zero_B = torch.zeros(units, cols, dtype=torch.int64)
    low_A = torch.where(last_k_tile[None, :], low(rows, units), zero_A)
    low_B = torch.where(last_k_tile[:, None], low(units, cols), zero_B)
    tail_A = torch.stack(
        [
            torch.where(odd_row, low_A, high(rows, units) + low(rows, units)),
            torch.where(odd_row, low_A, zero_A),
            zero_A,
            torch.where(odd_row, zero_A, low(rows, units)),
        ],
        dim=2,
    )
    tail_B = torch.stack(
        [
            torch.where(odd_col, low_B, high(units, cols) + low(units, cols)),
            zero_B,
            torch.where(odd_col, low_B, zero_B),
            torch.where(odd_col, zero_B, low(units, cols)),
        ],
        dim=1,
    )
    sign = torch.tensor([1.0, -1.0, -1.0, 1.0])
    scale_A = torch.where(odd_row, 64.0, 4.0)[:, :, None]
    scale_B = torch.where(odd_col, 64.0, 4.0)[:, None, :]
    src_A = (sign * scale_A * (1 + tail_A / 1024)).reshape(rows, k)
    src_B = (scale_B * (1 + tail_B / 1024)).reshape(k, cols)
    torch_format = format_dict[stimuli_format]
    return src_A.to(torch_format), src_B.to(torch_format)


def _run_matmul_tilize_in0(
    math_fidelity,
    formats,
    dest_acc,
    input_A_dimensions,
    input_B_dimensions,
    boot_mode,
    in0_layout=None,
    stimuli=None,
    bcast_row=False,
):
    """`stimuli`: row-major (A, B) for a dense A in place of the uniform ones. `bcast_row`: every Dest section starts
    from the first rows of C's tiles (see the module docstring)."""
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
    if stimuli is not None:
        assert buffer_A_dimensions == input_A_dimensions, "stimuli: a dense A"
        buffer_A, src_B = (operand.flatten() for operand in stimuli)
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

    stimuli_C = {}
    if bcast_row:
        # C, row-major [32, ct * 32]: its first row is the one broadcast, 4 to 8 times the largest sum of products
        # (kt * 32 terms under 1); the other rows hold values of the other sign.
        ct = input_B_dimensions[1] // TILE_DIM
        generator = torch.Generator().manual_seed(1)
        scale = 4.0 * kt * TILE_DIM
        src_C = -scale * (1 + torch.rand(TILE_DIM, ct * TILE_DIM, generator=generator))
        src_C[0] = -src_C[0]
        src_C = src_C.to(format_dict[formats.input_format])
        tilized_C = tilize_block(
            src_C,
            dimensions=[TILE_DIM, ct * TILE_DIM],
            stimuli_format=formats.input_format,
        )
        stimuli_C = dict(
            buffer_C=tilized_C.flatten(),
            stimuli_C_format=formats.input_format,
            tile_count_C=ct,
        )
        rows = tilize_block(
            src_C[0].repeat(rt * TILE_DIM, 1),
            dimensions=[rt * TILE_DIM, ct * TILE_DIM],
            stimuli_format=formats.output_format,
        )
        golden_tensor = (
            golden_tensor.to(torch.float64) + rows.flatten().to(torch.float64)
        ).to(golden_tensor.dtype)

    configuration = TestConfig(
        test_name="sources/quasar/matmul_tilize_in0_quasar_test.cpp",
        formats=formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(DEST_SYNC_MODE),
        ]
        + ([BCAST_ROW()] if bcast_row else []),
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
            **stimuli_C,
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


# The reuse math replays the fidelity phases per product: stimuli on which each phase shows (_fidelity_stimuli).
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
        stimuli=_fidelity_stimuli(
            input_A_dimensions, input_B_dimensions, formats.input_format
        ),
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


def _bcast_row_grids(dest_acc, formats):
    """(rt, ct, kt) output grids: a section of two rows by three columns (three loads, two Dest tiles each), a full
    section of one column (one load for all its tiles), one of one row (a load a tile), and three sections of two
    columns (the Dest banks in turn)."""
    capacity = max_dest_tiles(
        is_dest_acc_needed(formats) or dest_acc == DestAccumulation.Yes,
        DEST_SYNC_MODE,
    )
    grids = [
        (2, 3, 2) if capacity >= 6 else (2, 2, 2),
        (capacity, 1, 2),
        (1, capacity, 1),
        (3 * capacity // 2, 2, 2),
    ]
    return [_grid_dimensions(*grid) for grid in grids]


@pytest.mark.quasar
@parametrize(
    math_fidelity=[MathFidelity.LoFi],
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    dimensions=runtime(lambda formats, dest_acc: _bcast_row_grids(dest_acc, formats)),
)
def test_matmul_tilize_in0_quasar_bcast_row(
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
        bcast_row=True,
    )
