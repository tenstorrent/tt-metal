# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch
from conftest import skip_for_wormhole
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.data_format_inference import effective_dest_acc
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    ELEMENTS_PER_FACE,
    FACES_PER_TILE,
    TILE_DIMENSIONS,
    TilizeGolden,
    get_golden_generator,
)
from helpers.llk_params import DataCopyType, DestAccumulation, DestSync, PerfRunType
from helpers.param_config import (
    input_output_formats,
    max_dest_tiles,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    DATA_COPY_TYPE,
    DATACOPY_FLAG,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACK_TILIZE_REINIT_PER_BLOCK,
    generate_input_dim,
)
from helpers.tile_constants import MAX_FACE_R_DIM, get_tile_params
from helpers.utils import passed_test, result_tensor

# Tile shapes the unpack_tilize tests sweep: full 32x32 tiles, two-face 16x32 tiles and the
# two-face 8x32 tiny tile (8-row faces). Shared with the perf module so the two sweeps stay aligned.
UNPACK_TILIZE_TILE_DIMENSIONS = [[32, 32], [16, 32], [8, 32]]


def unpack_tilize_input_dimensions(max_rt_dim, max_ct_dim):
    """Every [rows, cols] in elements from 1x1 up to max_rt_dim x max_ct_dim tiles."""
    return [
        [rt_dim * TILE_DIMENSIONS[0], ct_dim * TILE_DIMENSIONS[1]]
        for rt_dim in range(1, max_rt_dim + 1)
        for ct_dim in range(1, max_ct_dim + 1)
    ]


def unpack_tilize_one_row_tiny_tile_dimensions(input_dimensions):
    """Tile shapes for one input: every shape for a single tile row, no 8x32 tile otherwise.

    The perf float and Float32 lossless sweeps are a documented subset: they sweep the 8x32 tiny tile
    only at one tile row, the [8, N*32] shape of the tiny-tile tilize call sites.
    """
    if input_dimensions[0] == TILE_DIMENSIONS[0]:
        return UNPACK_TILIZE_TILE_DIMENSIONS
    return [dims for dims in UNPACK_TILIZE_TILE_DIMENSIONS if dims[0] >= MAX_FACE_R_DIM]


# Tiles in one half of a 32-bit Dest.
_HALF_32BIT_DEST_TILES = max_dest_tiles(DestAccumulation.Yes, DestSync.Half)

# Input shapes of the 32-bit Dest families (Float32 lossless, Int32, Int8): every grid up to 2x2
# tiles, plus the Nx1 and 1xN shapes that fill one half of a 32-bit Dest. Shared with the perf module.
UNPACK_TILIZE_32BIT_DEST_INPUT_DIMENSIONS = unpack_tilize_input_dimensions(2, 2) + [
    [_HALF_32BIT_DEST_TILES * TILE_DIMENSIONS[0], TILE_DIMENSIONS[1]],
    [TILE_DIMENSIONS[0], _HALF_32BIT_DEST_TILES * TILE_DIMENSIONS[1]],
]

# Float32 lossless tilizes straight into Dest; the pack then converts to the output format.
UNPACK_TILIZE_FLOAT32_LOSSLESS_FORMATS = [
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Bfp8_b),
]

# The 32-bit Dest shapes plus the rest of the rt/ct grid over 1, 2, 4 and 8 tiles. Past one half
# of a 32-bit Dest the kernel tilizes into Dest in several blocks.
_UNPACK_TILIZE_FLOAT32_LOSSLESS_GRID = [1, 2, 4, 8]
UNPACK_TILIZE_FLOAT32_LOSSLESS_INPUT_DIMENSIONS = (
    UNPACK_TILIZE_32BIT_DEST_INPUT_DIMENSIONS
    + [
        dims
        for rt_dim in _UNPACK_TILIZE_FLOAT32_LOSSLESS_GRID
        for ct_dim in _UNPACK_TILIZE_FLOAT32_LOSSLESS_GRID
        if (dims := [rt_dim * TILE_DIMENSIONS[0], ct_dim * TILE_DIMENSIONS[1]])
        not in UNPACK_TILIZE_32BIT_DEST_INPUT_DIMENSIONS
    ]
)

# Per-block reinit (tilize_init / tilize_block / tilize_uninit around every block row): the
# float formats of the row-major tilize call sites, up to 4 block rows of 1, 4 and 8 tiles.
UNPACK_TILIZE_REINIT_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
]
UNPACK_TILIZE_REINIT_INPUT_DIMENSIONS = [
    [rt_dim * TILE_DIMENSIONS[0], ct_dim * TILE_DIMENSIONS[1]]
    for rt_dim in range(1, 5)
    for ct_dim in (1, 4, 8)
]

# Int32 tilizes straight into Dest at either Dest width.
UNPACK_TILIZE_INT_DEST_ACC = [DestAccumulation.No, DestAccumulation.Yes]


def unpack_tilize_float_dest_acc(formats):
    """Dest widths swept for a float input: both, except No only for the Bfp8_b input the test rejects.

    A Float32 input here unpacks to SrcA (Tf32 at dest_acc=Yes) and math datacopies it into Dest.
    That differs from test_unpack_tilize_float32_lossless, which unpacks Float32 straight to Dest.
    """
    if formats.input_format == DataFormat.Bfp8_b:
        return [DestAccumulation.No]
    return [DestAccumulation.No, DestAccumulation.Yes]


# Float32 mantissa bits the unpacker drops when it writes Float32 to SrcA as Tf32 (23 -> 10).
_TF32_DROPPED_MANTISSA_BITS = 13


def _truncate_to_tf32(tensor):
    """Float32 values as the unpacker leaves them in SrcA: the low 13 mantissa bits cleared."""
    bits = tensor.to(torch.float32).view(torch.int32)
    return (bits & -(1 << _TF32_DROPPED_MANTISSA_BITS)).view(torch.float32)


def _is_tf32_src_path(formats, dest_acc, unpack_to_dest):
    """Float32 -> Float32 through SrcA at a 32-bit Dest: Tf32 precision kept end to end."""
    return (
        formats.input_format == DataFormat.Float32
        and formats.output_format == DataFormat.Float32
        and dest_acc == DestAccumulation.Yes
        and not unpack_to_dest
    )


def _get_block_config(formats, dest_acc, unpack_to_dest, tile_count):
    configured_dest_acc = dest_acc if dest_acc is not None else DestAccumulation.No
    configured_dest_acc = effective_dest_acc(
        formats.input_format,
        formats.output_format,
        configured_dest_acc,
    )
    tiles_per_block = min(
        tile_count,
        max_dest_tiles(
            configured_dest_acc == DestAccumulation.Yes or unpack_to_dest,
            DestSync.Half,
        ),
    )
    return math.ceil(tile_count / tiles_per_block), tiles_per_block


@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Float16_b,
            DataFormat.Float32,
            DataFormat.Bfp8_b,  # Unpack Tilize doesn't work for block float formats (Bfp8_b) due to shared exponent at start of input tensor
            DataFormat.Fp8_e4m3,
        ]
    ),
    dest_acc=unpack_tilize_float_dest_acc,
    tile_dimensions=UNPACK_TILIZE_TILE_DIMENSIONS,
)
def test_unpack_tilize_float(
    formats,
    dest_acc,
    tile_dimensions,
):
    if (
        formats.input_format == DataFormat.Fp8_e4m3
        or formats.output_format == DataFormat.Fp8_e4m3
    ) and get_chip_architecture() != ChipArchitecture.BLACKHOLE:
        pytest.skip(
            "Unpack Tilize does not support Fp8_e4m3 format on non-BLACKHOLE architectures"
        )

    if formats.input_format == DataFormat.Bfp8_b:
        pytest.skip("Unpack Tilize does not support Bfp8_b input format")

    if formats.output_format == DataFormat.Bfp8_b and tile_dimensions != [32, 32]:
        pytest.skip("Bfp8_b output format only works with 32x32 tiles (num_faces=4)")

    unpack_tilize(formats, dest_acc=dest_acc, tile_dimensions=tile_dimensions)


@parametrize(
    formats=UNPACK_TILIZE_FLOAT32_LOSSLESS_FORMATS,
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=UNPACK_TILIZE_FLOAT32_LOSSLESS_INPUT_DIMENSIONS,
    tile_dimensions=UNPACK_TILIZE_TILE_DIMENSIONS,
)
def test_unpack_tilize_float32_lossless(
    formats,
    dest_acc,
    input_dimensions,
    tile_dimensions,
):
    if formats.output_format == DataFormat.Bfp8_b and tile_dimensions != [32, 32]:
        pytest.skip("Bfp8_b output format only works with 32x32 tiles (num_faces=4)")
    unpack_tilize(
        formats,
        unpack_to_dest=True,
        # Dest holds the Float32 input exactly; a narrower output is rounded by the pack.
        validate_lossless=formats.output_format == DataFormat.Float32,
        dest_acc=dest_acc,
        tile_dimensions=tile_dimensions,
        input_dimensions=input_dimensions,
    )


@parametrize(
    formats=UNPACK_TILIZE_REINIT_FORMATS,
    dest_acc=unpack_tilize_float_dest_acc,
    input_dimensions=UNPACK_TILIZE_REINIT_INPUT_DIMENSIONS,
)
def test_unpack_tilize_reinit_per_block(
    formats,
    dest_acc,
    input_dimensions,
):
    unpack_tilize(
        formats,
        dest_acc=dest_acc,
        input_dimensions=input_dimensions,
        reinit_per_block=True,
    )


@parametrize(
    formats=input_output_formats([DataFormat.Int32]),
    dest_acc=UNPACK_TILIZE_INT_DEST_ACC,
    input_dimensions=UNPACK_TILIZE_32BIT_DEST_INPUT_DIMENSIONS,
    tile_dimensions=UNPACK_TILIZE_TILE_DIMENSIONS,
)
def test_unpack_tilize_int(
    formats,
    dest_acc,
    input_dimensions,
    tile_dimensions,
):
    unpack_tilize(
        formats,
        unpack_to_dest=True,
        dest_acc=dest_acc,
        tile_dimensions=tile_dimensions,
        input_dimensions=input_dimensions,
    )


@parametrize(
    formats=input_output_formats([DataFormat.Int8]),
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=UNPACK_TILIZE_32BIT_DEST_INPUT_DIMENSIONS,
    tile_dimensions=UNPACK_TILIZE_TILE_DIMENSIONS,
)
def test_unpack_tilize_int8(
    formats,
    dest_acc,
    input_dimensions,
    tile_dimensions,
):
    unpack_tilize(
        formats,
        unpack_to_dest=False,
        dest_acc=dest_acc,
        tile_dimensions=tile_dimensions,
        input_dimensions=input_dimensions,
    )


# _llk_unpack_tilize_main_, the tilize unpack of production, with the math thread taking its MATH_DONE post back itself: Float32 and Int32
# tilize into DEST under that handshake
@skip_for_wormhole
@parametrize(
    formats=input_output_formats([DataFormat.Float32, DataFormat.Int32], same=True),
    dest_acc=[DestAccumulation.Yes],
    tile_dimensions=[[32, 32], [16, 32]],
)
def test_unpack_tilize_main(
    formats,
    dest_acc,
    tile_dimensions,
):
    unpack_tilize(
        formats,
        unpack_to_dest=True,
        validate_lossless=formats.input_format == DataFormat.Float32,
        dest_acc=dest_acc,
        tile_dimensions=tile_dimensions,
        tilize_main=True,
    )


# _llk_unpack_tilize_main_ on narrow (32x16) tiles: Float16_b through SrcA, Float32 and Int32 into DEST under the production handshake
@skip_for_wormhole
@parametrize(
    formats=input_output_formats(
        [DataFormat.Float16_b, DataFormat.Float32, DataFormat.Int32], same=True
    ),
    dest_acc=lambda formats: (
        [DestAccumulation.No]
        if formats.input_format == DataFormat.Float16_b
        else [DestAccumulation.Yes]
    ),
)
def test_unpack_tilize_main_narrow(
    formats,
    dest_acc,
):
    unpack_tilize(
        formats,
        unpack_to_dest=formats.input_format != DataFormat.Float16_b,
        validate_lossless=formats.input_format == DataFormat.Float32,
        dest_acc=dest_acc,
        tile_dimensions=[32, 16],
        tilize_main=True,
    )


@pytest.mark.parametrize(
    "formats",
    input_output_formats([DataFormat.Float16_b, DataFormat.Float32]),
)
def test_unpack_tilize_partial_block(formats):
    unpack_tilize(formats, input_dimensions=[96, 96])


def unpack_tilize(
    formats,
    unpack_to_dest=False,
    validate_lossless=False,
    dest_acc=None,
    tile_dimensions=None,
    input_dimensions=None,
    reinit_per_block=False,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    tilize_main=False,
):
    input_dimensions = input_dimensions or [64, 64]
    # 32x32 is four faces; 16x32 and 8x32 are two. num_faces and face_r_dim follow the tile shape.
    tile_dimensions = list(tile_dimensions or [32, 32])
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dimensions)
    num_faces = num_faces_r_dim * num_faces_c_dim
    # A 16x32 tile keeps the 32x32 layout: the kernel tilizes the top 16 rows of every 32-row band
    # and the result keeps 32x32 tile slots. A tiny tile (face_r_dim < 16) is dense, as the
    # tiny-tile tilize call sites use it: input_dimensions counts 32-row tile rows and each one
    # becomes a single tile row of tile_dimensions[0] rows.
    # A narrow tile (32x16, one column of two 16-row faces) is dense as well.
    narrow_tile = face_r_dim == MAX_FACE_R_DIM and num_faces_c_dim == 1
    dense_tiles = face_r_dim < MAX_FACE_R_DIM or narrow_tile
    if dense_tiles:
        input_dimensions = [
            input_dimensions[0] // TILE_DIMENSIONS[0] * tile_dimensions[0],
            input_dimensions[1],
        ]
    layout_tile_dimensions = tile_dimensions if dense_tiles else TILE_DIMENSIONS
    if is_perf:
        src_A = src_B = None
        tile_cnt_A = tile_cnt_B = (input_dimensions[0] * input_dimensions[1]) // (
            layout_tile_dimensions[0] * layout_tile_dimensions[1]
        )
        golden_tensor = None
    else:
        src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
            stimuli_format_A=formats.input_format,
            input_dimensions_A=input_dimensions,
            stimuli_format_B=formats.input_format,
            input_dimensions_B=input_dimensions,
            **({"tile_dimensions": tile_dimensions} if dense_tiles else {}),
        )
        generate_golden = get_golden_generator(TilizeGolden)
        golden_tensor = generate_golden(
            src_A,
            input_dimensions,
            formats.output_format,
            num_faces=num_faces,
            tile_dimensions=tile_dimensions if dense_tiles else None,
        )

    num_blocks, num_tiles_in_block = _get_block_config(
        formats, dest_acc, unpack_to_dest, tile_cnt_A
    )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    test_config_kwargs = {
        "test_name": "sources/unpack_tilize_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            *([DATACOPY_FLAG("UNPACK_TILIZE_MAIN")] if tilize_main else []),
            *([DATACOPY_FLAG("UNPACK_TILIZE_NARROW")] if narrow_tile else []),
            NUM_FACES(num_faces),
            # The kernel tilizes through UNPACK_A into Dest with 16-row faces.
            DATA_COPY_TYPE(DataCopyType.A2D),
            TILE_COUNT(tile_cnt_A),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(num_tiles_in_block),
            UNPACK_TILIZE_REINIT_PER_BLOCK(reinit_per_block),
            # A template, not a runtime: the kernel inits fold face_r_dim at compile time.
            TEST_FACE_DIMS(face_r_dim=face_r_dim),
        ],
        "runtimes": [
            generate_input_dim(
                input_dimensions,
                input_dimensions,
                tile_dimensions=tuple(layout_tile_dimensions),
            ),
            NUM_FACES_R_DIM(num_faces_r_dim, num_faces_r_dim),
            NUM_FACES_C_DIM(num_faces_c_dim, num_faces_c_dim),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            **({"write_full_tiles": True} if narrow_tile else {}),
            **(
                {
                    "num_faces": num_faces,
                    "face_r_dim": face_r_dim,
                    "tile_dimensions": tile_dimensions,
                    "use_dense_tile_dimensions": True,
                }
                if dense_tiles
                else {}
            ),
        ),
        "unpack_to_dest": unpack_to_dest,
        **({"dest_acc": dest_acc} if dest_acc is not None else {}),
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    # When num_faces < 4, hardware returns full tiles (1024 elements each) but only
    # the first (num_faces * 256) elements per tile contain valid data
    if num_faces < FACES_PER_TILE and len(res_from_L1) > len(golden_tensor):
        elements_per_valid_face = (
            num_faces * ELEMENTS_PER_FACE
        )  # Valid elements per tile
        full_tile_size = (
            FACES_PER_TILE * ELEMENTS_PER_FACE
        )  # 1024 elements (full tile from hardware)
        res_tensor_list = []
        for tile_idx in range(tile_cnt_A):
            tile_start = tile_idx * full_tile_size
            # Extract only the valid faces from this tile
            tile_data = res_from_L1[tile_start : tile_start + elements_per_valid_face]
            res_tensor_list.extend(tile_data)
        res_from_L1 = res_tensor_list

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    if _is_tf32_src_path(formats, dest_acc, unpack_to_dest):
        # The shared Float32 tolerance (rtol 0.05) also passes a bf16 result, so check the
        # Tf32 truncation bit for bit: SrcA keeps 10 mantissa bits and the datacopy into a
        # 32-bit Dest and the Float32 pack are exact.
        tf32_golden = _truncate_to_tf32(golden_tensor)
        res_float32 = res_tensor.to(torch.float32)
        mismatches = (res_float32 != tf32_golden).sum().item()
        assert mismatches == 0, (
            f"Float32 tilize through SrcA does not match the Tf32-truncated golden: "
            f"{mismatches} elements differ.\n"
            f"Expected (Tf32 golden): {tf32_golden[:10]}\n"
            f"Got (result): {res_float32[:10]}"
        )
    elif validate_lossless:
        # Lossless validation
        diff = golden_tensor - res_tensor
        abs_diff = diff.abs()
        assert torch.allclose(golden_tensor, res_tensor, atol=0, rtol=1e-6), (
            f"Float32 tilize lost precision! Input and output differ.\n"
            f"Max difference: {abs_diff.max().item()}\n"
            f"Num different elements: {(abs_diff > 1e-6).sum()}\n"
            f"Expected (golden): {golden_tensor[:10]}\n"
            f"Got (result): {res_tensor[:10]}"
        )
    else:
        # Standard validation with relaxed tolerances
        assert passed_test(
            golden_tensor, res_tensor, formats.output_format, print_errors=False
        ), "Assert against golden failed"
