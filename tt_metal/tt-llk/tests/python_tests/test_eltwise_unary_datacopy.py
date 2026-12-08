# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from conftest import skip_for_wormhole
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import (
    get_valid_dest_accumulation_modes,
)
from helpers.data_format_inference import unpacks_to_dest
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    TILE_DIMENSIONS,
    DataCopyGolden,
    TilizeGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    BlocksCalculationAlgorithm,
    DestAccumulation,
    DestSync,
    PerfRunType,
    Tilize,
)
from helpers.param_config import (
    DATACOPY_SHARED_INPUT_DIMENSIONS,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    DATACOPY_FLAG,
    DATACOPY_RECONFIG_FROM_16B,
    DATACOPY_Z_STRIDE_PER_TILE,
    DEST_INDEX,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    TILE_COUNT,
    TILIZE,
    UNPACK_BLOCK,
    generate_input_dim,
)
from helpers.tile_constants import get_tile_params
from helpers.utils import passed_test, result_tensor

# Sub-byte block-float formats need extra handling: tilize is unsupported and
# the golden must round-trip the input through the format's quantization to
# match what the hardware actually sees after unpack from L1.
SUB_BYTE_BFP_FORMATS = (DataFormat.Bfp4_b, DataFormat.Bfp2_b)


def get_valid_tilize_datacopy(formats):
    """
    Get valid tilize options for _llk_math_eltwise_unary_datacopy_

    - Blackhole and Wormhole have differing APIs:
        - Blackhole: Has tilize argument (SW workaround for HW bug)
        - Wormhole: No tilize argument (No SW workaround needed)
    - Tilize cannot be enabled if input format is Bfp8_b (HW limitation)

    Therefore we only test tilization on Blackhole
    """

    chip_arch = get_chip_architecture()

    if chip_arch == ChipArchitecture.WORMHOLE:
        return [Tilize.No]

    if formats.input_format == DataFormat.Bfp8_b:
        return [Tilize.No]

    if formats.input_format == DataFormat.Fp8_e4m3:
        return [Tilize.No]

    return [Tilize.No, Tilize.Yes]


def get_valid_tile_dimensions_datacopy(tilize):
    """
    Get valid tile shapes for _llk_math_eltwise_unary_datacopy_

    - The tile must be a full 32x32 (four faces) when tilization is enabled (SW limitation)
    - Otherwise it can be 16x16 (one face), 16x32 (two faces) or 32x32 (four faces)
    """

    if tilize == Tilize.Yes:
        return [[32, 32]]

    return [[16, 16], [16, 32], [32, 32]]


DATACOPY_FORMATS = input_output_formats(
    [
        DataFormat.Float32,
        DataFormat.Float16_b,
        DataFormat.Bfp8_b,
        DataFormat.Fp8_e4m3,
    ]
)

SUB_BYTE_DATACOPY_FORMATS = [
    fmt
    for fmt in input_output_formats(
        [
            *SUB_BYTE_BFP_FORMATS,
            DataFormat.Float16_b,
            DataFormat.Bfp8_b,
            DataFormat.Float32,
        ]
    )
    if fmt.input_format in SUB_BYTE_BFP_FORMATS
    or fmt.output_format in SUB_BYTE_BFP_FORMATS
]

# Shared with perf_eltwise_unary_datacopy.py so the two sweeps stay aligned.
DATACOPY_SWEEP = dict(
    formats=DATACOPY_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=get_valid_tile_dimensions_datacopy,
    tilize=get_valid_tilize_datacopy,
    input_dimensions=DATACOPY_SHARED_INPUT_DIMENSIONS,
)
DATACOPY_SUB_BYTE_SWEEP = dict(
    formats=SUB_BYTE_DATACOPY_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=get_valid_tile_dimensions_datacopy,
    tilize=Tilize.No,
    input_dimensions=[[32, 32], [64, 64], [32, 256], [128, 256]],
)

# The shape whose DEST blocks are full (8 tiles at 16 bit, 4 at 32 bit).
DATACOPY_BLOCK_SWEEP = dict(
    formats=DATACOPY_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=[[16, 16], [16, 32], [32, 32]],
    tilize=Tilize.No,
    input_dimensions=[[128, 256]],
)
DATACOPY_SUB_BYTE_BLOCK_SWEEP = dict(
    formats=SUB_BYTE_DATACOPY_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=[[32, 32]],
    tilize=Tilize.No,
    input_dimensions=[[128, 256]],
)


def _run_unary_datacopy_test(
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
    *,
    quantize_golden_input: bool = False,
    is_perf: bool = False,
    perf_report=None,
    run_types=None,
    loop_factor: int = 1,
    z_stride_per_tile=None,  # None: the kernel's default
    reconfig_from_16b: bool = False,  # srcA configured for Float16_b, then reconfigured to the operand's format
    unpack_block: bool = False,
    early_poll: bool = False,  # _llk_unpack_A_ early_context_poll
    math_risc_ack: bool = False,  # main's unpack to dest handshake on both threads
    page_tiles: int = 1,  # L1 tiles per CB page of the A operand; the others are sentinels
    dest_sync: DestSync = DestSync.Half,
    dest_index: int = 0,  # first DEST tile of the block
    neighbours=None,  # (tiles per block, sections): fill each section from operand B, then block-copy operand A over its range
):
    """Shared body for the unary datacopy tests.

    When ``quantize_golden_input`` is True, the input is passed to
    :class:`DataCopyGolden` so it can apply the format-specific round-trip
    quantization (needed for sub-byte block-float inputs whose unpacked
    values differ from the raw stimuli).
    """

    if get_chip_architecture() == ChipArchitecture.WORMHOLE and (
        formats.input_format == DataFormat.Fp8_e4m3
        or formats.output_format == DataFormat.Fp8_e4m3
    ):
        pytest.skip("Fp8_e4m3 not supported on wormhole")

    # num_faces follows the tile shape: 16x16 is one face, 16x32 two, 32x32 four (face_r_dim 16).
    _, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dimensions)
    num_faces = num_faces_r_dim * num_faces_c_dim

    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    if tilize == Tilize.No:
        generate_golden = get_golden_generator(DataCopyGolden)
        golden_kwargs = (
            {"input_format": formats.input_format} if quantize_golden_input else {}
        )
        golden_tensor = generate_golden(
            src_A,
            formats.output_format,
            num_faces,
            input_dimensions,
            **golden_kwargs,
        )
    else:
        generate_golden = get_golden_generator(TilizeGolden)
        golden_tensor = generate_golden(src_A, input_dimensions, formats.output_format)

    unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc, tilize)

    blocks_calculation_algorithm = (
        BlocksCalculationAlgorithm.Standard
        if tilize == Tilize.No
        else BlocksCalculationAlgorithm.Tilize
    )
    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half,
        dest_acc,
        formats,
        input_dimensions,
        TILE_DIMENSIONS,
        blocks_calculation_algorithm,
    )

    tile_cnt_res = tile_cnt_A
    if neighbours is not None:
        # Each DEST section holds the tiles of operand B (per tile unpack to dest) and the block of operand A over [dest_index, dest_index +
        # block_tiles); the whole section is packed, so the tiles before and after the block must stay operand B
        block_tiles, sections = neighbours
        dest_tiles = 4 if dest_acc == DestAccumulation.Yes else 8
        section_tiles = dest_tiles * (2 if dest_sync == DestSync.Full else 1)
        assert dest_index + block_tiles <= section_tiles
        src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
            stimuli_format_A=formats.input_format,
            input_dimensions_A=[32, 32 * block_tiles * sections],
            stimuli_format_B=formats.input_format,
            input_dimensions_B=[32, 32 * section_tiles * sections],
        )
        tiles_a = src_A.reshape(tile_cnt_A, -1)
        golden = src_B.reshape(tile_cnt_B, -1).clone()
        for section in range(sections):
            first = section * section_tiles + dest_index
            golden[first : first + block_tiles] = tiles_a[
                section * block_tiles : (section + 1) * block_tiles
            ]
        golden_tensor = golden.reshape(-1)
        num_blocks, num_tiles_in_block, tile_cnt_res = (
            sections,
            block_tiles,
            tile_cnt_B,
        )

    # A CB page of page_tiles tiles holds one tile of the operand and sentinels; the golden is made from the operand alone
    if page_tiles > 1:
        tiles = src_A.reshape(tile_cnt_A, -1)
        paged = tiles.new_empty(tile_cnt_A, page_tiles, tiles.shape[1])
        paged[:, 0] = tiles
        paged[:, 1:] = (-tiles - 7).unsqueeze(1)
        src_A = paged.reshape(-1)

    # Blocks of two or more tiles pack with one block run under the block unpack; uncompressed four-face
    # tiles lie back to back in L1 like CB pages, so the block unpack walks from one into the next.
    pack_block = unpack_block and num_tiles_in_block > 1 and neighbours is None
    back_to_back = (
        unpack_block
        and num_faces == 4
        and not unpack_to_dest
        and not formats.input_format.is_block_float()
        and not formats.input_format.is_mx_format()
    )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    test_config_kwargs = {
        "test_name": "sources/eltwise_unary_datacopy_test.cpp",
        "formats": formats,
        "templates": [
            generate_input_dim(input_dimensions, input_dimensions),
            TILIZE(tilize),
            *(
                []
                if z_stride_per_tile is None
                else [DATACOPY_Z_STRIDE_PER_TILE(z_stride_per_tile)]
            ),
            *([DATACOPY_RECONFIG_FROM_16B()] if reconfig_from_16b else []),
            UNPACK_BLOCK(unpack_block),  # always present: one report schema
            *[
                DATACOPY_FLAG(name)
                for name, on in (
                    ("DATACOPY_PACK_BLOCK", pack_block),
                    ("DATACOPY_TILES_BACK_TO_BACK", back_to_back),
                    ("DATACOPY_EARLY_POLL", early_poll),
                    ("DATACOPY_MATH_RISC_ACK", math_risc_ack),
                    ("DATACOPY_PAGE_TWO_TILES", page_tiles == 2),
                    ("DATACOPY_SYNC_FULL", dest_sync == DestSync.Full),
                    ("DATACOPY_NEIGHBOURS", neighbours is not None),
                )
                if on
            ],
        ],
        "runtimes": [
            DEST_INDEX(dest_index),
            TILE_COUNT(tile_cnt_res),
            NUM_FACES(num_faces),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(num_tiles_in_block),
            LOOP_FACTOR(loop_factor),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A * page_tiles,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_res,
            num_faces=num_faces,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": unpack_to_dest,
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

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(golden_tensor, res_tensor, formats.output_format)
    # A 32-bit input unpacks to DEST, so the copy is exact; the Float32 tolerance of passed_test would hide a stride error
    if (
        z_stride_per_tile is not None
        and formats.input_format == formats.output_format == DataFormat.Float32
    ):
        assert torch.equal(golden_tensor, res_tensor)


@parametrize(**DATACOPY_SWEEP)
def test_eltwise_unary_datacopy(
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
):
    _run_unary_datacopy_test(
        formats, dest_acc, tile_dimensions, tilize, input_dimensions
    )


@parametrize(**DATACOPY_SUB_BYTE_SWEEP)
def test_eltwise_unary_datacopy_sub_byte_bfp(
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        tile_dimensions,
        tilize,
        input_dimensions,
        quantize_golden_input=True,
    )


# Float32 into a 32-bit DEST unpacks to DEST; the Z stride rewrite around each tile (main) and its absence must agree.
DATACOPY_Z_STRIDE_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float32]),
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=[[16, 16], [16, 32], [32, 32]],
    tilize=Tilize.No,
    input_dimensions=[[64, 64], [128, 256]],
    z_stride_per_tile=[False, True],
)


@skip_for_wormhole
@parametrize(**DATACOPY_Z_STRIDE_SWEEP)
def test_eltwise_unary_datacopy_z_stride(
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
    z_stride_per_tile,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        tile_dimensions,
        tilize,
        input_dimensions,
        z_stride_per_tile=z_stride_per_tile,
    )


# The same sweep after a srcA reconfig from Float16_b: the reconfig writes the canonical Z stride, so the default path (False) and main's
# per tile rewrite (True) must agree there too.
DATACOPY_Z_STRIDE_RECONFIG_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float32]),
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=[[32, 32]],
    tilize=Tilize.No,
    input_dimensions=[[64, 64], [128, 256]],
    z_stride_per_tile=[False, True],
)


@skip_for_wormhole
@parametrize(**DATACOPY_Z_STRIDE_RECONFIG_SWEEP)
def test_eltwise_unary_datacopy_z_stride_after_reconfig(
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
    z_stride_per_tile,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        tile_dimensions,
        tilize,
        input_dimensions,
        z_stride_per_tile=z_stride_per_tile,
        reconfig_from_16b=True,
    )


@skip_for_wormhole
@parametrize(**DATACOPY_BLOCK_SWEEP)
def test_eltwise_unary_datacopy_block(
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
):
    _run_unary_datacopy_test(
        formats, dest_acc, tile_dimensions, tilize, input_dimensions, unpack_block=True
    )


@skip_for_wormhole
@parametrize(**DATACOPY_SUB_BYTE_BLOCK_SWEEP)
def test_eltwise_unary_datacopy_sub_byte_bfp_block(
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        tile_dimensions,
        tilize,
        input_dimensions,
        quantize_golden_input=True,
        unpack_block=True,
    )


# The early context poll of the per tile unpack, alone, with main's unpack to dest handshake (the production one), and both: the plain
# A2D copy (Float16_b) and Float32 unpack to dest, with 32 and 4 tiles so the unpack context flips repeat.
DATACOPY_EARLY_POLL_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32]),
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=[[32, 32]],
    tilize=Tilize.No,
    input_dimensions=[[64, 64], [128, 256]],
    early_poll_and_ack=[(True, False), (False, True), (True, True)],
)


@skip_for_wormhole
@parametrize(**DATACOPY_EARLY_POLL_SWEEP)
def test_eltwise_unary_datacopy_early_poll(
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
    early_poll_and_ack,
):
    early_poll, math_risc_ack = early_poll_and_ack
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        tile_dimensions,
        tilize,
        input_dimensions,
        early_poll=early_poll,
        math_risc_ack=math_risc_ack,
    )


# Float32 into a 32-bit DEST unpacks to DEST through the block call; the CB pages are two tiles long (tile_stride_16B is the page, not the
# tile), the block handshake stays one per block. 2, 3 and 4 tile blocks, and eight blocks of four.
DATACOPY_PAGE_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float32]),
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=[[32, 32]],
    tilize=Tilize.No,
    input_dimensions=[[32, 64], [32, 96], [64, 64], [128, 256]],
)


@skip_for_wormhole
@parametrize(**DATACOPY_PAGE_SWEEP)
def test_eltwise_unary_datacopy_block_page(
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        tile_dimensions,
        tilize,
        input_dimensions,
        unpack_block=True,
        page_tiles=2,
    )


# Blocks of 32-bit tiles at full sync, crossing the half boundary of DEST, from a nonzero DEST tile, and of 2 and 3 tiles (a block that does
# not fill its half takes the per tile clear loop). Every section is filled with the tiles of operand B first; the tiles around the block must
# keep them. (dest index, tiles per block), per DEST sync.
DATACOPY_NEIGHBOUR_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float32]),
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=[[32, 32]],
    tilize=Tilize.No,
    input_dimensions=[[32, 32]],
    dest_sync_and_block=[
        (DestSync.Half, 0, 2),
        (DestSync.Half, 0, 3),
        (DestSync.Half, 1, 2),
        (DestSync.Half, 1, 3),
        (DestSync.Half, 2, 2),
        (DestSync.Full, 0, 2),
        (DestSync.Full, 0, 3),
        (DestSync.Full, 0, 8),
        (DestSync.Full, 2, 3),
        (DestSync.Full, 2, 4),
        (DestSync.Full, 3, 4),
        (DestSync.Full, 4, 4),
        (DestSync.Full, 5, 3),
    ],
)


@skip_for_wormhole
@parametrize(**DATACOPY_NEIGHBOUR_SWEEP)
def test_eltwise_unary_datacopy_block_sections(
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
    dest_sync_and_block,
):
    dest_sync, dest_index, block_tiles = dest_sync_and_block
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        tile_dimensions,
        tilize,
        input_dimensions,
        unpack_block=True,
        dest_sync=dest_sync,
        dest_index=dest_index,
        neighbours=(block_tiles, 3),
    )
