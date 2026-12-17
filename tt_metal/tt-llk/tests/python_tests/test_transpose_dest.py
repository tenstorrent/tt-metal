# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import torch
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    TILE_DIMENSIONS,
    DataCopyGolden,
    TransposeGolden,
    get_golden_generator,
)
from helpers.llk_params import DestAccumulation, DestSync, PerfRunType, Transpose
from helpers.param_config import (
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import BuildMode, TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_TRANSPOSE_FACES,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
)
from helpers.utils import passed_test, result_tensor

TRANSPOSE_DEST_FLOAT_FORMATS = input_output_formats(
    [
        DataFormat.Float32,
        DataFormat.Float16_b,
        DataFormat.Bfp8_b,
    ]
)


def transpose_dest_float_dest_acc(formats):
    """16-bit inputs run with both a 16-bit and a 32-bit dest; 32-bit inputs need a 32-bit dest."""
    if formats.input_format.is_32_bit():
        return [DestAccumulation.Yes]
    return [DestAccumulation.No, DestAccumulation.Yes]


def transpose_dest_float_math_transpose_faces(formats):
    """Transpose of 16-bit values in dest is supported only for math_transpose_faces = Yes."""
    if formats.input_format.is_32_bit():
        return [Transpose.Yes, Transpose.No]
    return [Transpose.Yes]


def transpose_dest_float_unpack_to_dest(formats, math_transpose_faces):
    """Lossy (unpack to src regs) and lossless (unpack to dest) transpose for 32-bit inputs.

    Covered combinations:
    1. Lossless transpose of 32-bit values in dest -> input_format=Float32, dest_acc=Yes and unpack_to_dest=True.
    2. Transpose of 32-bit values with precision loss (Float32 unpacked to src registers truncates to Tf32) ->
       input_format=Float32, dest_acc=Yes and unpack_to_dest=False.
    3. Transpose of 32-bit values with potential precision loss -> input_format=[Bfp8_b, Float16_b],
       dest_acc=Yes and unpack_to_dest=False (intermediate data is 32-bit in dest).
    4. Transpose of 16-bit values in dest -> input_format=[Float16_b, Bfp8_b],
       dest_acc=No and unpack_to_dest=False.

    math_transpose_faces = Transpose.No transposes within faces only (32-bit dest) and always unpacks to dest.
    """
    if math_transpose_faces == Transpose.Yes:
        return [False, True] if formats.input_format.is_32_bit() else [False]
    return [True]


def transpose_dest_unpack_transpose_faces(dest_acc, math_transpose_faces):
    """Unpack may swap faces only when math transposes within faces alone.

    Yes completes the full transpose, the path production transpose_tile takes with a
    32-bit dest; No keeps the face order, so the result is the within-face transpose.
    """
    if dest_acc == DestAccumulation.Yes and math_transpose_faces == Transpose.No:
        return [Transpose.Yes, Transpose.No]
    return [Transpose.No]


def transpose_dest_input_dimensions(formats, dest_acc):
    """Four Half-sync Dest blocks: four tiles per half with a 32-bit Dest, eight with 16-bit."""
    if dest_acc == DestAccumulation.Yes or formats.input_format.is_32_bit():
        return [128, 128]
    return [256, 128]


def transpose_dest_num_tiles_in_block(formats, dest_acc, dest_sync):
    """Tiles transposed per transpose_dest init.

    A full Dest section is the bulk case. Direct transpose_dest_init users re-run
    the init for very few tiles: the GDN decode step and the width cumsum
    (accumulation_tile_axis_compute) once per tile, topk_large_indices once per
    short index run. 1 and 2 time that per-init cost. The init does not depend on
    the sync mode, so only Half adds them.
    """
    _, dest_capacity = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        transpose_dest_input_dimensions(formats, dest_acc),
        TILE_DIMENSIONS,
    )
    if dest_sync == DestSync.Full:
        return [dest_capacity]
    return [1, 2, dest_capacity]


TRANSPOSE_DEST_FLOAT_SWEEP = dict(
    formats=TRANSPOSE_DEST_FLOAT_FORMATS,
    dest_acc=transpose_dest_float_dest_acc,
    math_transpose_faces=transpose_dest_float_math_transpose_faces,
    unpack_to_dest=transpose_dest_float_unpack_to_dest,
    unpack_transpose_faces=transpose_dest_unpack_transpose_faces,
    dest_sync=[DestSync.Half, DestSync.Full],
    num_tiles_in_block=transpose_dest_num_tiles_in_block,
)

TRANSPOSE_DEST_INT_SWEEP = dict(
    formats=input_output_formats([DataFormat.Int32], same=True),
    dest_acc=[DestAccumulation.Yes],
    math_transpose_faces=[Transpose.Yes, Transpose.No],
    unpack_to_dest=[True],
    unpack_transpose_faces=transpose_dest_unpack_transpose_faces,
    dest_sync=[DestSync.Half, DestSync.Full],
    num_tiles_in_block=transpose_dest_num_tiles_in_block,
)


@parametrize(**TRANSPOSE_DEST_FLOAT_SWEEP)
def test_transpose_dest_float(
    formats,
    dest_acc,
    math_transpose_faces,
    unpack_to_dest,
    unpack_transpose_faces,
    dest_sync,
    num_tiles_in_block,
):
    _run_transpose_dest(
        formats,
        dest_acc,
        math_transpose_faces,
        unpack_to_dest,
        unpack_transpose_faces,
        dest_sync,
        num_tiles_in_block,
    )


@parametrize(**TRANSPOSE_DEST_INT_SWEEP)
def test_transpose_dest_int(
    formats,
    dest_acc,
    math_transpose_faces,
    unpack_to_dest,
    unpack_transpose_faces,
    dest_sync,
    num_tiles_in_block,
):
    _run_transpose_dest(
        formats,
        dest_acc,
        math_transpose_faces,
        unpack_to_dest,
        unpack_transpose_faces,
        dest_sync,
        num_tiles_in_block,
    )


@parametrize(
    formats=input_output_formats([DataFormat.Int8], same=True),
    dest_acc=[DestAccumulation.Yes],
    math_transpose_faces=[Transpose.Yes],
    unpack_to_dest=[False],
)
def test_unpack_transpose_int8(
    formats,
    dest_acc,
    math_transpose_faces,
    unpack_to_dest,
):
    """
    Test transpose_tile with Int8 format using the haloize unpack path.

    Int8 uses the non-unpack-to-dest path in transpose_init/transpose_tile:
    the unpacker performs transpose_of_faces + within_face_16x16_transpose (haloize), and
    the math thread uses the A2D datacopy, which the LLK runs as ELWADD in 32-bit DEST to reconstruct Int8.
    Int8 math requires 32-bit DEST on Wormhole/Blackhole (asserted in the datacopy init), so only dest_acc=Yes runs.
    No _llk_math_transpose_dest_ call is made — the unpacker already produced the transposed tile.
    """
    transpose_dest_int8(formats, dest_acc, math_transpose_faces, unpack_to_dest)


@parametrize(
    formats=input_output_formats([DataFormat.Int8], same=True),
    dest_acc=[DestAccumulation.Yes],
    math_transpose_faces=[Transpose.Yes],
    unpack_to_dest=[False],
)
def test_unpack_transpose_int8_single_tile(
    formats,
    dest_acc,
    math_transpose_faces,
    unpack_to_dest,
):
    """
    Single-tile (32x32) variant of test_unpack_transpose_int8.

    Exercises the Int8 haloize unpack path on a single tile (tile_cnt == 1),
    covering the face / within-face 16x16 transpose edge case where the whole
    transpose fits in one tile rather than spanning a multi-tile grid.
    """
    transpose_dest_int8(
        formats,
        dest_acc,
        math_transpose_faces,
        unpack_to_dest,
        input_dimensions=[32, 32],
    )


def transpose_dest_int8(
    formats, dest_acc, math_transpose_faces, unpack_to_dest, input_dimensions=None
):

    if input_dimensions is None:
        input_dimensions = [64, 64]

    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    if TestConfig.BUILD_MODE != BuildMode.PRODUCE:
        t_matrix = get_golden_generator(TransposeGolden)
        # The haloize unpack path performs transpose_of_faces + within_face_16x16_transpose.
        # There is no DataCopy golden step (the A2D datacopy only moves data to DEST; it does
        # not change the transpose already done by the unpacker). Generate the golden by
        # applying both transpose steps directly to the raw input.
        golden_faces = t_matrix.transpose_faces_multi_tile(
            src_A,
            formats.output_format,
            num_tiles=tile_cnt_A,
            tilize=False,
            input_dimensions=input_dimensions,
        )
        golden_tensor = t_matrix.transpose_within_faces_multi_tile(
            golden_faces,
            formats.output_format,
            num_tiles=tile_cnt_A,
            untilize=False,
            input_dimensions=input_dimensions,
        )
    else:
        golden_tensor = []

    configuration = TestConfig(
        "sources/transpose_wh_int8_test.cpp",
        formats,
        templates=[MATH_TRANSPOSE_FACES(math_transpose_faces)],
        runtimes=[
            # The kernel hard-codes transpose_of_faces=1 (the haloize path); this
            # param is currently unused by transpose_wh_int8_test.cpp but is set to
            # Yes to stay aligned with the kernel's actual behavior.
            UNPACK_TRANS_FACES(Transpose.Yes),
            TILE_COUNT(tile_cnt_A),
            NUM_FACES(),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=unpack_to_dest,
    )

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert torch.equal(res_tensor, golden_tensor), "Assert against golden failed"


def _run_transpose_dest(
    formats,
    dest_acc,
    math_transpose_faces,
    unpack_to_dest,
    unpack_transpose_faces,
    dest_sync,
    num_tiles_in_block,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    input_dimensions = transpose_dest_input_dimensions(formats, dest_acc)

    src_A = src_B = None
    golden_tensor = None
    if is_perf:
        tile_cnt_A = tile_cnt_B = (
            input_dimensions[0]
            * input_dimensions[1]
            // (TILE_DIMENSIONS[0] * TILE_DIMENSIONS[1])
        )
    else:
        src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
            stimuli_format_A=formats.input_format,
            input_dimensions_A=input_dimensions,
            stimuli_format_B=formats.input_format,
            input_dimensions_B=input_dimensions,
        )

        # Generate custom test input stimuli to check if zeroflag fix works.
        if formats.input_format == DataFormat.Int32:
            src_A = (torch.arange(0, src_A.numel()) * 10000).reshape_as(src_A)
            src_B = (torch.arange(0, src_B.numel()) * 10000).reshape_as(src_B)

        generate_datacopy_golden = get_golden_generator(DataCopyGolden)
        datacopy_tensor = generate_datacopy_golden(
            src_A, formats.output_format, num_faces=4, input_dimensions=input_dimensions
        )

        if TestConfig.BUILD_MODE != BuildMode.PRODUCE:
            t_matrix = get_golden_generator(TransposeGolden)
            golden_tensor = datacopy_tensor
            # Unpack or math swaps the faces; with neither, each face only transposes in place.
            if (
                math_transpose_faces == Transpose.Yes
                or unpack_transpose_faces == Transpose.Yes
            ):
                golden_tensor = t_matrix.transpose_faces_multi_tile(
                    golden_tensor,
                    formats.output_format,
                    num_tiles=tile_cnt_A,
                    tilize=False,
                    input_dimensions=input_dimensions,
                )
            golden_tensor = t_matrix.transpose_within_faces_multi_tile(
                golden_tensor,
                formats.output_format,
                num_tiles=tile_cnt_A,
                untilize=False,
                input_dimensions=input_dimensions,
            )
        else:
            golden_tensor = []

    # transpose is applied per tile, so the block size only sets how many tiles
    # share one transpose_dest init and one Dest section before it is packed out.
    assert (
        tile_cnt_A % num_tiles_in_block == 0
    ), f"{tile_cnt_A} tiles do not split into blocks of {num_tiles_in_block}"
    num_blocks = tile_cnt_A // num_tiles_in_block

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=dict(
            test_name="sources/transpose_dest_test.cpp",
            formats=formats,
            templates=[
                LOOP_FACTOR(loop_factor),
                DEST_SYNC(dest_sync),
                MATH_TRANSPOSE_FACES(math_transpose_faces),
            ],
            runtimes=[
                UNPACK_TRANS_FACES(unpack_transpose_faces),
                TILE_COUNT(tile_cnt_A),
                NUM_FACES(),
                NUM_BLOCKS(num_blocks),
                NUM_TILES_IN_BLOCK(num_tiles_in_block),
            ],
            variant_stimuli=StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt_A,
                tile_count_B=tile_cnt_B,
                tile_count_res=tile_cnt_A,
            ),
            dest_acc=dest_acc,
            unpack_to_dest=unpack_to_dest,
        ),
    )

    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    if (
        unpack_to_dest == True
        and dest_acc == DestAccumulation.Yes
        and formats.input_format.is_32_bit()
        and formats.output_format.is_32_bit()
    ):
        is_equal = torch.equal(res_tensor, golden_tensor)
        assert is_equal, "Assert against golden failed"
    else:
        assert passed_test(
            golden_tensor, res_tensor, formats.output_format
        ), "Assert against golden failed"
