# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import torch
from helpers.constraints import distinct_dest_accumulation_modes
from helpers.data_format_inference import unpacks_to_dest
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    TILE_DIMENSIONS,
    DataCopyGolden,
    TransposeGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    PerfRunType,
    Transpose,
)
from helpers.param_config import (
    generate_perf_input_dimensions,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_TILES_IN_BLOCK,
    TILE_COUNT,
    UNPACK_REINIT_PERIOD,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
)
from helpers.utils import passed_test, result_tensor

UNPACK_TRANSPOSE_SWEEP = {
    # A 32-bit input needs dest_acc=Yes and unpacks straight to Dest, the path
    # production's transpose_init takes for a Float32/Int32 CB.
    "formats": input_output_formats(
        [DataFormat.Bfp8_b, DataFormat.Float16_b],
    )
    + [
        # Float16 pairs only with Float16_b, the other 16-bit float CB format,
        # so Float16 CBs are covered without a full cross product.
        InputOutputFormat(DataFormat.Float16, DataFormat.Float16),
        InputOutputFormat(DataFormat.Float16, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Int32, DataFormat.Int32),
    ],
    # WH/BH promote an outlier pair (Float16_b->Float16) to dest_acc=Yes, so it
    # keeps only Yes; asking for No too would record the same perf key twice.
    "dest_acc": lambda formats: (
        [DestAccumulation.Yes]
        if formats.input_format.is_32_bit()
        else distinct_dest_accumulation_modes(
            formats, [DestAccumulation.No, DestAccumulation.Yes]
        )
    ),
    "unpack_transpose_faces": [Transpose.No, Transpose.Yes],
    # Unpack to Dest has no within-face transpose; production transposes those
    # faces in Dest (transpose_dest) instead.
    "unpack_transpose_within_face": lambda formats: (
        [Transpose.No]
        if formats.input_format.is_32_bit()
        else [Transpose.No, Transpose.Yes]
    ),
    # At dest_acc=No, 8 tiles fill one half-Dest section (the Quasar perf tile
    # count) and 16 tiles span two, so packing the second block is checked
    # against the golden. A 32-bit Dest halves the section, doubling the blocks.
    "input_dimensions": generate_perf_input_dimensions(
        DestAccumulation.No, DestSync.Half
    )[:1]
    + [[128, 128]],
    # Tiles between unpack_A + math datacopy inits: 0 inits once, 1 before every
    # tile, 2 before every other tile. Only the transposes production's
    # transpose_init re-runs per tile take a nonzero period: faces+within for a
    # 16-bit CB, and faces-only unpack to Dest for a 32-bit CB (the Welford
    # groupnorm and fp32 layernorm loops).
    "unpack_reinit_period": lambda formats, unpack_transpose_faces, unpack_transpose_within_face: (
        [0, 1, 2]
        if unpack_transpose_faces == Transpose.Yes
        and (
            unpack_transpose_within_face == Transpose.Yes
            or formats.input_format.is_32_bit()
        )
        else [0]
    ),
}


def _transpose_golden(
    src_A,
    formats,
    tile_count,
    input_dimensions,
    unpack_transpose_faces,
    unpack_transpose_within_face,
):
    transpose = get_golden_generator(TransposeGolden)
    golden = src_A
    transpose_format = formats.input_format

    if unpack_transpose_faces == Transpose.Yes:
        golden = transpose.transpose_faces_multi_tile(
            golden,
            transpose_format,
            num_tiles=tile_count,
            input_dimensions=tuple(input_dimensions),
        )
        if transpose_format.is_block_float():
            transpose_format = DataFormat.Float16_b

    if unpack_transpose_within_face == Transpose.Yes:
        golden = transpose.transpose_within_faces_multi_tile(
            golden,
            transpose_format,
            num_tiles=tile_count,
            input_dimensions=tuple(input_dimensions),
        )

    datacopy = get_golden_generator(DataCopyGolden)
    return datacopy(
        golden,
        formats.output_format,
        input_dimensions=input_dimensions,
    )


def _run_unpack_transpose(
    formats,
    dest_acc,
    unpack_transpose_faces,
    unpack_transpose_within_face,
    input_dimensions,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    unpack_reinit_period=0,
):
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    src_A = src_B = None
    golden_tensor = None
    if not is_perf:
        src_A, tile_count, src_B, tile_count_B = generate_stimuli(
            stimuli_format_A=formats.input_format,
            input_dimensions_A=input_dimensions,
            stimuli_format_B=formats.input_format,
            input_dimensions_B=input_dimensions,
        )
        golden_tensor = _transpose_golden(
            src_A,
            formats,
            tile_count,
            input_dimensions,
            unpack_transpose_faces,
            unpack_transpose_within_face,
        )
    else:
        tile_count = (
            input_dimensions[0]
            * input_dimensions[1]
            // (TILE_DIMENSIONS[0] * TILE_DIMENSIONS[1])
        )
        tile_count_B = tile_count

    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half,
        dest_acc,
        formats,
        input_dimensions,
        TILE_DIMENSIONS,
    )

    test_config_kwargs = {
        "test_name": "sources/unpack_transpose_test.cpp",
        "formats": formats,
        "templates": [LOOP_FACTOR(loop_factor)],
        "runtimes": [
            TILE_COUNT(tile_count),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(num_tiles_in_block),
            UNPACK_TRANS_FACES(unpack_transpose_faces),
            UNPACK_TRANS_WITHIN_FACE(unpack_transpose_within_face),
            UNPACK_REINIT_PERIOD(unpack_reinit_period),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_count,
            tile_count_B=tile_count_B,
            tile_count_res=tile_count,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": unpacks_to_dest(formats.input_format, dest_acc),
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    result = configuration.run().result
    result = result_tensor(result, formats.output_format, golden_tensor)
    if (
        formats.input_format.is_32_bit() and formats.output_format.is_32_bit()
    ) or formats.input_format == formats.output_format == DataFormat.Float16:
        # Unpack to Dest and a 32-bit pack move the bits unchanged, and Float16
        # fits SrcA and either Dest width, so a drop to tf32 or bf16 precision
        # must fail.
        assert torch.equal(result, golden_tensor), "Assert against golden failed"
    else:
        assert passed_test(golden_tensor, result, formats.output_format)


@parametrize(**UNPACK_TRANSPOSE_SWEEP)
def test_unpack_transpose(
    formats,
    dest_acc,
    unpack_transpose_faces,
    unpack_transpose_within_face,
    input_dimensions,
    unpack_reinit_period,
):
    _run_unpack_transpose(
        formats,
        dest_acc,
        unpack_transpose_faces,
        unpack_transpose_within_face,
        input_dimensions,
        unpack_reinit_period=unpack_reinit_period,
    )
