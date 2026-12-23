# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import torch
from conftest import skip_for_wormhole
from helpers.data_format_inference import unpacks_to_dest
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    BroadcastGolden,
    get_golden_generator,
    quantize_input_to_unpack_format,
)
from helpers.llk_params import BroadcastType, DestAccumulation, DestSync, format_dict
from helpers.param_config import input_output_formats, parametrize
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    BROADCAST_TYPE,
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    TILE_COUNT,
)
from helpers.utils import passed_test, result_tensor

# DEST tiles per pair: the broadcast (column, row or scalar) of a tile of A, then the plain copy of a tile of B, from DEST tile 4 of the 8 tile
# full sync section, where the broadcast leaves a math DEST offset of 256 and more. The packed tiles are the ones the section writes.
PAIRS = 2


def _run_bcast_col_restore(formats, sections, broadcast_type):
    """A plain unpack to dest copy after a column, row or scalar broadcast in the same full sync section is exact."""
    tiles = sections * PAIRS
    dimensions = [32, 32 * tiles]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=dimensions,
    )

    column = get_golden_generator(BroadcastGolden)(
        broadcast_type,
        src_A,
        formats.output_format,
        num_faces=4,
        tile_cnt=tile_cnt_A,
        face_r_dim=16,
    ).reshape(tiles, -1)
    plain = (
        quantize_input_to_unpack_format(src_B, formats.input_format)
        .to(format_dict[formats.output_format])
        .reshape(tiles, -1)
    )
    golden_tensor = torch.stack((column, plain), dim=1).reshape(-1)

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=None,
        test_config_kwargs={
            "test_name": "sources/unpack_A_bcast_col_restore_test.cpp",
            "formats": formats,
            "templates": [
                DEST_SYNC(DestSync.Full),
                BROADCAST_TYPE(broadcast_type),
                LOOP_FACTOR(1),
            ],
            "runtimes": [
                NUM_FACES(4),
                TILE_COUNT(2 * tiles),
                NUM_BLOCKS(sections),
                NUM_TILES_IN_BLOCK(PAIRS),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt_A,
                tile_count_B=tile_cnt_B,
                tile_count_res=2 * tiles,
                num_faces=4,
            ),
            "dest_acc": DestAccumulation.Yes,
            "unpack_to_dest": unpacks_to_dest(
                formats.input_format, DestAccumulation.Yes
            ),
        },
    )

    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(golden_tensor, res_tensor, formats.output_format)
    assert torch.equal(golden_tensor, res_tensor), "the copy must be exact"


@skip_for_wormhole
@parametrize(
    formats=input_output_formats([DataFormat.Float32, DataFormat.Int32], same=True),
    sections=[1, 3],
)
def test_unpack_a_bcast_col_restore(formats, sections):
    """A plain unpack to dest copy after a column broadcast in the same full sync section is exact."""
    _run_bcast_col_restore(formats, sections, BroadcastType.Column)


@skip_for_wormhole
@parametrize(
    formats=input_output_formats([DataFormat.Float32, DataFormat.Int32], same=True),
    sections=[1, 3],
    broadcast_type=[BroadcastType.Row, BroadcastType.Scalar],
)
def test_unpack_a_bcast_restore_row_scalar(formats, sections, broadcast_type):
    """The same after a row or scalar broadcast."""
    _run_bcast_col_restore(formats, sections, broadcast_type)


FILL_TILES = 8
BCAST_DEST_TILE = 4
COPY_DEST_TILE = 1


def _run_bcast_lower_copy(formats, broadcast_type, pairs):
    """Section 1 fills the 8 DEST tiles; section 2 broadcasts to DEST tile 4 + 2 * pair, plain copies to tile 1 + 2 * pair, packs all 8 tiles."""
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=[32, 32 * (FILL_TILES + pairs)],
        stimuli_format_B=formats.input_format,
        input_dimensions_B=[32, 32 * pairs],
    )
    out_dtype = format_dict[formats.output_format]
    fill = (
        quantize_input_to_unpack_format(src_A, formats.input_format)
        .to(out_dtype)
        .reshape(FILL_TILES + pairs, -1)[:FILL_TILES]
    )
    broadcast = get_golden_generator(BroadcastGolden)(
        broadcast_type,
        src_A.reshape(-1)[FILL_TILES * 1024 :],
        formats.output_format,
        num_faces=4,
        tile_cnt=pairs,
        face_r_dim=16,
    ).reshape(pairs, -1)
    plain = (
        quantize_input_to_unpack_format(src_B, formats.input_format)
        .to(out_dtype)
        .reshape(pairs, -1)
    )
    section_2 = torch.zeros(FILL_TILES, fill.shape[1], dtype=out_dtype)
    written = []
    for pair in range(pairs):
        section_2[BCAST_DEST_TILE + 2 * pair] = broadcast[pair]
        section_2[COPY_DEST_TILE + 2 * pair] = plain[pair]
        written += [BCAST_DEST_TILE + 2 * pair, COPY_DEST_TILE + 2 * pair]
    golden_tensor = torch.cat((fill, section_2), 0).reshape(-1)

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=None,
        test_config_kwargs={
            "test_name": "sources/unpack_A_bcast_lower_copy_test.cpp",
            "formats": formats,
            "templates": [
                DEST_SYNC(DestSync.Full),
                BROADCAST_TYPE(broadcast_type),
                LOOP_FACTOR(1),
            ],
            "runtimes": [
                NUM_FACES(4),
                TILE_COUNT(2 * FILL_TILES),
                NUM_TILES_IN_BLOCK(pairs),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt_A,
                tile_count_B=tile_cnt_B,
                tile_count_res=2 * FILL_TILES,
                num_faces=4,
            ),
            "dest_acc": DestAccumulation.Yes,
            "unpack_to_dest": unpacks_to_dest(
                formats.input_format, DestAccumulation.Yes
            ),
        },
    )

    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)
    golden_tiles = golden_tensor.reshape(2 * FILL_TILES, -1)
    result_tiles = res_tensor.reshape(2 * FILL_TILES, -1)

    # Section 1 and the tiles section 2 writes are exact. Of the tiles it does not write, the upper half ones (a clear aimed one bank up from a
    # plain copy lands there) must read zero in both formats; the whole of them in Int32.
    checked = [FILL_TILES + t for t in written] + list(range(FILL_TILES))
    for tile in range(FILL_TILES):
        if tile not in written and (
            formats.input_format == DataFormat.Int32 or tile >= BCAST_DEST_TILE
        ):
            checked.append(FILL_TILES + tile)
    bad = [
        t for t in sorted(checked) if not torch.equal(golden_tiles[t], result_tiles[t])
    ]
    assert not bad, f"packed tiles that differ from the golden: {bad}"


@skip_for_wormhole
@parametrize(
    formats=input_output_formats([DataFormat.Float32, DataFormat.Int32], same=True),
    broadcast_type=[BroadcastType.Column, BroadcastType.Row, BroadcastType.Scalar],
    pairs=[1, 2],
)
def test_unpack_a_bcast_restore_lower_copy(formats, broadcast_type, pairs):
    """A plain copy to the lower half of a full sync section after a broadcast to its upper half clears the flags of its own tile only."""
    _run_bcast_lower_copy(formats, broadcast_type, pairs)
