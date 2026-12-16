# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.data_format_inference import unpacks_to_dest
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    TILE_DIMENSIONS,
    DataCopyGolden,
    TilizeGolden,
    apply_l1_accumulation,
    get_golden_generator,
)
from helpers.llk_params import (
    DestAccumulation,
    L1Accumulation,
    PackL1AccDst,
    PackReconfig,
    PerfRunType,
    Tilize,
)
from helpers.param_config import (
    BlocksCalculationAlgorithm,
    DestSync,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import BuildMode, TestConfig
from helpers.test_variant_parameters import (
    DEST_INDEX,
    L1_ACC,
    L1_ACC_DST,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PACK_RECONFIG,
    TILE_COUNT,
    TILIZE,
    generate_input_dim,
)
from helpers.tile_constants import get_tile_params
from helpers.utils import passed_test, result_tensor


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

    return [Tilize.No, Tilize.Yes]


def get_valid_tile_dimensions_pack_l1_acc(tilize):
    """Tilize needs full 32x32 tiles (software limitation of the datacopy); otherwise 32x32 or 16x32.

    16x32 is a two-face tile with face_r_dim 16.
    """
    if tilize == Tilize.Yes:
        return [[32, 32]]
    return [[32, 32], [16, 32]]


PACK_L1_ACC_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
]


# Shared with perf_pack_l1_acc.py so the two sweeps stay aligned.
PACK_L1_ACC_SWEEP = dict(
    formats=PACK_L1_ACC_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    l1_acc=[L1Accumulation.No, L1Accumulation.Yes],
    tilize=get_valid_tilize_datacopy,
    tile_dimensions=get_valid_tile_dimensions_pack_l1_acc,
    dest_index=0,
    # [512, 64] and [192, 512] are the sizes the Quasar sweep also runs.
    input_dimensions=[
        [32, 32],
        [32, 64],
        [128, 32],
        [128, 64],
        [128, 256],
        [512, 64],
        [192, 512],
    ],
)

# The production L1 accumulation sequence (PackReconfig.L1Acc): the first block packs without
# accumulating and every later block accumulates, then accumulation is switched off. The sizes give
# 1-2 blocks ([128, 64]) and 4-8 blocks ([512, 64]) at Half Dest sync. Shared with perf_pack_l1_acc.py.
PACK_L1_ACC_RECONFIG_SWEEP = {
    **PACK_L1_ACC_SWEEP,
    "l1_acc": [L1Accumulation.Yes],
    "input_dimensions": [[128, 64], [512, 64]],
    "tile_dimensions": [[32, 32]],
    "pack_reconfig": [PackReconfig.L1Acc],
}


def pack_l1_acc_blocks(formats, dest_acc, tilize, input_dimensions):
    """(num_blocks, num_tiles_in_block) of the half-Dest split the kernel packs."""
    return get_num_blocks_and_num_tiles_in_block(
        DestSync.Half,
        dest_acc,
        formats,
        input_dimensions,
        TILE_DIMENSIONS,
        (
            BlocksCalculationAlgorithm.Standard
            if tilize == Tilize.No
            else BlocksCalculationAlgorithm.Tilize
        ),
    )


# Reduce into one tile, as SDPA's streaming max/sum reduce does: every Dest tile of a block packs
# into that block's one L1 tile, back to back. Accumulation is the point, so l1_acc is Yes only.
PACK_L1_ACC_SAME_TILE_SWEEP = {
    **PACK_L1_ACC_SWEEP,
    "l1_acc": [L1Accumulation.Yes],
    "tilize": [Tilize.No],
    "input_dimensions": [[128, 64], [512, 64]],
    "l1_acc_dst": [PackL1AccDst.SameTile],
}


def _run_pack_l1_acc_test(
    formats,
    dest_acc,
    l1_acc,
    tile_dimensions,
    tilize,
    dest_index,
    input_dimensions,
    *,
    blocks=None,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    pack_reconfig=PackReconfig.No,
    l1_acc_dst=PackL1AccDst.PerTile,
):
    """Shared body for the functional and perf L1-accumulation pack tests.

    ``blocks`` overrides the (num_blocks, num_tiles_in_block) split that Dest
    capacity would otherwise choose. ``l1_acc_dst`` selects the L1 tile each
    Dest tile packs into (see ``PackL1AccDst``).
    """
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    # num_faces follows the tile shape: 32x32 is four faces, 16x32 is two (face_r_dim stays 16).
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dimensions)
    assert face_r_dim == 16, "pack_l1_acc runs full-face tiles only"
    num_faces = num_faces_r_dim * num_faces_c_dim

    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    if tilize == Tilize.No:
        generate_golden = get_golden_generator(DataCopyGolden)
        golden_tensor = generate_golden(
            src_A, formats.output_format, num_faces, input_dimensions
        )
    else:
        generate_golden = get_golden_generator(TilizeGolden)
        golden_tensor = generate_golden(src_A, input_dimensions, formats.output_format)

    if blocks is None:
        blocks = pack_l1_acc_blocks(formats, dest_acc, tilize, input_dimensions)
    num_blocks, num_tiles_in_block = blocks

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs={
            "test_name": "sources/pack_l1_acc_test.cpp",
            "formats": formats,
            "templates": [
                TILIZE(tilize),
                LOOP_FACTOR(loop_factor),
                PACK_RECONFIG(pack_reconfig),
                L1_ACC_DST(l1_acc_dst),
            ],
            "runtimes": [
                generate_input_dim(input_dimensions, input_dimensions),
                DEST_INDEX(dest_index),
                TILE_COUNT(tile_cnt_A),
                NUM_BLOCKS(num_blocks),
                NUM_TILES_IN_BLOCK(num_tiles_in_block),
                NUM_FACES(num_faces),
                L1_ACC(l1_acc),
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
                num_faces=num_faces,
            ),
            "dest_acc": dest_acc,
            "l1_acc": l1_acc,
            "unpack_to_dest": unpacks_to_dest(formats.input_format, dest_acc, tilize),
        },
    )
    if is_perf:
        configuration.run(perf_report)
        return

    if pack_reconfig == PackReconfig.L1Acc:
        # Seed block 0 with -golden and the later blocks with golden. Block 0 must overwrite (golden): a
        # missing write leaves -golden and an accumulate gives 0. The later blocks accumulate (2 * golden).
        # Negation only flips the sign bit, so the seed is exact in every swept format.
        assert num_faces == 4, "the seeded result is written as full 32x32 tiles"
        initial_result = golden_tensor.clone().reshape(tile_cnt_A, -1)
        initial_result[:num_tiles_in_block] *= -1
        initial_result = initial_result.flatten()
        expected = golden_tensor.clone().reshape(tile_cnt_A, -1)
        expected[num_tiles_in_block:] *= 2
        expected = expected.flatten()
    elif l1_acc_dst == PackL1AccDst.SameTile:
        # Seed every result tile with -golden. The first pack into tile b must overwrite its seed, so a
        # lost overwrite adds the seed to the block sum; tiles past the last block must keep their seed.
        # Negation only flips the sign bit, so the seed is exact in every swept format.
        initial_result = _pad_tiles(-golden_tensor, tile_cnt_A)
        expected = _same_tile_golden(
            golden_tensor, tile_cnt_A, num_blocks, num_tiles_in_block, formats
        )
    else:
        initial_result = torch.zeros(tile_cnt_A * 32 * 32, dtype=golden_tensor.dtype)
        expected = golden_tensor

    _run_functional_pack_l1_acc(
        configuration, formats, tile_cnt_A, num_faces, initial_result, expected
    )


def _pad_tiles(tensor, tile_count):
    """``tensor`` laid out at the 1024-element tile stride write_matrix reads (2-face tiles fill half)."""
    tiles = tensor.reshape(tile_count, -1)
    padded = torch.zeros(tile_count, 32 * 32, dtype=tensor.dtype)
    padded[:, : tiles.shape[1]] = tiles
    return padded.flatten()


def _same_tile_golden(
    golden_tensor, tile_count, num_blocks, num_tiles_in_block, formats
):
    """Block b's tiles summed into L1 tile b in pack order; the remaining tiles keep their -golden seed."""
    tiles = golden_tensor.view(tile_count, -1)
    result = -tiles
    for block in range(num_blocks):
        start = block * num_tiles_in_block
        result[block] = apply_l1_accumulation(
            list(tiles[start : start + num_tiles_in_block]), formats.output_format
        )
    return result.flatten()


def _run_functional_pack_l1_acc(
    configuration, formats, tile_count, num_faces, initial_result, expected
):
    """Run after writing ``initial_result`` to every result tile so L1 accumulation starts from a known state."""
    configuration.generate_variant_hash()
    if TestConfig.BUILD_MODE in [BuildMode.PRODUCE, BuildMode.DEFAULT]:
        configuration.build_elfs()

    if TestConfig.BUILD_MODE == BuildMode.PRODUCE:
        pytest.skip(TestConfig.SKIP_JUST_FOR_COMPILE_MARKER)

    configuration.write_runtimes_to_L1()
    configuration.variant_stimuli.write(TestConfig.TENSIX_LOCATION)

    StimuliConfig.write_matrix(
        initial_result,
        tile_count,
        StimuliConfig.get_packer(formats.output_format),
        configuration.variant_stimuli.buf_res_addr,
        configuration.variant_stimuli.buf_res_tile_size,
        num_faces,
        configuration.variant_stimuli.face_r_dim,
        TestConfig.TENSIX_LOCATION,
        configuration.variant_stimuli.write_full_tiles,
    )

    configuration.run_elf_files()
    configuration.wait_for_tensix_operations_finished()
    res_from_L1 = configuration.variant_stimuli.collect_results(
        TestConfig.TENSIX_LOCATION
    )
    res_tensor = result_tensor(res_from_L1, formats.output_format, expected)

    assert passed_test(expected, res_tensor, formats.output_format)


@parametrize(**PACK_L1_ACC_SWEEP)
def test_pack_l1_acc(
    formats, dest_acc, l1_acc, tile_dimensions, tilize, dest_index, input_dimensions
):
    _run_pack_l1_acc_test(
        formats, dest_acc, l1_acc, tile_dimensions, tilize, dest_index, input_dimensions
    )


@parametrize(**PACK_L1_ACC_RECONFIG_SWEEP)
def test_pack_l1_acc_reconfig(
    formats,
    dest_acc,
    l1_acc,
    tile_dimensions,
    tilize,
    dest_index,
    input_dimensions,
    pack_reconfig,
):
    _run_pack_l1_acc_test(
        formats,
        dest_acc,
        l1_acc,
        tile_dimensions,
        tilize,
        dest_index,
        input_dimensions,
        pack_reconfig=pack_reconfig,
    )


@parametrize(**PACK_L1_ACC_SAME_TILE_SWEEP)
def test_pack_l1_acc_same_tile(
    formats,
    dest_acc,
    l1_acc,
    tile_dimensions,
    tilize,
    dest_index,
    input_dimensions,
    l1_acc_dst,
):
    _run_pack_l1_acc_test(
        formats,
        dest_acc,
        l1_acc,
        tile_dimensions,
        tilize,
        dest_index,
        input_dimensions,
        l1_acc_dst=l1_acc_dst,
    )


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DestAccumulation.No],
    l1_acc=[L1Accumulation.No, L1Accumulation.Yes],
    tile_dimensions=[[32, 32]],
    tilize=[Tilize.No],
    dest_index=0,
)
def test_pack_l1_acc_two_blocked_packs_of_4(
    formats, dest_acc, l1_acc, tile_dimensions, tilize, dest_index
):
    if get_chip_architecture() != ChipArchitecture.WORMHOLE:
        pytest.skip("Wormhole-specific blocked pack regression")

    _run_pack_l1_acc_test(
        formats,
        dest_acc,
        l1_acc,
        tile_dimensions,
        tilize,
        dest_index,
        [128, 64],
        blocks=(2, 4),
    )
