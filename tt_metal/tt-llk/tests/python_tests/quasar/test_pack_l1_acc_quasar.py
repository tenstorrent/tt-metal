# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from typing import List

import pytest
import torch
from helpers.constraints import is_valid_quasar_dest_mode_conversion
from helpers.data_format_inference import infer_data_formats, unpacks_to_dest
from helpers.format_config import DataFormat, FormatConfig
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    DataCopySpec,
    PackEffects,
    get_golden,
)
from helpers.llk_params import (
    DataCopyType,
    DestAccumulation,
    L1Accumulation,
    PackL1AccDst,
    PerfRunType,
    ReluConfig,
)
from helpers.param_config import (
    BlocksCalculationAlgorithm,
    flat_axes,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
    quasar_dest_sync_modes,
    quasar_mx_smoke,
    runtime,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import (
    BootMode,
    should_compute_direct_golden,
    skip_if_direct_golden_unsupported,
)
from helpers.test_variant_parameters import (
    DEST_SYNC,
    L1_ACC,
    L1_ACC_DST,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    RELU_CONFIG,
    TEST_FACE_DIMS,
    TILE_COUNT,
    generate_input_dim,
)
from helpers.tile_constants import FACE_C_DIM, get_tile_params
from helpers.utils import passed_test, result_tensor

INPUT_DIMENSIONS = [[512, 64], [192, 512]]
TILE_DIMENSIONS = [32, 32]
# Complete list of formats that are supported with L1 accumulation as the
# OUTPUT format. MX formats (MxInt8) are allowed only as INPUT — accumulation
# happens on the packed output in L1, and MX formats do not support L1 acc.
PACK_L1_ACC_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
        DataFormat.Int32,
        DataFormat.Int8,
        DataFormat.UInt8,
    ]
) + quasar_mx_smoke(DataFormat.MxInt8, DataFormat.Float16_b)


def generate_qsr_pack_l1_acc_combinations(
    formats_list: List[FormatConfig],
):
    """
    Generate pack combinations for Quasar pack with L1 accumulation tests.

    Args:
        formats_list: List of input/output format pairs

    Returns:
        List of (format, dest_acc) tuples
    """

    def is_supported_format_conversion(in_fmt, out_fmt):
        """Check if the format conversion is supported by packer. These format conversions are NOT dependent on the dest register mode."""
        # Skip if mixing integer and non-integer formats
        if in_fmt.is_integer() ^ out_fmt.is_integer():
            return False
        # MX formats are not L1-accumulation-capable as the output; allow them
        # only on the input side.
        if out_fmt.is_mx_format():
            return False
        return True

    def get_dest_acc_modes(in_fmt):
        """Determine valid dest register modes depending on the input format."""
        # Int32, Float32 (unpack_to_dest) requires 32bit mode dest register
        if in_fmt.is_32_bit():
            return (DestAccumulation.Yes,)
        return (DestAccumulation.No, DestAccumulation.Yes)

    combinations = []
    for fmt in formats_list:
        in_fmt, out_fmt = fmt.input_format, fmt.output_format

        if not is_supported_format_conversion(in_fmt, out_fmt):
            continue

        for dest_acc in get_dest_acc_modes(in_fmt):
            if is_valid_quasar_dest_mode_conversion(in_fmt, out_fmt, dest_acc):
                combinations.append((fmt, dest_acc))

    return combinations


# Column names of the tuples ``generate_qsr_pack_l1_acc_combinations`` returns.
PACK_L1_ACC_FLAT_NAMES = (
    "formats",
    "dest_acc",
)
ALL_PACK_L1_ACC_COMBINATIONS = generate_qsr_pack_l1_acc_combinations(
    PACK_L1_ACC_FORMATS
)
# Yes: the first block overwrites the output and later blocks accumulate onto it. No: every
# block overwrites, so the output holds the last block. Shared with the perf module.
L1_ACC_MODES = [L1Accumulation.No, L1Accumulation.Yes]

# Reduce into one tile, as SDPA's streaming max/sum reduce does: every Dest tile of a block packs into
# that block's one L1 tile. Accumulation is the point, so l1_acc is Yes only. The sizes and axis
# values match the Wormhole/Blackhole same-tile sweep; shared with the perf module.
SAME_TILE_INPUT_DIMENSIONS = [[128, 64], [512, 64]]
SAME_TILE_AXES = {
    "l1_acc": [L1Accumulation.Yes],
    "l1_acc_dst": [PackL1AccDst.SameTile],
}


INT32_MAX = 2**31 - 1


def narrowing_int_spec(formats: FormatConfig, num_partials: int):
    """Integer stimuli whose sum of *num_partials* partials still fits the output format.

    A saturated output hides a missing accumulation: the partial sum reaches the same limit as
    the full one, and the l1_acc=No golden equals the accumulated one. With every partial and
    the running sum in range, nothing saturates. The defaults saturate an 8-bit output from any
    integer input ([0, 62] Int8, [0, 126] UInt8 over 16 same-tile partials) and an Int32 output
    from Int32 input. UInt8 outputs stay non-negative: their packer keeps the magnitude, so a
    negative partial would not subtract. The generator clamps a UInt8 input to non-negative.
    8-bit inputs into Int32 cannot saturate and keep the default.
    """
    out_fmt = formats.output_format
    if out_fmt == DataFormat.Int8:
        bound = 127 // num_partials  # sign-magnitude Int8 holds [-127, 127]
        return StimuliSpec.uniform(low=-bound, high=bound)
    if out_fmt == DataFormat.UInt8:
        return StimuliSpec.uniform(low=0, high=255 // num_partials)
    if out_fmt == DataFormat.Int32 and formats.input_format == DataFormat.Int32:
        return StimuliSpec.uniform(low=0, high=INT32_MAX // num_partials)
    return None


class SeededResultStimuli(StimuliConfig):
    """Write ``result_seed`` over the Res region after the stimuli (perf passes None: no seed).

    The first pack into each output tile must overwrite the seed, so a lost overwrite adds the
    seed to the result and fails the golden instead of accumulating onto zeroed or stale L1.
    """

    def __init__(self, *args, result_seed, **kwargs):
        super().__init__(*args, **kwargs)
        self.result_seed = result_seed

    def write(self, location="0,0"):
        super().write(location)
        StimuliConfig.write_matrix_w_tile_dimensions(
            self.result_seed,
            self.tile_count_res,
            StimuliConfig.get_packer(self.stimuli_res_format),
            self.buf_res_addr,
            self.buf_res_tile_size,
            self.num_faces,
            self.face_r_dim,
            self.tile_dimensions,
            location,
        )


def overwrite_seed(golden: torch.Tensor, output_format: DataFormat) -> torch.Tensor:
    """-golden, so a lost overwrite turns a tile into ~0; UInt8 cannot hold it, so it gets golden
    and a lost overwrite doubles every nonzero sum. Negation only flips the sign, so it is exact.
    """
    if output_format == DataFormat.UInt8:
        return golden.clone()
    return -golden


@pytest.mark.quasar
@parametrize(
    **flat_axes(PACK_L1_ACC_FLAT_NAMES, ALL_PACK_L1_ACC_COMBINATIONS),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    l1_acc=L1_ACC_MODES,
    input_dimensions=runtime(INPUT_DIMENSIONS),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_pack_l1_acc_quasar(
    formats,
    dest_acc,
    dest_sync,
    l1_acc,
    input_dimensions,
    run_types,
    loop_factor,
    boot_mode=BootMode.DEFAULT,
    *,
    is_perf=False,
    perf_report=None,
    l1_acc_dst=PackL1AccDst.PerTile,
):
    tile_rows, tile_cols = TILE_DIMENSIONS
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(
        [tile_rows, tile_cols]
    )
    num_faces = num_faces_r_dim * num_faces_c_dim

    rows, cols = input_dimensions
    tile_cnt = (rows // tile_rows) * (cols // tile_cols)

    output_num_blocks, output_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        input_dimensions,
        TILE_DIMENSIONS,
        BlocksCalculationAlgorithm.Standard,
    )

    same_tile = l1_acc_dst == PackL1AccDst.SameTile
    stimuli_spec = narrowing_int_spec(
        formats, output_tiles_in_block if same_tile else output_num_blocks
    )
    src_A, _, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        tile_dimensions=TILE_DIMENSIONS,
        spec_A=stimuli_spec,
        spec_B=stimuli_spec,
    )

    unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc)

    # What the StimuliConfig below writes to L1: the tensors, unless the golden
    # has already packed them.
    stimuli_A, stimuli_B = src_A, src_B
    # Bound either way, so a run mode that reaches the comparison without a
    # golden fails on the assert instead of a NameError.
    golden_tensor = None
    if not is_perf:
        skip_if_direct_golden_unsupported("the heavyweight datacopy golden")
    if not is_perf and should_compute_direct_golden():
        # The kernel copies through SrcA unless it unpacks straight to Dest.
        golden = get_golden(
            DataCopySpec(None if unpack_to_dest else DataCopyType.A2D), QUASAR
        )
        stimuli_A, stimuli_B = golden.pack_stimuli(
            [src_A, src_B],
            formats.input_format,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
        )
        tile_bytes = len(stimuli_A) // tile_cnt
        tiles = [
            stimuli_A[tile * tile_bytes : (tile + 1) * tile_bytes]
            for tile in range(tile_cnt)
        ]
        if same_tile:
            # L1 tile b holds block b's tiles summed in pack order, so partial t
            # is tile t of every block.
            partials = [
                b"".join(tiles[tile::output_tiles_in_block])
                for tile in range(output_tiles_in_block)
            ]
        else:
            # Block b's tiles accumulate onto the same output tiles as every
            # other block.
            starts = [
                block * output_tiles_in_block for block in range(output_num_blocks)
            ]
            partials = [
                b"".join(tiles[start : start + output_tiles_in_block])
                for start in starts
            ]
        # Without L1 accumulation every partial overwrites, so L1 ends up
        # holding the last one.
        if l1_acc == L1Accumulation.No:
            partials = partials[-1:]
        # A Float32 input does not name its own register family, so a 16-bit
        # Dest needs the format the harness configured.
        dest_format = (
            None
            if dest_acc == DestAccumulation.Yes
            else infer_data_formats(
                formats.input_format,
                formats.output_format,
                dest_acc,
                unpacking_to_dest=unpack_to_dest,
            ).unpack_A_dst
        )
        for partial in partials:
            onto = golden_tensor
            golden_tensor = golden.run(
                partial,
                formats.input_format,
                formats.output_format,
                dest_acc=dest_acc,
                dest_format=dest_format,
                num_faces=num_faces,
                face_r_dim=face_r_dim,
                pack=PackEffects(
                    l1_acc=L1Accumulation.No if onto is None else L1Accumulation.Yes
                ),
                l1_acc_onto=onto,
            )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/pack_l1_acc_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            DEST_SYNC(dest_sync),
            L1_ACC_DST(l1_acc_dst),
        ],
        "runtimes": [
            generate_input_dim(input_dimensions, input_dimensions),
            TILE_COUNT(tile_cnt),
            NUM_FACES(num_faces),
            NUM_TILES_IN_BLOCK(
                output_tiles_in_block,
                input_num_tiles_in_block=output_tiles_in_block,
                output_num_tiles_in_block=output_tiles_in_block,
            ),
            NUM_BLOCKS(
                output_num_blocks,
                input_num_blocks=output_num_blocks,
                output_num_blocks=output_num_blocks,
            ),
            TEST_FACE_DIMS(face_r_dim=face_r_dim, face_c_dim=FACE_C_DIM),
            RELU_CONFIG(ReluConfig.NoRelu.value),
            L1_ACC(l1_acc),
        ],
        "variant_stimuli": SeededResultStimuli(
            stimuli_A,
            formats.input_format,
            stimuli_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt,
            tile_count_B=tile_cnt,
            tile_count_res=output_num_blocks if same_tile else output_tiles_in_block,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
            tile_dimensions=TILE_DIMENSIONS,
            use_dense_tile_dimensions=True,
            # No golden under perf or --compile-producer, and nothing reads the
            # result there.
            result_seed=(
                None
                if golden_tensor is None
                else overwrite_seed(golden_tensor, formats.output_format)
            ),
        ),
        "unpack_to_dest": unpack_to_dest,
        "dest_acc": dest_acc,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
        boot_mode=boot_mode,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    test_passed = passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
    )

    assert test_passed, "Assert against golden failed"


@pytest.mark.quasar
@parametrize(
    **flat_axes(PACK_L1_ACC_FLAT_NAMES, ALL_PACK_L1_ACC_COMBINATIONS),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    **SAME_TILE_AXES,
    input_dimensions=runtime(SAME_TILE_INPUT_DIMENSIONS),
)
def test_pack_l1_acc_same_tile_quasar(
    formats,
    dest_acc,
    dest_sync,
    l1_acc,
    l1_acc_dst,
    input_dimensions,
):
    test_pack_l1_acc_quasar(
        formats,
        dest_acc,
        dest_sync,
        l1_acc,
        input_dimensions,
        run_types=[PerfRunType.L1_TO_L1],
        loop_factor=1,
        l1_acc_dst=l1_acc_dst,
    )
