# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Test pack operation with various configurations.

Tests the LLK pack kernel with:
- Different data formats (Float16_b, Float32, Int32, Bfp8_b, Int8, UInt8)
- Destination accumulation modes
- Variable tile dimensions
- ReLU activation
- Destination sync modes (SyncHalf for double-buffering, SyncFull for single-buffering)
"""

import pytest
import torch
from conftest import skip_for_wormhole
from helpers.bfp_format_utils import QUANTIZE_TO_FORMAT
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import (
    get_valid_dest_accumulation_modes,
    get_valid_dest_indices,
)
from helpers.data_format_inference import infer_data_formats, unpacks_to_dest
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    FACES_PER_TILE,
    TILE_DIMENSIONS,
    PackGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    BlocksCalculationAlgorithm,
    DestAccumulation,
    DestSync,
    PackerReluType,
    PackReconfig,
    PerfRunType,
    format_dict,
)
from helpers.pack_conversion_space import configured_pack_src, llk_accepts
from helpers.param_config import (
    DEST_SYNC_TILE_LIMITS,
    effective_dest_acc,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import BuildMode, TestConfig
from helpers.test_variant_parameters import (
    DEST_INDEX,
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PACK_BLOCK,
    PACK_RECONFIG,
    PACK_RMW_DEST,
    PACK_SRC_FROM_OUTPUT,
    RELU_CONFIG,
    RELU_TYPE,
    TILE_COUNT,
    TILIZE,
    generate_input_dim,
)
from helpers.unpack import unpack_res_tiles
from helpers.utils import passed_test, result_tensor
from ttexalens.tt_exalens_lib import read_from_device, write_to_device

PACK_BLOCK_MIN_TILES = 2

# PACK_BLOCK mode codes (helpers/test_variant_parameters.py PACK_BLOCK)
PACK_BLOCK_CALLS = 2  # the block calls llk_pack_block makes
PACK_BLOCK_PLAIN = 5  # the plain and closed blocks that program the output (the first block of an output)

# bytes of one tile of a plain output format in L1
EQUIV_TILE_BYTES = {
    DataFormat.Float16: 2048,
    DataFormat.Float16_b: 2048,
    DataFormat.UInt16: 2048,
    DataFormat.Int8: 1024,
    DataFormat.UInt8: 1024,
    DataFormat.Lf8: 1024,
    DataFormat.Fp8_e4m3: 1024,
    DataFormat.Float32: 4096,
    DataFormat.Int32: 4096,
    DataFormat.UInt32: 4096,
    DataFormat.Tf32: 4096,
    DataFormat.Bfp8_b: 1088,
}


def golden_src_f32(src_A):
    """The stimuli as the Float32 bit patterns a 32-bit DEST holds, as int32."""
    return src_A.to(torch.float32).contiguous().view(torch.int32)


PACK_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
        DataFormat.Int32,
        DataFormat.Bfp8_b,
    ]
) + [
    # 8-bit integers pack only to themselves.
    InputOutputFormat(DataFormat.Int8, DataFormat.Int8),
    InputOutputFormat(DataFormat.UInt8, DataFormat.UInt8),
]


def get_valid_pack_dest_acc(formats):
    """8-bit integers do not unpack to Dest, so they reach it through the FPU datacopy, and FPU
    math on Int8/UInt8/Int32 needs a 32-bit Dest on Wormhole and Blackhole (the Int8 math
    LLK_ASSERTs in llk_math_common.h; INT_FPU_REQUIRES_DEST_ACC in fuser/validator.py).
    """
    if formats.input_format.needs_int8_math_config():
        return [DestAccumulation.Yes]
    return get_valid_dest_accumulation_modes(formats)


# Full-range 8-bit stimuli reach negatives, the sign bit and the 8-bit limits. Int8 skips -128,
# which sign-magnitude Int8 cannot represent.
PACK_8BIT_STIMULI = {
    DataFormat.Int8: StimuliSpec.uniform(low=-127, high=127),
    DataFormat.UInt8: StimuliSpec.uniform(low=0, high=255),
}


PACK_RELU_TYPES = [
    PackerReluType.NoRelu,
    PackerReluType.ZeroRelu,
    PackerReluType.MinThresholdRelu,
    PackerReluType.MaxThresholdRelu,
]

# Shared with perf_pack.py so the two sweeps stay aligned.
# dest_index stays a lambda: get_valid_dest_indices also takes all_indices, which
# is not a sweep axis and would fail dependency resolution if passed directly.
PACK_SWEEP = dict(
    formats=PACK_FORMATS,
    dest_acc=get_valid_pack_dest_acc,
    input_dimensions=[[32, 32], [64, 64], [32, 64], [64, 32]],
    relu_type=PACK_RELU_TYPES,
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=lambda dest_acc, dest_sync, formats, input_dimensions: get_valid_dest_indices(
        dest_sync, dest_acc, formats, input_dimensions
    ),
)


@parametrize(**PACK_SWEEP)
def test_pack(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    *,
    is_perf: bool = False,
    perf_report=None,
    run_types=None,
    loop_factor: int = 1,
    pack_block: bool | int = False,
    block_tiles: int | None = None,
    allow_int32_mix: bool = False,
    res_page_bytes: int | None = None,
    equiv_out: dict | None = None,
    make_config=None,
    pack_reconfig: PackReconfig = PackReconfig.No,
):
    if not allow_int32_mix and (formats.input_format == DataFormat.Int32) ^ (
        formats.output_format == DataFormat.Int32
    ):
        pytest.skip(
            "Pack does not support mixing Int32 with other formats. Check format conversions in packer for more information."
        )

    spec = PACK_8BIT_STIMULI.get(formats.input_format)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=spec,
        spec_B=spec,
    )

    # Generate golden output
    generate_golden = get_golden_generator(PackGolden)
    golden_tensor = generate_golden(
        src_A,
        formats.output_format,
        input_dimensions=input_dimensions,
    )

    unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc)
    if (
        formats.output_format in (DataFormat.Int32, DataFormat.Int8, DataFormat.UInt8)
        and not formats.input_format.is_integer()
        and dest_acc == DestAccumulation.Yes
    ):
        # A float in a 32-bit DEST packed to an integer format is the bit pattern read as a sign-magnitude Int32 (the early conversion is a bitcast), saturated to the output width
        bits = golden_src_f32(src_A)
        magnitude = (bits & 0x7FFFFFFF).to(torch.int64)
        wide = torch.where(bits < 0, -magnitude, magnitude)
        if formats.output_format == DataFormat.Int8:
            wide = wide.clamp(-127, 127)
        elif formats.output_format == DataFormat.UInt8:
            wide = wide.abs().clamp(0, 255)
        golden_tensor = wide.to(format_dict[formats.output_format])
        golden_tensor = golden_tensor.view(tile_cnt_A, -1)[
            :, : FACES_PER_TILE * 16 * 16
        ].reshape(-1)

    if formats.output_format in QUANTIZE_TO_FORMAT:
        # block float and FP8 outputs the packer narrows: the golden carries the same quantization
        golden_tensor = QUANTIZE_TO_FORMAT[formats.output_format](golden_tensor).to(
            format_dict[formats.output_format]
        )

    if formats.output_format == DataFormat.Tf32:
        # the packer rounds a 32-bit datum to the 10 bit Tf32 mantissa, ties to even, and the compare below is exact
        bits = golden_tensor.to(torch.float32).view(torch.int32)
        bits = (bits + 0xFFF + ((bits >> 13) & 1)) & ~0x1FFF
        golden_tensor = bits.view(torch.float32)

    # To come as close as possible to actual hardware behavior, we infer data formats here
    # and use the inferred pack_src format for ReLU operations.
    data_formats = infer_data_formats(
        input_format=formats.input_format,
        output_format=formats.output_format,
        is_fp32_dest_acc_en=dest_acc,
        unpacking_to_dest=unpack_to_dest,
    )

    # This is a bug in infer_pack_in function for blackhole. Force Float32 intermediate for DestAccumulation.Yes
    # TODO: fix infer_pack_in for blackhole.
    if (
        dest_acc == DestAccumulation.Yes
        and get_chip_architecture() == ChipArchitecture.BLACKHOLE
        and not formats.input_format.is_integer()
    ):
        data_formats.pack_src = DataFormat.Float32

    if data_formats.pack_src.is_integer() and relu_type in [
        PackerReluType.MinThresholdRelu,
        PackerReluType.MaxThresholdRelu,
    ]:
        pytest.skip(
            "Pack source format cannot be an integer format with ReLu Type: "
            + str(relu_type)
        )

    # Perf folds RELU_CONFIG into the ELF under --speed-of-light. Compile-producer
    # replaces PackGolden with zeros, so a threshold from torch.mean(golden) hashes a
    # different variant than compile-consumer (missing unpack.elf / riscv-tt-elf-size).
    tensor_average = (
        0.0
        if is_perf or formats.output_format.is_integer()
        else torch.mean(golden_tensor).item()
    )

    relu_config = PackGolden.generate_relu_config(
        relu_type,
        relu_threshold=tensor_average,  # We use the average value for this.
        intermediate_format=data_formats.pack_src,
    )

    # Perform relu.
    golden_tensor = PackGolden.apply_relu(
        golden_tensor,
        relu_config,
        data_formats.pack_src,
    )

    if block_tiles is None:
        num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
            dest_sync,
            dest_acc,
            formats,
            input_dimensions,
            TILE_DIMENSIONS,
            BlocksCalculationAlgorithm.Standard,
        )
    else:
        # sized below from block_tiles: the tile count need not divide into a DEST section
        num_blocks, num_tiles_in_block = 0, 0

    if block_tiles is not None:
        # A block of block_tiles tiles from dest index dest_index, the call a kernel makes with a tile index (welford groupnorm packs two tiles from index 1).
        dest_wide = (
            effective_dest_acc(formats.input_format, formats.output_format, dest_acc)
            == DestAccumulation.Yes
            or formats.input_format.is_32_bit()
        )
        section_tiles = DEST_SYNC_TILE_LIMITS[dest_sync] // (2 if dest_wide else 1)
        if tile_cnt_A % block_tiles != 0 or dest_index + block_tiles > section_tiles:
            pytest.skip(
                f"A block of {block_tiles} tiles from dest index {dest_index} does not fit tile count {tile_cnt_A} and {section_tiles} tiles per section."
            )
        num_tiles_in_block = block_tiles
        num_blocks = tile_cnt_A // block_tiles
    elif dest_index != 0:
        num_tiles_in_block = num_tiles_in_block - dest_index
        if num_tiles_in_block <= 0 or tile_cnt_A % num_tiles_in_block != 0:
            pytest.skip(
                f"Dest index {dest_index} is not valid for tile count {tile_cnt_A} and num_tiles_in_block {num_tiles_in_block}."
            )
        num_blocks = tile_cnt_A // num_tiles_in_block

    # llk_pack_block (the form tables in llk_pack_tile_api.h) packs a one tile block one tile at a time
    # (negated in the report: its own key, the build is the per-tile one)
    pack_block_arg = (
        -int(pack_block)
        if pack_block and num_tiles_in_block < PACK_BLOCK_MIN_TILES
        else pack_block
    )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    test_config_kwargs = {
        "test_name": "sources/pack_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            generate_input_dim(input_dimensions, input_dimensions),
            TILIZE(),
            DEST_SYNC(dest_sync),
            PACK_BLOCK(pack_block_arg),
            PACK_SRC_FROM_OUTPUT(),
            PACK_RMW_DEST(),
            RELU_TYPE(relu_type),
            PACK_RECONFIG(pack_reconfig),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt_A),
            DEST_INDEX(dest_index),
            RELU_CONFIG(relu_config),
            NUM_FACES(num_faces=FACES_PER_TILE),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(num_tiles_in_block),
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
            operand_res_tile_size=res_page_bytes,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": unpack_to_dest,
    }

    if make_config is not None:
        # another kernel on this test's stimuli and golden (test_pack_api.py)
        configuration = make_config(
            test_config_kwargs,
            dict(
                tile_cnt=tile_cnt_A,
                dest_index=dest_index,
                relu_config=relu_config,
                num_blocks=num_blocks,
                num_tiles_in_block=num_tiles_in_block,
                loop_factor=loop_factor,
            ),
        )
    else:
        configuration = create_test_or_perf_config(
            is_perf=is_perf,
            run_types=run_types,
            test_config_kwargs=test_config_kwargs,
        )
    if is_perf:
        configuration.run(perf_report)
        return

    if make_config is not None and TestConfig.BUILD_MODE != BuildMode.PRODUCE:
        # the result buffer still holds the output of an earlier run on the same stimuli: fill it with the sentinel,
        # so a tile this kernel does not write cannot match the golden
        configuration.variant_stimuli.clear_result_buffer(TestConfig.TENSIX_LOCATION)

    if equiv_out is not None:
        # the raw L1 bytes of the result tiles, for the form equivalence check
        raw_bytes = tile_cnt_A * EQUIV_TILE_BYTES[formats.output_format]
        if TestConfig.BUILD_MODE != BuildMode.PRODUCE:
            write_to_device(
                TestConfig.TENSIX_LOCATION,
                configuration.variant_stimuli.buf_res_addr,
                [0xA5] * raw_bytes,
            )
        configuration.run()
        equiv_out[pack_block] = (
            bytes(
                read_from_device(
                    TestConfig.TENSIX_LOCATION,
                    configuration.variant_stimuli.buf_res_addr,
                    num_bytes=raw_bytes,
                )
            )
            if TestConfig.BUILD_MODE != BuildMode.PRODUCE
            else b""
        )
        return
    if res_page_bytes is not None and TestConfig.BUILD_MODE != BuildMode.PRODUCE:
        # the run clears one unpadded stride per tile: fill the pages so a misplaced tile cannot match by luck
        write_to_device(
            TestConfig.TENSIX_LOCATION,
            configuration.variant_stimuli.buf_res_addr,
            [0xA5] * (tile_cnt_A * res_page_bytes),
        )
    res_from_L1 = configuration.run().result
    if res_page_bytes is not None:
        # the result tiles sit one padded page apart
        res_from_L1 = unpack_res_tiles(
            read_from_device(
                TestConfig.TENSIX_LOCATION,
                configuration.variant_stimuli.buf_res_addr,
                num_bytes=tile_cnt_A * res_page_bytes,
            ),
            formats.output_format,
            tile_cnt_A,
            False,
            FACES_PER_TILE,
            16,
            tile_stride_bytes=res_page_bytes,
        )

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    test_passed = passed_test(
        golden_tensor, res_tensor, formats.output_format, print_errors=False
    )
    if formats.output_format == DataFormat.Tf32:
        test_passed = bool(torch.equal(golden_tensor, res_tensor.to(torch.float32)))

    if (
        not test_passed
        and relu_type
        in [
            PackerReluType.MinThresholdRelu,
            PackerReluType.MaxThresholdRelu,
        ]
        and PackGolden.is_relu_threshold_tolerance_issue(
            golden_tensor,
            res_tensor,
            relu_config,
            data_formats.pack_src,
        )
    ):
        # When a datum is extremely close to the ReLU threshold, differences can arise due to
        # floating point precision limitations and rounding during format conversions.
        # We check if all mismatches are within a small tolerance of the threshold. If so, we consider the test as passed.
        test_passed = True

    assert test_passed


PACK_BLOCK_SWEEP = dict(
    formats=PACK_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    input_dimensions=[[32, 32], [64, 64], [128, 64], [128, 128]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=lambda dest_acc, dest_sync, formats, input_dimensions: get_valid_dest_indices(
        dest_sync, dest_acc, formats, input_dimensions
    ),
)


PACK_BLOCK_PERF_SWEEP = dict(
    formats=input_output_formats(
        [DataFormat.Float16_b, DataFormat.Float32, DataFormat.Int32, DataFormat.Bfp8_b]
    ),
    dest_acc=get_valid_dest_accumulation_modes,
    input_dimensions=[[64, 64], [128, 64], [128, 128]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0],
)


@pytest.mark.nightly
@pytest.mark.llk_sweep  # study sweep: LLK_SWEEP_ALL=1 or LLK_SWEEP_STRIDE=n runs it
@skip_for_wormhole
@parametrize(**PACK_BLOCK_SWEEP)
def test_pack_block(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
):
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=True,
    )


@skip_for_wormhole
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32])
    + [InputOutputFormat(DataFormat.Float32, DataFormat.Bfp8_b)],
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=[[32, 64], [64, 64]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0],
)
def test_pack_block_smoke(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
):
    """A fixed slice of test_pack_block that runs without LLK_SWEEP_ALL: 2 and 4 tile blocks, both syncs, Float16_b and Float32 with an FP32 DEST, and Float32 to Bfp8_b (the block float outputs take the closed block form)."""
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=PACK_BLOCK_PLAIN,
    )


@skip_for_wormhole
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Tf32),
        InputOutputFormat(DataFormat.Float32, DataFormat.Tf32),
    ],
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=[[32, 32], [64, 64]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0],
)
def test_pack_tf32_output(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
):
    """A Tf32 output from a 16-bit and from a 32-bit input: the L1 tile size and the read count of Tf32 are 4096 bytes (DataFormat.Tf32.size is 4 on every architecture), and the result equals the golden rounded to the Tf32 mantissa bit for bit."""
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
    )


@skip_for_wormhole
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32]),
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=[[32, 64], [64, 64]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0],
)
def test_pack_block_w_smoke(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
):
    """A fixed slice of test_pack_block_w that runs without LLK_SWEEP_ALL: the W offset block packs of 2 and 4 tiles, both syncs, Float16_b and Float32 with an FP32 DEST.

    On ttsim (TT_METAL_TTSIM) llk_pack_ch1_w_modeled is false, so the W form packs per tile there: a green ttsim run does not exercise the W form silicon takes.
    """
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=3,
    )


@pytest.mark.nightly
@pytest.mark.llk_sweep  # study sweep: LLK_SWEEP_ALL=1 or LLK_SWEEP_STRIDE=n runs it
@skip_for_wormhole
@parametrize(**PACK_BLOCK_SWEEP)
def test_pack_block_w(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
):
    """The W offset block packs: one output address programmed up front, a call moves it with the packer W counter.

    On ttsim (TT_METAL_TTSIM) llk_pack_ch1_w_modeled is false, so the W form packs per tile there: a green ttsim run does not exercise the W form silicon takes.
    """
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=3,
    )


@pytest.mark.nightly
@pytest.mark.llk_sweep  # study sweep: LLK_SWEEP_ALL=1 or LLK_SWEEP_STRIDE=n runs it
@skip_for_wormhole
@parametrize(**PACK_BLOCK_SWEEP)
def test_pack_block_plain(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
):
    """The plain block and the closed block of llk_pack_block that program the output on every call (the first block of an output)."""
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=PACK_BLOCK_PLAIN,
    )


@skip_for_wormhole
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32]),
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=[[32, 2304]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0],
    block_tiles=[4, 6, 8],
)
def test_pack_block_w_far(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
):
    """W offset block packs of 72 tiles: the blocks from output tile 64 on sit 256 KB or more past the base of a 32 bit output, where the channel-1 W offset wraps.

    On ttsim (TT_METAL_TTSIM) llk_pack_ch1_w_modeled is false, so the W form packs per tile there: a green ttsim run does not exercise the W form silicon takes.
    """
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=6,
        block_tiles=block_tiles,
    )


@skip_for_wormhole
@parametrize(
    formats=InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp8_b),
    dest_acc=get_valid_dest_accumulation_modes,
    input_dimensions=[[32, 512]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0],
    block_tiles=[4, 8],
)
def test_pack_block_closed_w_far(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
):
    """Closed W offset blocks of Bfp8_b tiles in 20 KB pages: the blocks that reach output tile 13 sit 256 KB or more past the base."""
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=6,
        block_tiles=block_tiles,
        res_page_bytes=20480,
    )


@pytest.mark.nightly
@pytest.mark.llk_sweep  # study sweep: LLK_SWEEP_ALL=1 or LLK_SWEEP_STRIDE=n runs it
@skip_for_wormhole
@parametrize(
    formats=PACK_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    input_dimensions=[[96, 128], [160, 32], [224, 32]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0, 1, 3],
    block_tiles=[2, 3, 5, 6, 7],
    pack_block=[PACK_BLOCK_CALLS, PACK_BLOCK_PLAIN],
)
def test_pack_block_tiles(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
    pack_block,
):
    """Blocks of 2 to 7 tiles from dest index 0, 1 and 3 (a two tile block of tiles 3 and 4 straddles a four tile boundary of DEST), the default W offset forms (2) and the plain and closed blocks (5)."""
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=pack_block,
        block_tiles=block_tiles,
    )


@skip_for_wormhole
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32])
    + [InputOutputFormat(DataFormat.Float32, DataFormat.Bfp8_b)],
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=[[96, 128], [224, 32]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0, 3],
    block_tiles=[2, 3, 7],
    pack_block=[PACK_BLOCK_CALLS, PACK_BLOCK_PLAIN],
)
def test_pack_block_tiles_smoke(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
    pack_block,
):
    """A fixed slice of test_pack_block_tiles that runs without LLK_SWEEP_ALL: blocks of 2, 3 and 7 tiles from dest index 0 and 3, both syncs, Float16_b and Float32 with an FP32 DEST, and Float32 to Bfp8_b (the block float outputs take the closed block form)."""
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=pack_block,
        block_tiles=block_tiles,
    )


def pack_8bit(formats):
    return formats.input_format in (DataFormat.Int8, DataFormat.UInt8)


def pack_block_full_dest_acc(formats):
    """The 16 bit DEST of the blocks of 9 to 16 tiles; 8-bit integers reach DEST through the FPU and need a 32 bit one (get_valid_pack_dest_acc)."""
    if pack_8bit(formats):
        return get_valid_pack_dest_acc(formats)
    return [DestAccumulation.No]


def pack_block_full_tiles(formats):
    """9 to 16 tiles for a 16 bit DEST; a full sync section of a 32 bit DEST (8-bit integers) holds 8 tiles at most."""
    return [2, 4, 8] if pack_8bit(formats) else [9, 10, 12, 13, 16]


def pack_block_full_modes(formats):
    """The block forms: the default W offset forms (2), the W offset forms (3), the plain and closed blocks (5); 8-bit integers add the per-tile pack (0)."""
    return [0, 2, 3, 5] if pack_8bit(formats) else [2, 3, 5]


@skip_for_wormhole
@parametrize(
    formats=PACK_FORMATS,
    dest_acc=pack_block_full_dest_acc,
    input_dimensions=lambda block_tiles: [[64, 32 * block_tiles]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Full],
    dest_index=[0],
    block_tiles=pack_block_full_tiles,
    pack_block=pack_block_full_modes,
)
def test_pack_block_tiles_full(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
    pack_block,
):
    """Blocks of 9 to 16 tiles, which only a full sync section of a 16 bit DEST holds, and for the 8-bit integers (32 bit DEST) blocks of 2, 4 and 8 tiles: the default W offset forms (2), the W offset forms (3), the plain and closed blocks (5), and the per-tile pack (0) for the 8-bit integers."""
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=pack_block,
        block_tiles=block_tiles,
    )


# the input dimensions of the other formats and equivalence sweeps, and of the byte count in the equivalence message
EQUIV_DIMS = [96, 128]

PACK_BLOCK_OTHER_FORMATS = [
    InputOutputFormat(DataFormat.Float16, DataFormat.Float16),
    InputOutputFormat(DataFormat.UInt16, DataFormat.UInt16),
    InputOutputFormat(DataFormat.Int8, DataFormat.Int8),
    InputOutputFormat(DataFormat.UInt8, DataFormat.UInt8),
    InputOutputFormat(DataFormat.Lf8, DataFormat.Lf8),
    InputOutputFormat(DataFormat.Fp8_e4m3, DataFormat.Fp8_e4m3),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Fp8_e4m3),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Tf32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Tf32),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Int8),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.UInt8),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.UInt16),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Lf8),
    InputOutputFormat(DataFormat.Int32, DataFormat.Int8),
    InputOutputFormat(DataFormat.Int32, DataFormat.UInt8),
    InputOutputFormat(DataFormat.Int32, DataFormat.UInt16),
    InputOutputFormat(DataFormat.UInt32, DataFormat.UInt32),
]


def _skip_unsupported_conversion(formats, dest_acc):
    # the pack's hw configure asserts on these (is_packer_to_L1_conversion_supported), and the trapped core wedges the card
    if not llk_accepts(configured_pack_src(formats, dest_acc), formats.output_format):
        pytest.skip("The packer does not convert this input to this output format.")


# The golden does not model these conversions: the per-tile pack fails them the same way.
PACK_BLOCK_GOLDEN_GAPS = {
    (DataFormat.Float16_b, DataFormat.Int8, DestAccumulation.No),
    (DataFormat.Float16_b, DataFormat.UInt8, DestAccumulation.No),
    (DataFormat.Float16_b, DataFormat.UInt16, DestAccumulation.No),
    (DataFormat.Float16_b, DataFormat.UInt16, DestAccumulation.Yes),
    (DataFormat.Float16_b, DataFormat.Lf8, DestAccumulation.No),
    (DataFormat.Float16_b, DataFormat.Lf8, DestAccumulation.Yes),
    (DataFormat.Int32, DataFormat.UInt16, DestAccumulation.Yes),
    (DataFormat.Int8, DataFormat.Int8, DestAccumulation.No),
    (DataFormat.UInt8, DataFormat.UInt8, DestAccumulation.No),
    (DataFormat.Lf8, DataFormat.Lf8, DestAccumulation.Yes),
}


@pytest.mark.nightly
@pytest.mark.llk_sweep  # study sweep: LLK_SWEEP_ALL=1 or LLK_SWEEP_STRIDE=n runs it
@skip_for_wormhole
@parametrize(
    formats=PACK_BLOCK_OTHER_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    input_dimensions=[EQUIV_DIMS],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0],
    block_tiles=[2, 3, 4],
    pack_block=[2, 3, 5],
)
def test_pack_block_other_formats(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
    pack_block,
):
    """Plain output formats beyond Float16_b, Float32 and Int32: blocks of 2 to 4 tiles in the default W offset forms (2), the W offset forms (3) and the plain blocks (5)."""
    _skip_unsupported_conversion(formats, dest_acc)
    if (
        formats.input_format,
        formats.output_format,
        dest_acc,
    ) in PACK_BLOCK_GOLDEN_GAPS:
        pytest.skip("The golden does not model this conversion.")
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=pack_block,
        block_tiles=block_tiles,
        allow_int32_mix=True,
    )


_EQUIV_PER_TILE = {}


@pytest.mark.nightly
@pytest.mark.llk_sweep  # study sweep: LLK_SWEEP_ALL=1 or LLK_SWEEP_STRIDE=n runs it
@skip_for_wormhole
@parametrize(
    formats=PACK_BLOCK_OTHER_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    input_dimensions=[EQUIV_DIMS],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0],
    block_tiles=[2, 3, 4],
    pack_block=[0, 2, 3, 5],
)
def test_pack_block_equivalence(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
    pack_block,
):
    """The default W offset (2), W offset (3) and plain (5) block forms write the same L1 bytes as the per-tile packs (0), for the formats the golden cannot judge too."""
    _skip_unsupported_conversion(formats, dest_acc)
    if (
        formats.output_format in (DataFormat.Int8, DataFormat.UInt8)
        and dest_acc == DestAccumulation.No
    ):
        pytest.skip(
            "llk_pack_block keeps these per tile: from a 16 bit DEST the per-tile pack writes two faces, the block forms four."
        )
    if TestConfig.BUILD_MODE == BuildMode.PRODUCE and pack_block != 0:
        # the compile session ends a test at its first compile skip: build the per-tile reference of the cell first, so
        # the consume session of this id finds its ELFs even when only this block form id is selected
        try:
            test_pack(
                formats,
                dest_acc,
                input_dimensions,
                relu_type,
                dest_sync,
                dest_index,
                pack_block=0,
                block_tiles=block_tiles,
                allow_int32_mix=True,
                equiv_out={},
            )
        except pytest.skip.Exception:
            pass
    raw = {}
    rng_state = torch.get_rng_state()
    test_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block=pack_block,
        block_tiles=block_tiles,
        allow_int32_mix=True,
        equiv_out=raw,
    )
    cell = (
        formats.input_format,
        formats.output_format,
        dest_acc,
        dest_sync,
        block_tiles,
    )
    if pack_block == 0:
        _EQUIV_PER_TILE[cell] = raw[0]
    elif TestConfig.BUILD_MODE != BuildMode.PRODUCE:
        if cell not in _EQUIV_PER_TILE:
            # the per-tile id of the cell ran on another xdist worker, or not yet: the same stimuli, packed per tile
            ref_raw = {}
            torch.set_rng_state(rng_state)
            test_pack(
                formats,
                dest_acc,
                input_dimensions,
                relu_type,
                dest_sync,
                dest_index,
                pack_block=0,
                block_tiles=block_tiles,
                allow_int32_mix=True,
                equiv_out=ref_raw,
            )
            _EQUIV_PER_TILE[cell] = ref_raw[0]
        ref = _EQUIV_PER_TILE[cell]
        diff = [i for i in range(len(ref)) if ref[i] != raw[pack_block][i]]
        assert (
            not diff
        ), f"pack_block form {pack_block} differs from the per-tile packs in {len(diff)} of {len(ref)} bytes, from byte {diff[0]} ref {ref[diff[0]:diff[0]+24].hex()} form {raw[pack_block][diff[0]:diff[0]+24].hex()} last diff {diff[-1]} (tile bytes {len(ref) // (EQUIV_DIMS[0] * EQUIV_DIMS[1] // 1024)})"
