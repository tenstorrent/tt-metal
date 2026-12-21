# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import blackhole_only
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.data_format_inference import unpacks_to_dest
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    FACES_PER_TILE,
    DataCopyGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    L1Accumulation,
    MathFidelity,
    PackerReluType,
)
from helpers.param_config import DEST_SYNC_TILE_LIMITS, parametrize
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    DEST_INDEX,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_FIDELITY,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PACK_API,
    PACK_SRC_FROM_OUTPUT,
    RELU_CONFIG,
    TILE_COUNT,
    TILIZE,
    generate_input_dim,
)
from helpers.utils import passed_test, result_tensor
from test_pack import test_pack as run_pack


def pack_api_config(
    api_arm,
    input_dimensions,
    dest_sync,
    api_opts=None,
    is_perf=False,
    run_types=None,
    l1_acc=False,
):
    """test_pack's stimuli and golden on pack_api_test.cpp: the compute API's pack_block (pack_api_shim.h), compiled as
    production compiles it."""

    def make(test_config_kwargs, v):
        templates = [
            generate_input_dim(input_dimensions, input_dimensions),
            TILIZE(),
            DEST_SYNC(dest_sync),
            PACK_API(api_arm, v["num_tiles_in_block"], **(api_opts or {})),
            PACK_SRC_FROM_OUTPUT(),
            MATH_FIDELITY(MathFidelity.LoFi),
            LOOP_FACTOR(v["loop_factor"]),
        ]
        runtimes = [
            TILE_COUNT(v["tile_cnt"]),
            DEST_INDEX(v["dest_index"]),
            RELU_CONFIG(v["relu_config"]),
            NUM_FACES(num_faces=(api_opts or {}).get("api_num_faces", FACES_PER_TILE)),
            NUM_BLOCKS(v["num_blocks"]),
            NUM_TILES_IN_BLOCK(v["num_tiles_in_block"]),
        ]
        kwargs = dict(test_config_kwargs)
        kwargs["test_name"] = "sources/pack_api_test.cpp"
        kwargs["templates"] = templates
        kwargs["runtimes"] = runtimes
        kwargs["compile_time_formats"] = True
        kwargs["kernel_flags"] = ["-flto=1", "-flto-partition=one"]
        if l1_acc:
            # also the harness's knowledge (bit exact repeats), and pack_api_test.cpp's switch to zero the result and accumulate
            kwargs["l1_acc"] = L1Accumulation.Yes
        return create_test_or_perf_config(
            is_perf=is_perf,
            run_types=run_types or [],
            test_config_kwargs=kwargs,
        )

    return make


# The compute API's pack_block through pack_api_shim.h: the form tables (0), one form (T, B, W), main's per-tile loop (M).
PACK_API_SWEEP = dict(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp8_b),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    ],
    dest_acc=get_valid_dest_accumulation_modes,
    input_dimensions=[[128, 64]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0],
    block_tiles=[2, 4],
    api_arm=["0", "T", "B", "W", "M"],
)


# The slice that runs without the nightly mark and in the perf job: 2 and 4 tile blocks, both syncs, a 16 bit and a 32 bit DEST format,
# the form tables (0) and main's per-tile loop (M).
PACK_API_SLICE = dict(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    ],
    dest_acc=get_valid_dest_accumulation_modes,
    input_dimensions=[[128, 64]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0],
    block_tiles=[2, 4],
    api_arm=["0", "M"],
)


@blackhole_only
@parametrize(**PACK_API_SLICE)
def test_pack_api_smoke(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
    api_arm,
):
    run_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        block_tiles=block_tiles,
        make_config=pack_api_config(api_arm, input_dimensions, dest_sync),
    )


@pytest.mark.nightly  # every format and sync; the smoke run takes test_pack_api_smoke
@blackhole_only
@parametrize(**PACK_API_SWEEP)
def test_pack_api(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
    api_arm,
):
    run_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        block_tiles=block_tiles,
        make_config=pack_api_config(api_arm, input_dimensions, dest_sync),
    )


# The smoke run takes every form in two configurations: a 16 bit DEST with half sync, a 32 bit DEST with full sync.
@blackhole_only
@parametrize(
    **{
        **PACK_API_SWEEP,
        "formats": [PACK_API_SWEEP["formats"][1], PACK_API_SWEEP["formats"][2]],
        "dest_acc": lambda formats: (
            DestAccumulation.Yes
            if formats.input_format == DataFormat.Float32
            else DestAccumulation.No
        ),
        "dest_sync": lambda dest_acc: (
            DestSync.Full if dest_acc == DestAccumulation.Yes else DestSync.Half
        ),
    }
)
def test_pack_api_smoke_two_configs(
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
    api_arm,
):
    test_pack_api(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        block_tiles,
        api_arm,
    )


# Configurations paired with production ELFs instruction by instruction: bmm metal2 with pack_block<4> on its out DFB (2),
# in a kernel with the matmul and pack-thread SFPU API headers.
PACK_API_PRODUCTION = {
    "bmm_full_f16b_2x2": dict(
        dest_sync=DestSync.Full,
        block_tiles=4,
        opts=dict(api_out=2, api_matmul=True, api_sfpu=True, api_dst=0),
    ),
    "partial_face_compile": dict(
        dest_sync=DestSync.Half,
        block_tiles=4,
        opts=dict(
            api_out=2, api_matmul=True, api_sfpu=True, api_dst=0, api_partial_face=True
        ),
    ),
    "bmm_half_f16b_2x2": dict(
        dest_sync=DestSync.Half,
        block_tiles=4,
        opts=dict(api_out=2, api_matmul=True, api_sfpu=True, api_dst=0),
    ),
}


@blackhole_only
@parametrize(cell=list(PACK_API_PRODUCTION), api_arm=["0", "M"])
def test_pack_api_production(cell, api_arm):
    c = PACK_API_PRODUCTION[cell]
    run_pack(
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        DestAccumulation.No,
        [128, 64],
        PackerReluType.NoRelu,
        c["dest_sync"],
        0,
        block_tiles=c["block_tiles"],
        make_config=pack_api_config(
            api_arm, [128, 64], c["dest_sync"], api_opts=c["opts"]
        ),
    )


# Tiles of fewer faces (one face: 16x16, two faces: 16x32, 16 rows each): the W arm runs the W offset form of llk_pack_block on
# them, arm 0 the form tables, which pack these cells per tile or as blocks. The tile slot in L1 stays the full 32x32 slot, as
# test_pack_l1_acc lays out its tiles of fewer faces.
@pytest.mark.nightly
@blackhole_only
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    ],
    dest_acc=get_valid_dest_accumulation_modes,
    input_dimensions=[[128, 64]],
    dest_sync=[DestSync.Half, DestSync.Full],
    num_faces=[1, 2],
    block_tiles=[2, 4],
    api_arm=["0", "W"],
)
def test_pack_api_tiny_tiles(
    formats, dest_acc, input_dimensions, dest_sync, num_faces, block_tiles, api_arm
):
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )
    section_tiles = DEST_SYNC_TILE_LIMITS[dest_sync] // (
        2 if dest_acc == DestAccumulation.Yes or formats.input_format.is_32_bit() else 1
    )
    if tile_cnt_A % block_tiles != 0 or block_tiles > section_tiles:
        pytest.skip(
            f"A block of {block_tiles} tiles does not fit tile count {tile_cnt_A} and {section_tiles} tiles per section."
        )
    golden_tensor = get_golden_generator(DataCopyGolden)(
        src_A, formats.output_format, num_faces, input_dimensions
    )
    configuration = pack_api_config(
        api_arm,
        input_dimensions,
        dest_sync,
        api_opts=dict(api_num_faces=num_faces),
    )(
        {
            "formats": formats,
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
            "unpack_to_dest": unpacks_to_dest(formats.input_format, dest_acc),
        },
        dict(
            tile_cnt=tile_cnt_A,
            dest_index=0,
            relu_config=0,
            num_blocks=tile_cnt_A // block_tiles,
            num_tiles_in_block=block_tiles,
            loop_factor=1,
        ),
    )
    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)
    assert passed_test(golden_tensor, res_tensor, formats.output_format)


# A 72 tile Float32 output through the shim's W arm: pack_block<N, acc, kt, 'W'> is llk_pack_block, so the production llk_pack_w_take.
# A 32 bit tile page is 256 words and the channel-1 W offset reaches 64 of them, so the block that crosses tile 64 must program
# the output base again; test_pack's pack_block=6 is the library level form of this (it rebases in the test, not in llk_pack_w_take).
# Without the limit the later tiles land outside the W reach and the golden fails.
# On ttsim (TT_METAL_TTSIM) llk_pack_ch1_w_modeled is false and the block packs per tile, so a green ttsim run does not exercise the W form.
@pytest.mark.nightly
@blackhole_only
@parametrize(dest_sync=[DestSync.Half, DestSync.Full], block_tiles=[2, 4])
def test_pack_api_w_far(dest_sync, block_tiles):
    dims = [96, 768]  # 72 tiles
    run_pack(
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        DestAccumulation.Yes,
        dims,
        PackerReluType.NoRelu,
        dest_sync,
        0,
        block_tiles=block_tiles,
        make_config=pack_api_config("W", dims, dest_sync),
    )


# The datacopy cells (families whose form tables reach B and W): one output format per row of the datacopy tables (Float16_b, Bfp8_b,
# Bfp4_b and Bfp2_b, Float32, the A exponent Bfp4 and Bfp2, the other 4 byte datums as Tf32, the other plain formats as Float16 and
# UInt16), the LoFi Float16_b blocks the bmm kernels pack, with and without the matmul context mark (PACK_API_SHIM_MATMUL),
# 16 bit DEST, both syncs, the form tables.
DC_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp8_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp4_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp2_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float16, DataFormat.Bfp4),
    InputOutputFormat(DataFormat.Float16, DataFormat.Bfp2),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Tf32),
    InputOutputFormat(DataFormat.Float16, DataFormat.Float16),
    InputOutputFormat(DataFormat.UInt16, DataFormat.UInt16),
]


@pytest.mark.nightly
@blackhole_only
@parametrize(
    formats=DC_FORMATS,
    dest_sync=[DestSync.Half, DestSync.Full],
    block_tiles=[2, 4, 8],
    api_arm=["0"],
    api_matmul=[False, True],
)
def test_pack_api_dc_cells(formats, dest_sync, block_tiles, api_arm, api_matmul):
    dims = [128, 128]  # 16 tiles
    run_pack(
        formats,
        DestAccumulation.No,
        dims,
        PackerReluType.NoRelu,
        dest_sync,
        0,
        block_tiles=block_tiles,
        make_config=pack_api_config(
            api_arm, dims, dest_sync, api_opts=dict(api_matmul=api_matmul)
        ),
    )


# The same datacopy cells for a kernel with an FP32 DEST and a 4 byte output CB that does not unpack to DEST (Float16_b input); the
# Float32 input unpacks to DEST and takes the 32 bit input tables.
@pytest.mark.nightly
@blackhole_only
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Tf32),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    ],
    dest_sync=[DestSync.Half, DestSync.Full],
    block_tiles=[2, 4, 8],
    api_arm=["0"],
)
def test_pack_api_dc_cells_fp32_dest(formats, dest_sync, block_tiles, api_arm):
    dims = [128, 128]  # 16 tiles
    run_pack(
        formats,
        DestAccumulation.Yes,
        dims,
        PackerReluType.NoRelu,
        dest_sync,
        0,
        block_tiles=block_tiles,
        make_config=pack_api_config(api_arm, dims, dest_sync),
    )


# The W forms with packer L1 accumulation through the production path: the result tiles start at zero (pack_api_test.cpp) and
# every pack adds onto them, so the golden is the plain pack. Half sync with L1 accumulation takes the per tile form by design.
@pytest.mark.nightly
@blackhole_only
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    ],
    dest_sync=[DestSync.Half, DestSync.Full],
    block_tiles=[2, 4],
    api_arm=["0", "W"],
)
def test_pack_api_l1_acc(formats, dest_sync, block_tiles, api_arm):
    dims = [128, 64]
    run_pack(
        formats,
        (
            DestAccumulation.Yes
            if formats.input_format == DataFormat.Float32
            else DestAccumulation.No
        ),
        dims,
        PackerReluType.NoRelu,
        dest_sync,
        0,
        block_tiles=block_tiles,
        make_config=pack_api_config(api_arm, dims, dest_sync, l1_acc=True),
    )
