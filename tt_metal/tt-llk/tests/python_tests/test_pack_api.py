# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import blackhole_only
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import FACES_PER_TILE
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    L1Accumulation,
    MathFidelity,
    PackerReluType,
)
from helpers.param_config import parametrize
from helpers.perf.core import create_test_or_perf_config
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
        ]
        runtimes = [
            TILE_COUNT(v["tile_cnt"]),
            DEST_INDEX(v["dest_index"]),
            RELU_CONFIG(v["relu_config"]),
            NUM_FACES(num_faces=FACES_PER_TILE),
            NUM_BLOCKS(v["num_blocks"]),
            NUM_TILES_IN_BLOCK(v["num_tiles_in_block"]),
            LOOP_FACTOR(v["loop_factor"]),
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


@pytest.mark.nightly  # every format and sync; the smoke run takes the _smoke slice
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


# The datacopy cells (families whose form tables reach B and W): block float outputs of every width, the LoFi Float16_b blocks the
# bmm kernels pack, with and without the matmul context mark (PACK_API_SHIM_MATMUL), 16 bit DEST, both syncs, the form tables.
DC_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp8_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp4_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp2_b),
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
