# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The W offset reuse of llk_pack_block (llk_pack_w_take) through the compute API's pack_block (pack_api_shim.h, arm W), after an
ordinary per tile pack to another output, a fast tilize or a pack untilize init (Blackhole, sources/pack_w_reuse_test.cpp). Blocks of
two tiles go to output A through the W form (arm W forces it, arm 0 lets the form tables pick it: a Float32 output with a 32 bit DEST); case t
packs one tile of each block to output B (same format) after the block, which writes the destination and makes the W state stale,
case k a fast tilize init and uninit, case z a pack untilize init and uninit, case n nothing. Output A (and output B in case t) is
checked against the golden. Mutation checks (silicon): remove LLK_PACK_W_INVALIDATE from program_packer_destination_t (case t must
fail), and one at a time the invalidations of the fast tilize replay load (case k) and of the untilize init (case z).
On ttsim (TT_METAL_TTSIM) llk_pack_ch1_w_modeled is false, so the W form packs per tile there: a green ttsim run does not exercise the W form silicon takes.
"""

import dataclasses

import pytest
import torch
from conftest import skip_for_wormhole
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import FACES_PER_TILE, PackGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, DestSync, MathFidelity
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    MATH_FIDELITY,
    TILE_COUNT,
    TemplateParameter,
    generate_input_dim,
)
from helpers.unpack import unpack_res_tiles
from helpers.utils import passed_test, result_tensor
from ttexalens.tt_exalens_lib import read_from_device

F16B = DataFormat.Float16_b
NT = 2
BLOCKS = 8


@dataclasses.dataclass
class W_REUSE(TemplateParameter):
    w_case: str = "t"
    w_arm: str = "W"

    def convert_to_cpp(self) -> str:
        arm = "0" if self.w_arm == "0" else f"'{self.w_arm}'"
        return (
            f"constexpr char w_case = '{self.w_case}';\n"
            f"constexpr char w_arm = {arm};\n"
            f"constexpr std::uint32_t W_BLOCKS = {BLOCKS};"
        )


@pytest.mark.nightly
@skip_for_wormhole
@parametrize(
    formats=[
        InputOutputFormat(F16B, F16B),
        InputOutputFormat(F16B, DataFormat.Float32),
    ],
    dest_sync=[DestSync.Half, DestSync.Full],
    case=["t", "k", "z", "n"],
    arm=["W", "0"],
)
def test_pack_w_reuse(formats, dest_sync, case, arm):
    fin, fmt = formats.input_format, formats.output_format
    wide = fmt == DataFormat.Float32
    page = 4096 if wide else 2048
    dims = [32, 32 * BLOCKS * NT]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=fin,
        input_dimensions_A=dims,
        stimuli_format_B=fin,
        input_dimensions_B=dims,
    )
    gen = get_golden_generator(PackGolden)

    def golden(first, count):
        return torch.cat(
            [
                gen(src_A[t * 1024 : (t + 1) * 1024], fmt, input_dimensions=[32, 32])
                for t in range(first, first + count)
            ]
        )

    gold_a = golden(0, BLOCKS * NT)
    gold_b = torch.cat([golden(k * NT, 1) for k in range(BLOCKS)])
    configuration = TestConfig(
        "sources/pack_w_reuse_test.cpp",
        formats,
        templates=[
            generate_input_dim(dims, dims),
            MATH_FIDELITY(MathFidelity.LoFi),
            DEST_SYNC(dest_sync),
            W_REUSE(case, arm),
        ],
        runtimes=[TILE_COUNT(tile_cnt_A)],
        variant_stimuli=StimuliConfig(
            src_A,
            fin,
            src_B,
            fin,
            fmt,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A + BLOCKS,
            operand_res_tile_size=page,
            sfpu=False,
        ),
        dest_acc=DestAccumulation.Yes if wide else DestAccumulation.No,
        compile_time_formats=True,
    )
    configuration.run()
    tiles_a = BLOCKS * NT
    raw = read_from_device(
        TestConfig.TENSIX_LOCATION,
        configuration.variant_stimuli.buf_res_addr,
        num_bytes=(tiles_a + BLOCKS) * page,
    )
    res_a = unpack_res_tiles(
        raw[: tiles_a * page],
        fmt,
        tiles_a,
        False,
        FACES_PER_TILE,
        16,
        tile_stride_bytes=page,
    )
    assert passed_test(
        gold_a, result_tensor(res_a, fmt, gold_a), fmt, print_errors=False
    ), "output A (the W blocks) is wrong"
    if case == "t":
        res_b = unpack_res_tiles(
            raw[tiles_a * page :],
            fmt,
            BLOCKS,
            False,
            FACES_PER_TILE,
            16,
            tile_stride_bytes=page,
        )
        assert passed_test(
            gold_b, result_tensor(res_b, fmt, gold_b), fmt, print_errors=False
        ), "output B (the per tile packs) is wrong"
