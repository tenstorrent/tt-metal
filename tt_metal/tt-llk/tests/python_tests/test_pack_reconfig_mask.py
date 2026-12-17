# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The compute API's reconfigure with the skip mask (pack_api_shim.h) between two outputs, against the unmasked reconfigure
(Blackhole, sources/pack_reconfig_mask_test.cpp). Per-tile packs on output A (even blocks) and output B (odd blocks), a reconfigure
at every switch. Cases: u the unmasked reconfigure (every write), m the compute API's reconfigure with the skip mask, n the same with no
init after it (the strides and the other fields are the reconfigure's alone), w the same as m after fast untilize init and uninit wrote
the fields. With uniform output formats the mask skips every write (the skip-all form, the
kernel checks it), with different formats it is partial; each masked case must give the golden and the bytes of the unmasked one.
"""

import dataclasses

import pytest
import torch
from conftest import skip_for_wormhole
from helpers.bfp_format_utils import QUANTIZE_TO_FORMAT
from helpers.chip_architecture import ChipArchitecture
from helpers.data_format_inference import infer_pack_in
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    FACES_PER_TILE,
    PackGolden,
    get_golden_generator,
)
from helpers.llk_params import DestAccumulation, DestSync, MathFidelity, format_dict
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import BuildMode, TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    MATH_FIDELITY,
    PACK_SRC_FROM_OUTPUT,
    TILE_COUNT,
    TemplateParameter,
    generate_input_dim,
)
from helpers.unpack import unpack_res_tiles
from helpers.utils import passed_test, result_tensor
from ttexalens.tt_exalens_lib import read_from_device

F16B, F32, B8 = DataFormat.Float16_b, DataFormat.Float32, DataFormat.Bfp8_b
E4M3 = DataFormat.Fp8_e4m3
NT = 4
BLOCKS = 6
PAGE = {F32: 4096, B8: 1088, F16B: 2048, E4M3: 1024}
# (output A, output B): uniform pairs take the skip-all mask, the others a partial one
# (F16B, E4M3) is the pair whose dest_rd_ctrl word differs between its outputs (Fp8_e4m3 from a B format input rounds to a 10 bit mantissa)
PAIRS = [
    (F16B, F16B),
    (F32, F32),
    (B8, B8),
    (F16B, F32),
    (F32, F16B),
    (B8, F16B),
    (F16B, E4M3),
]
CASES = ["m", "w", "n"]


@dataclasses.dataclass
class RECONFIG_MASK(TemplateParameter):
    mask_fmt: str = "Float16_b"
    mask_src: str = "Float16_b"
    mask_case: str = "m"
    mask_uniform: bool = False

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr DataFormat mask_pack_dst = DataFormat::{self.mask_fmt};\n"
            f"constexpr DataFormat mask_pack_src = DataFormat::{self.mask_src};\n"
            f"constexpr char mask_case = '{self.mask_case}';\n"
            f"constexpr bool mask_uniform = {str(self.mask_uniform).lower()};\n"
            f"constexpr std::uint32_t MASK_BLOCKS = {BLOCKS};"
            + ("\n#define MASK_WRITER 1" if self.mask_case == "w" else "")
        )


def _golden(src, fmt, first_tile):
    gen = get_golden_generator(PackGolden)
    out = []
    for t in range(first_tile, first_tile + NT):
        g = gen(src[t * 1024 : (t + 1) * 1024], fmt, input_dimensions=[32, 32])
        if fmt in QUANTIZE_TO_FORMAT:
            g = QUANTIZE_TO_FORMAT[fmt](g).to(format_dict[fmt])
        out.append(g)
    return torch.cat(out)


def _run(pair, dest_acc, dest_sync, case, src_A, tile_cnt_A, src_B, tile_cnt_B, last):
    fmt_a, fmt_b = pair
    # output B's packer input as the JIT's per-CB pack_src_format: the same inference as output A's
    src_b = infer_pack_in(
        F16B,
        fmt_b,
        F16B,
        dest_acc,
        chip_arch=ChipArchitecture.BLACKHOLE,
        pack_src_from_output=True,
    )
    tiles_a = tiles_b = (BLOCKS // 2) * NT
    off_b = (tiles_a * PAGE[fmt_a] + 1023) & ~1023
    res_page = 4096
    formats = InputOutputFormat(F16B, fmt_a)
    configuration = TestConfig(
        "sources/pack_reconfig_mask_test.cpp",
        formats,
        templates=[
            generate_input_dim([32, 32 * BLOCKS * NT], [32, 32 * BLOCKS * NT]),
            MATH_FIDELITY(MathFidelity.LoFi),
            DEST_SYNC(dest_sync),
            PACK_SRC_FROM_OUTPUT(),
            RECONFIG_MASK(fmt_b.name, src_b.name, case, fmt_a == fmt_b),
        ],
        runtimes=[TILE_COUNT(tile_cnt_A)],
        variant_stimuli=StimuliConfig(
            src_A,
            F16B,
            src_B,
            F16B,
            fmt_a,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            operand_res_tile_size=res_page,
            sfpu=False,
        ),
        dest_acc=dest_acc,
        compile_time_formats=True,
    )
    if TestConfig.BUILD_MODE == BuildMode.PRODUCE:
        # the compile session ends a run at its compile skip: both cases of the id are built, the last one ends the test
        if last:
            configuration.run()
        else:
            try:
                configuration.run()
            except pytest.skip.Exception:
                pass
        return None
    configuration.run()
    raw = read_from_device(
        TestConfig.TENSIX_LOCATION,
        configuration.variant_stimuli.buf_res_addr,
        num_bytes=off_b + tiles_b * PAGE[fmt_b],
    )
    return raw, off_b, tiles_a, tiles_b


@pytest.mark.nightly  # every pair and sync; the smoke run takes the _smoke slice
@skip_for_wormhole
@parametrize(
    pair=PAIRS,
    dest_acc=[DestAccumulation.Yes, DestAccumulation.No],
    dest_sync=[DestSync.Half, DestSync.Full],
    case=CASES,
)
def test_pack_reconfig_mask(pair, dest_acc, dest_sync, case, request):
    fmt_a, fmt_b = pair
    if E4M3 in pair and dest_acc == DestAccumulation.Yes:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason="after a reconfigure of the packer to Fp8_e4m3 on a 32 bit DEST, most Float16_b values are not within one Fp8_e4m3 step of the datum (also with the unmasked reconfigure of main); observed on Blackhole (#69700)",
            )
        )
    if F32 in pair and dest_acc != DestAccumulation.Yes:
        pytest.skip("the gathered kernels pack a Float32 output from a 32 bit DEST")
    dims = [32, 32 * BLOCKS * NT]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=F16B,
        input_dimensions_A=dims,
        stimuli_format_B=F16B,
        input_dimensions_B=dims,
    )
    # source block k goes to output A (k even) or B (k odd), tile (k // 2) * NT + i of it
    gold_a, gold_b = [], []
    for k in range(BLOCKS):
        (gold_a if k % 2 == 0 else gold_b).append(
            _golden(src_A, fmt_a if k % 2 == 0 else fmt_b, k * NT)
        )
    gold_a, gold_b = torch.cat(gold_a), torch.cat(gold_b)

    runs = {
        c: _run(
            pair,
            dest_acc,
            dest_sync,
            c,
            src_A,
            tile_cnt_A,
            src_B,
            tile_cnt_B,
            c == case,
        )
        for c in ("u", case)
    }
    for c, (raw, off_b, tiles_a, tiles_b) in runs.items():
        res_a = unpack_res_tiles(
            raw[: tiles_a * PAGE[fmt_a]],
            fmt_a,
            tiles_a,
            False,
            FACES_PER_TILE,
            16,
            tile_stride_bytes=PAGE[fmt_a],
        )
        res_b = unpack_res_tiles(
            raw[off_b : off_b + tiles_b * PAGE[fmt_b]],
            fmt_b,
            tiles_b,
            False,
            FACES_PER_TILE,
            16,
            tile_stride_bytes=PAGE[fmt_b],
        )
        ok_a = passed_test(
            gold_a, result_tensor(res_a, fmt_a, gold_a), fmt_a, print_errors=False
        )
        ok_b = passed_test(
            gold_b, result_tensor(res_b, fmt_b, gold_b), fmt_b, print_errors=False
        )
        assert (
            ok_a and ok_b
        ), f"case {c}: output A {'ok' if ok_a else 'wrong'}, output B {'ok' if ok_b else 'wrong'}"
    assert (
        runs[case][0] == runs["u"][0]
    ), f"case {case} wrote other bytes than the unmasked reconfigure"


# The smoke run takes every pair in two configurations: a 16 bit DEST with half sync, a 32 bit DEST with full sync.
@skip_for_wormhole
@parametrize(
    pair=PAIRS,
    dest_acc=lambda pair: (
        DestAccumulation.Yes if F32 in pair else DestAccumulation.No
    ),
    dest_sync=lambda dest_acc: (
        DestSync.Full if dest_acc == DestAccumulation.Yes else DestSync.Half
    ),
    case=CASES,
)
def test_pack_reconfig_mask_smoke(pair, dest_acc, dest_sync, case, request):
    test_pack_reconfig_mask(pair, dest_acc, dest_sync, case, request)
