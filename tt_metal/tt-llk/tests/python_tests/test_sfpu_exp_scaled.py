# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
Accurate exp with an input scale: exp(s * x) through calculate_exponential with SCALE_EN.

The scale reaches the kernel as exp_tile passes it, in one of two encodings:
  * ScaleDType::Bf16 (the default): bf16 bits, which the kernel multiplies by as an SFPMULI
    immediate (BF16_SCALES);
  * ScaleDType::Fp32: fp32 bits, which the kernel holds in a register and multiplies by with
    SFPMUL (FP32_SCALES, not exact in bf16).
The driver tells them apart by value: anything above 0xFFFF is fp32 bits.
A kernel that dropped the low 16 bits of an FP32_SCALES scale would miss this golden:
about 0.85 % at |s * x| = 80 for 1/sqrt(128), and 30 % for -log2(e). The step budgets in
_max_ulp are tight enough to see the first.

The DEST mode picks the kernel: dest_acc=No runs the bf16 replay body, dest_acc=Yes the
fp32 one. The input is Float16_b in both, so every value reaches DEST unchanged without
unpack-to-dest, and the kernel forms s * x in fp32 either way.
"""

import struct

import torch
from conftest import skip_for_quasar
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import ELEMENTS_PER_TILE
from helpers.llk_params import DestAccumulation, format_dict
from helpers.param_config import parametrize, runtime
from helpers.perf.blaze import execute_llk
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import SFPU_UNARY_SCALAR, TILE_COUNT
from helpers.utils import passed_test, result_tensor

FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, output_format)
    for output_format in [DataFormat.Float16_b, DataFormat.Float32]
]

# bf16 scales, as exp_tile passes them with ScaleDType::Bf16: 1.5 and -0.5.
BF16_SCALES = [0x3FC0, 0xBF00]
# Scales that are not exact in bf16, as exp_tile passes them with ScaleDType::Fp32: 1/sqrt(128) and -log2(e).
FP32_SCALES = [0x3DB504F3, 0xBFB8AA3B]

# The largest |s * x| swept: under the bf16 overflow at 88.7, and exp(-80) is still a
# normal bf16.
MAX_SCALED_INPUT = 80.0


def _as_float(bits: int) -> float:
    """The scale's value: fp32 bits, or bf16 bits when they fit in 16."""
    if bits <= 0xFFFF:
        bits <<= 16
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _golden(src_A, scale_bits, dest_acc, output_format):
    """exp of the fp32 product s * x, rounded to the DEST format and then the output format."""
    scale = torch.tensor(_as_float(scale_bits), dtype=torch.float32)
    product = src_A.to(torch.float32) * scale
    result = torch.exp(product.to(torch.float64))
    dest_dtype = torch.float32 if dest_acc == DestAccumulation.Yes else torch.bfloat16
    return result.to(dest_dtype).to(format_dict[output_format])


def _max_ulp(dest_acc, output_format):
    """Step budget, in steps of the output format. The format's default tolerance would
    pass a bf16-truncated 1/sqrt(128) (0.85 % off at the ends of the range); these do not.
    A bf16 DEST read out as Float32 keeps the default tolerance: its result is
    bf16-rounded, so one bf16 step is 65536 Float32 steps."""
    if output_format == DataFormat.Float16_b:
        return 1
    if dest_acc == DestAccumulation.Yes:
        return 2
    return None


@skip_for_quasar
@parametrize(
    formats=FORMATS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    scale=BF16_SCALES + FP32_SCALES,
    num_tiles=runtime([1, 2]),
)
def test_sfpu_exp_scaled(
    formats,
    dest_acc,
    scale,
    num_tiles,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    torch.manual_seed(0)

    limit = MAX_SCALED_INPUT / abs(_as_float(scale))
    stimuli_size = (num_tiles * ELEMENTS_PER_TILE,)
    src_A = (
        torch.empty(stimuli_size, dtype=torch.float32)
        .uniform_(-limit, limit)
        .to(format_dict[formats.input_format])
    )
    src_B = torch.zeros_like(src_A)

    golden_tensor = _golden(src_A, scale, dest_acc, formats.output_format)

    outcome = execute_llk(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        test_config_kwargs=dict(
            test_name="sources/sfpu_exp_scaled_test.cpp",
            formats=formats,
            templates=[SFPU_UNARY_SCALAR(value_bits=scale)],
            runtimes=[TILE_COUNT(num_tiles)],
            variant_stimuli=StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=num_tiles,
                tile_count_B=1,
                tile_count_res=num_tiles,
            ),
            dest_acc=dest_acc,
            unpack_to_dest=False,
        ),
    )
    if is_perf:
        return

    res_tensor = result_tensor(outcome.result, formats.output_format)

    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        max_ulp=_max_ulp(dest_acc, formats.output_format),
    ), f"exp(s * x) with s = {_as_float(scale)!r} (0x{scale:08X}) does not match the golden"
