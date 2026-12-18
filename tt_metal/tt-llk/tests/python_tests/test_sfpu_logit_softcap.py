# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
logit-softcap SFPU test. Covers llk_sfpu/ckernel_sfpu_logit_softcap.h.

cap reaches the kernel as an fp32 bit pattern. Both variants run on Pack; the
accurate overload's second parameter is not read.

The driver uses tanh_init<false, true>() for the accurate variant and
tanh_init<false, false>() for the polynomial variant, independently of destination
precision. Switching variants or overwriting their shared vConstFloatPrgm0/1/2
constants requires reinitialization.

tanh saturates to +-1 by |x| around 5, so the test covers the linear region, the
knee, and deep saturation.
"""

from dataclasses import dataclass

import torch
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import TILE_DIM, truncate_to_bfloat16
from helpers.llk_params import DestAccumulation
from helpers.param_config import input_output_formats, parametrize
from helpers.perf.blaze import execute_llk, with_functional_defaults
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    ITERATIONS,
    LOOP_FACTOR,
    SFPU_UNARY_SCALAR,
    TILE_COUNT,
    TemplateParameter,
    fp32_bits,
)
from helpers.utils import passed_test, result_tensor

FORMATS = input_output_formats([DataFormat.Float16_b, DataFormat.Float32])

# (low, high) input ranges. tanh is within 1e-4 of +-1 by |x| = 5.
INPUT_RANGES = [
    (-1.0, 1.0),  # near-linear region
    (-4.0, 4.0),  # through the knee
    (-20.0, 20.0),  # saturated tails and the near-zero middle together
    (8.0, 20.0),  # saturated, positive
    (-20.0, -8.0),  # saturated, negative
    (0.0, 0.0),  # tanh(0) = 0 exactly, so y must be exactly 0
]

# |tanh(x)| > 1 - 2e-5 beyond this, so y is cap to well within any tolerance here.
SATURATED_ABS = 6.0

# Gemma's final logit softcap is 30.0. 1.0 is the degenerate pass-through case,
# and 0.5 exercises a cap below 1.
CAPS = [30.0, 1.0, 0.5]


def _valid_dest_acc(formats):
    # A Float32 input unpacks to Dest here, which needs a 32-bit Dest.
    if formats.input.is_32_bit():
        return [DestAccumulation.Yes]
    return get_valid_dest_accumulation_modes(formats)


def _logit_softcap_golden(input_tensor, cap: float, dest_acc):
    y = cap * torch.tanh(input_tensor.to(torch.float32))
    if dest_acc == DestAccumulation.Yes:
        return y
    return truncate_to_bfloat16(y)


def _assert_matches(golden, res, output_format, flat: bool, context: str) -> None:
    """Compare golden to result, elementwise for flat cases and by PCC otherwise."""
    golden_f = golden.to(torch.float32)
    res_f = res.to(torch.float32)

    if flat:
        assert bool(torch.isclose(res_f, golden_f, rtol=1e-2, atol=1e-3).all()), (
            f"{context}: flat golden ~{golden_f.flatten()[0].item()}, got range "
            f"[{res_f.min().item()}, {res_f.max().item()}]"
        )
        return

    assert passed_test(golden, res, output_format, print_errors=True), context


@skip_for_wormhole
@parametrize(
    formats=FORMATS,
    dest_acc=_valid_dest_acc,
    input_range=INPUT_RANGES,
    cap=CAPS,
)
def test_sfpu_logit_softcap(
    formats,
    dest_acc,
    input_range,
    cap,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    polynomial=False,
    tile_count=1,
):
    low, high = input_range
    if tile_count == 1:
        spec_A = (
            StimuliSpec.constant(value=low, seed=0)
            if low == high
            else StimuliSpec.uniform(low=low, high=high, seed=0)
        )
        src_A, _, src_B, _ = generate_stimuli(
            stimuli_format_A=formats.input_format,
            input_dimensions_A=[TILE_DIM, TILE_DIM],
            stimuli_format_B=formats.input_format,
            input_dimensions_B=[TILE_DIM, TILE_DIM],
            spec_A=spec_A,
        )
    else:
        # The polynomial epilogue re-enters the pack-side SFPU across tiles.
        torch_dtype = (
            torch.float32
            if formats.input_format == DataFormat.Float32
            else torch.bfloat16
        )
        src_A = torch.linspace(low, high, tile_count * TILE_DIM * TILE_DIM).to(
            torch_dtype
        )
        src_B = torch.zeros(TILE_DIM * TILE_DIM, dtype=torch_dtype)

    golden_tensor = _logit_softcap_golden(src_A, cap, dest_acc)

    outcome = execute_llk(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        test_config_kwargs=dict(
            test_name="sources/sfpu_logit_softcap_test.cpp",
            formats=formats,
            templates=[
                LOOP_FACTOR(1),
                ITERATIONS(32),
                SFPU_UNARY_SCALAR(value_bits=fp32_bits(cap)),
                LOGIT_SOFTCAP_POLYNOMIAL(logit_softcap_polynomial=polynomial),
            ],
            runtimes=[
                TILE_COUNT(tile_count),
            ],
            variant_stimuli=StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_count,
                tile_count_B=1,
                tile_count_res=tile_count,
            ),
            dest_acc=dest_acc,
            unpack_to_dest=formats.input_format.is_32_bit(),
        ),
    )
    if is_perf:
        return
    res_from_L1 = outcome.result
    res_tensor = result_tensor(res_from_L1, formats.output_format)

    # Every lane lands on the same value, either because the whole range sits
    # on one saturated side (y = sgn(x) * cap) or because x is 0 (y = 0).
    flat = (
        low >= SATURATED_ABS or high <= -SATURATED_ABS or (low == 0.0 and high == 0.0)
    )

    _assert_matches(
        golden_tensor,
        res_tensor,
        formats.output_format,
        flat,
        f"cap * tanh(x) does not match golden (cap={cap}, x in {input_range})",
    )

    # tanh(0) = 0, so this can be checked exactly.
    if low == 0.0 and high == 0.0:
        assert bool(
            (res_tensor.to(torch.float32) == 0.0).all()
        ), f"tanh(0) = 0 so the output must be exactly 0 for cap={cap}"

    # Saturated values must sit at +-cap.
    saturated = src_A.to(torch.float32).abs() >= SATURATED_ABS
    if bool(saturated.any()):
        expected = cap * torch.sign(src_A.to(torch.float32)[saturated])
        got = res_tensor.to(torch.float32)[saturated]
        # Allow a little room at cap=30/50 for bf16 (im)precision.
        assert bool(((got - expected).abs() <= 0.02 * cap).all()), (
            f"saturated lanes (|x| >= {SATURATED_ABS}) must clamp to sgn(x) * cap "
            f"= +-{cap}, got range [{got.min().item()}, {got.max().item()}]"
        )


@dataclass
class LOGIT_SOFTCAP_POLYNOMIAL(TemplateParameter):
    """Select the polynomial overload; ``False`` keeps the accurate one but still records the column."""

    logit_softcap_polynomial: bool = True

    def convert_to_cpp(self):
        if not self.logit_softcap_polynomial:
            return ""
        return "#define LOGIT_SOFTCAP_POLYNOMIAL true"


@skip_for_wormhole
@skip_for_quasar
@parametrize(cap=CAPS, input_range=INPUT_RANGES)
def test_sfpu_logit_softcap_polynomial_rounding(cap, input_range):
    """Check the polynomial against tanh, and its explicit BF16 RNE against FP32.

    Reading both outputs as FP32 prevents the packer from hiding a missing SFPU
    rounding step. Inputs are identical BF16 in both runs. Three tiles also
    exercise PACK-side SFPU re-entry across destination sections.
    """
    low, high = input_range
    src = torch.linspace(low, high, 3 * 1024).to(torch.bfloat16)

    def variant(dest_acc):
        return TestConfig(
            **with_functional_defaults(
                dict(
                    test_name="sources/sfpu_logit_softcap_test.cpp",
                    formats=InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
                    templates=[
                        LOOP_FACTOR(1),
                        ITERATIONS(32),
                        SFPU_UNARY_SCALAR(value_bits=fp32_bits(cap)),
                        LOGIT_SOFTCAP_POLYNOMIAL(),
                    ],
                    runtimes=[TILE_COUNT(3)],
                    variant_stimuli=StimuliConfig(
                        src,
                        DataFormat.Float16_b,
                        torch.zeros(1024, dtype=torch.bfloat16),
                        DataFormat.Float16_b,
                        DataFormat.Float32,
                        tile_count_A=3,
                        tile_count_B=1,
                        tile_count_res=3,
                    ),
                    dest_acc=dest_acc,
                )
            )
        )

    fp32_config, bf16_config = variant(DestAccumulation.Yes), variant(
        DestAccumulation.No
    )
    # compile-producer skips on run(), so prepare both first.
    fp32_config.prepare()
    bf16_config.prepare()
    fp32 = torch.as_tensor(fp32_config.run().result).float()
    bf16 = torch.as_tensor(bf16_config.run().result).float()

    # The polynomial has <= 0.0024 absolute error on this domain. Use an
    # elementwise bound: PCC alone cannot validate saturation or a zero tile.
    golden = cap * torch.tanh(src.float())
    torch.testing.assert_close(fp32, golden, rtol=0, atol=0.0025 * cap)
    assert torch.equal(
        bf16, fp32.to(torch.bfloat16).float()
    ), "Polynomial softcap must round to BF16 before storing DEST"
