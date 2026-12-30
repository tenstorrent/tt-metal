# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
Upper-unclamped exp SFPU test.

Covers common/inc/sfpu/experimental/ckernel_sfpu_sdpa_exp_unclamped.h in
tt_llk_blackhole and tt_llk_wormhole_b0
(`_sfpu_exp_21f_bf16_lower_clamp_only_` / `_ckernel_sfpu_exp_accurate_upper_unclamped_`).

The kernel is the accurate 21f exp with the *upper* input clamp removed. The
clamped reference (`_sfpu_exp_21f_bf16_`) clamps xlog2 = val/ln2 + 127 into
[0, 255], i.e. val into roughly [-88.0, 88.7]. The SDPA caller only ever feeds
val <= 0, so the upper half of that clamp is dead code and dropping it saves an
SFPLOADI + clamp per element.

The contract this test pins down is therefore "identical to exp() over the
domain the caller actually uses":
  * val in [-20, 0]    -- the SDPA domain (exponent of a negative score delta),
  * val in [-88, 0]    -- down to the surviving lower clamp,
  * val in [-4, 4]     -- straddling zero, still far below the removed upper clamp,
  * val in [-400, 0]   -- deep enough to actually engage the lower clamp.

That last range is the one that tests the surviving clamp rather than assuming it.
The clamp only engages at val <= -88.03, and simply going a little past it is not
observable: at val = -100 the unclamped path still yields ~2^-110, which is under
atol. It first becomes visible around val ~= -176, where the float-to-int step in
`_float_to_int32_for_exp_21f_` recombines to exponent field 127 and returns ~1.0
against a golden of 0. -400 clears that for both scale arms -- the BF16_HALF arm
halves the effective input, so it needs ~2x the depth to reach the same window --
and the golden there is well defined: exp() underflows the bf16 DEST to 0.

Above val ~= 88.7 the *removed* clamp would have mattered, but exp() overflows
bfloat16 there (exp(88.7) ~= 3.3e38 vs bf16 max 3.39e38), so that domain is
deliberately not swept -- there is no well-defined expected value to compare
against, and the header explicitly scopes itself to val <= 0.

`_ckernel_sfpu_exp_accurate_upper_unclamped_` static_asserts `!is_fp32_dest_acc_en`
("upper-unclamped exp variant implemented for bf16 dest only"), so the DEST is
always 16-bit: dest_acc=Yes does not compile, and a Float32 input has nowhere to go
because it would need the 32-bit DEST that assert forbids. Only the output side is
free, and neither arm is the tighter one: the kernel does
`convert<vFloat16b>(y, NearestAway)` before the store unconditionally, so the device
value is already bf16-exact. The Float32 output arm only skips a second, no-op
conversion in the packer.

The golden is exp() rounded to bf16, and the 21f approximation is not correctly
rounded, so the device differs from it on every id: measured on WH n300, 82% of lanes
match, 17% are one bf16 step off, and the rest are subnormal goldens the device
flushes to 0. The store's rounding itself is checked bit for bit by
test_sfpu_sdpa_exp_unclamped_bf16_rounding.
"""

import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generator.heavyweight.data_transfer_blocks.storage import (
    BF16_MANT_BITS,
    round_mantissa_away,
)
from helpers.golden_generators import (
    ELEMENTS_PER_TILE,
    SdpaExpUnclampedGolden,
    get_golden_generator,
    truncate_to_bfloat16,
)
from helpers.llk_params import DestAccumulation, format_dict
from helpers.param_config import parametrize, runtime
from helpers.perf.blaze import execute_llk, with_functional_defaults
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    SFPU_SCALE_EN,
    SFPU_UNARY_SCALAR,
    TILE_COUNT,
)
from helpers.utils import passed_test, result_tensor

# Input is pinned to Float16_b: the kernel is bf16-dest only, so anything wider has
# nowhere to land. Only the pack-side format varies.
FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, output_format)
    for output_format in [DataFormat.Float16_b, DataFormat.Float32]
]

# bfloat16 bit patterns (upper 16 bits of the fp32 encoding) -- this is what
# sfpi::sFloat16b() consumes, matching p_sfpu::kCONST_1_FP16B == 0x3F80.
BF16_ONE = 0x3F80
BF16_HALF = 0x3F00

# Exercised as (low, high) input ranges. All stay far below the removed upper clamp
# (val << 88.7); the last one reaches past the surviving lower clamp -- see docstring.
INPUT_RANGES = [(-20.0, 0.0), (-88.0, 0.0), (-4.0, 4.0), (-400.0, 0.0)]


def _config(formats, src_A, num_tiles, scale_en, scale, dest_acc):
    """TestConfig arguments for one variant; dest_acc=Yes only for the rounding test's run A."""
    return dict(
        test_name="sources/sfpu_sdpa_exp_unclamped_test.cpp",
        formats=formats,
        templates=[
            SFPU_SCALE_EN(scale_en=scale_en),
            SFPU_UNARY_SCALAR(value_bits=scale),
        ],
        runtimes=[TILE_COUNT(num_tiles)],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            torch.zeros_like(src_A),
            formats.input_format,
            formats.output_format,
            tile_count_A=num_tiles,
            tile_count_B=1,
            tile_count_res=num_tiles,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=False,
    )


@parametrize(
    formats=FORMATS,
    input_range=runtime(INPUT_RANGES),
    scale_en=[False, True],
    scale=lambda scale_en: [BF16_ONE] if not scale_en else [BF16_ONE, BF16_HALF],
    num_tiles=runtime([1, 2]),
)
def test_sfpu_sdpa_exp_unclamped(
    formats,
    input_range,
    scale_en,
    scale,
    num_tiles,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    torch.manual_seed(0)

    torch_format = format_dict[formats.input_format]

    # scale_en=True with scale == 1.0 is the cheap regression on the multiply itself:
    # the identity scale must leave the result bit-identical to the scale_en=False arm.
    effective_scale = scale if scale_en else BF16_ONE

    low, high = input_range
    stimuli_size = (num_tiles * ELEMENTS_PER_TILE,)
    src_A = torch.empty(stimuli_size, dtype=torch_format).uniform_(low, high)

    golden_generator = get_golden_generator(SdpaExpUnclampedGolden)
    golden_tensor = golden_generator(src_A, effective_scale, formats.output_format)

    outcome = execute_llk(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        test_config_kwargs=_config(
            formats, src_A, num_tiles, scale_en, scale, DestAccumulation.No
        ),
    )
    if is_perf:
        return

    res_from_L1 = outcome.result
    res_tensor = result_tensor(res_from_L1, formats.output_format)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "upper-unclamped exp does not match exp() over the swept domain"


@parametrize(
    formats=[InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32)],
    input_range=runtime(INPUT_RANGES),
)
def test_sfpu_sdpa_exp_unclamped_bf16_rounding(formats, input_range):
    """The store rounds y to nearest, ties away (the leaf's convert<vFloat16b>), not truncates.

    The main test's default tolerance spans several bf16 steps, so a truncating store passes it.
    Here the same input runs twice, packed to Float32 so the packer adds no rounding: an FP32 Dest
    makes the driver call the leaf directly, which skips the convert (run A); a 16-bit Dest runs
    the production wrapper (run B). The exp is the same in both, so B must be A rounded, bit for
    bit. Unscaled, since the rounding does not depend on the scale.
    """
    torch.manual_seed(0)
    low, high = input_range
    src_A = torch.empty(
        (ELEMENTS_PER_TILE,), dtype=format_dict[formats.input_format]
    ).uniform_(low, high)

    fp32_cfg = _config(formats, src_A, 1, False, BF16_ONE, DestAccumulation.Yes)
    bf16_cfg = _config(formats, src_A, 1, False, BF16_ONE, DestAccumulation.No)
    fp32_cfg = TestConfig(**with_functional_defaults(fp32_cfg))
    bf16_cfg = TestConfig(**with_functional_defaults(bf16_cfg))
    fp32_cfg.prepare()
    bf16_cfg.prepare()
    unrounded = result_tensor(fp32_cfg.run().result, formats.output_format)
    stored = result_tensor(bf16_cfg.run().result, formats.output_format)

    stored_bits = stored.contiguous().view(torch.int32)
    rounded_bits = round_mantissa_away(unrounded, BF16_MANT_BITS).view(torch.int32)
    truncated_bits = truncate_to_bfloat16(unrounded).view(torch.int32)
    differs = stored_bits != rounded_bits
    truncated = differs & (stored_bits == truncated_bits)
    assert not differs.any(), (
        f"{int(differs.sum())}/{stored.numel()} lanes are not the FP32 Dest result rounded to "
        f"nearest, ties away; {int(truncated.sum())} of them are that result truncated "
        f"(input_range={input_range})"
    )
