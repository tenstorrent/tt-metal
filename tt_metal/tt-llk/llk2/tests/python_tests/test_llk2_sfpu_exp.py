# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-EXP (CONTRACT.md §6): llk::vec_exp<vec_modifiers{.input_scale}>(acc) = exp(x * scale), Exact form (D-08).

LLK 1.0 usage reproduced: exp_tile_init<false, scale>() + exp_tile<false, scale_en>(idst, VectorMode::RC, scale_bf16)
(Exact). Qwen calls the approx form (sampling.cpp exp_tile<true>; sdpa*.cpp exp_tile<true, false, InputClamping::None>
with the softmax scale in the init): LLK 2.0 has only the Exact form (D-08), so the Qwen call is reproduced
semantically, more accurately; test_llk2_sfpu_exp_qwen_approx_envelope records the LLK1 approx error (LLK1 only) to
show the Exact bound is inside it. Region / thread / block coverage of vec_exp is in test_llk2_vec_core.py.
Golden: torch.exp(x * scale) in fp32; boundaries: overflow (x > 88.72 -> +inf), underflow (x < -87.3 -> 0, -103 ->
0 after FTZ), exp(0) = 1, exp(-0) = 1.
"""

from __future__ import annotations

import pytest
import torch
from llk2_common import TILE_DIM, assert_matches, make_operand
from llk2_sfpu_common import (
    FMT,
    Fn,
    UnarySpec,
    f32_bits,
    ftz32,
    golden_tiled,
    make_unary_tests,
    run_unary,
)
from llk2_vec_common import replace_nan

OP = "OP-SFPU-EXP"
BOUNDARY = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    88.0,
    88.7,
    89.0,
    100.0,
    -87.0,
    -88.0,
    -103.0,
    -200.0,
    1e-30,
    -1e-30,
    0.693359375,
]
NAN_FINDING = {
    "bf16_d16": "exp_tile(NaN) is +inf in a 16-bit Dest (vec_core finding)",
    "bf16_d32": "exp_tile(NaN) is 0 for Float16_b in a 32-bit Dest (vec_core finding)",
}

SPEC = UnarySpec(
    op=OP,
    fn=Fn.EXP,
    golden=lambda x, fmt: torch.exp(x),
    formats=["bf16_d16", "fp32_d32", "bf16_d32"],
    max_ulp={"bf16_d16": 1, "bf16_d32": 1, "fp32_d32": 2},
    dist=(-8.0, 8.0),
    p=(0x3F800000, 0, 0),
    boundary=BOUNDARY,
    nonfinite_xfail=NAN_FINDING,
)
globals().update(
    {f"test_llk2_sfpu_exp_{k}": v for k, v in make_unary_tests(SPEC).items()}
)

SCALE = 0.125  # exact in bf16 (LLK1 takes the scale as bf16 bits, LLK2 .input_scale as FP32 bits)
SPEC_SCALED = UnarySpec(
    op=OP + "-scaled",
    fn=Fn.EXP,
    golden=lambda x, fmt: torch.exp(x * SCALE),
    formats=["bf16_d16", "fp32_d32"],
    max_ulp={"bf16_d16": 1, "fp32_d32": 2},
    dist=(-60.0, 60.0),
    p=(f32_bits(SCALE), 0, 0),
    boundary=[0.0, 709.0, 712.0, -700.0, -840.0, 8.0, -8.0],
    nonfinite=[],
    shapes=[(2, 2)],
)
globals().update(
    {
        f"test_llk2_sfpu_exp_scaled_{k}": v
        for k, v in make_unary_tests(SPEC_SCALED).items()
        if k == "positive"
    }
)


@pytest.mark.llk1_only
@pytest.mark.parametrize("key", ["bf16_d16", "fp32_d32"])
def test_llk2_sfpu_exp_qwen_approx_envelope(key):
    """LLK1 exp_tile<true> (Qwen's call) vs the fp32 golden: PCC only, metrics logged; this is the envelope the
    Exact vec_exp (bound above) lies inside (run.yaml: ULP <= max(LLK1 ULP, declared)).
    """
    from llk2_common import Impl

    fmt, dest = FMT[key]
    src = replace_nan(
        make_operand(TILE_DIM, TILE_DIM, fmt, dist=(-8.0, 8.0), seed=0), 1.0
    )
    res = run_unary(Impl.LLK1, Fn.EXP_APPROX, src, dest, tiles=1, blocks=1)
    golden = golden_tiled(ftz32(torch.exp(src.rm.to(torch.float32))).double(), fmt)
    assert_matches(golden, res, fmt, pcc_min=0.999)
