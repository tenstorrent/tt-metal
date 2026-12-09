# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-SOFTPLUS (CONTRACT.md §6): llk::vec_softplus(acc, beta, beta_reciprocal, threshold) (FP32 bit patterns,
run-time) = x if beta*x > threshold else log(1 + exp(beta*x)) / beta.

LLK 1.0 usage reproduced (Qwen: eltwise_binary_sfpu_no_bcast.cpp, ckl softplus): softplus_tile_init() +
softplus_tile(idst, beta, beta_reciprocal, threshold). Golden: torch.nn.functional.softplus(x, beta, threshold) in
fp32. Parameters: torch's defaults (beta 1, threshold 20) and beta 2 / threshold 10.
"""

from __future__ import annotations

import torch
from llk2_sfpu_common import Fn, UnarySpec, f32_bits, make_unary_tests

BF16_NAN = "Float16_b NaN does not come out NaN (copy_tile into Dest + SFPU store gives +-inf / 0 / the other operand; G-13)"
OP = "OP-SFPU-SOFTPLUS"


def spec(beta, threshold, suffix, shapes=None):
    return UnarySpec(
        op=OP + suffix,
        nonfinite_xfail={"bf16_d16": BF16_NAN, "bf16_d32": BF16_NAN},
        fn=Fn.SOFTPLUS,
        golden=lambda x, fmt: torch.nn.functional.softplus(
            x, beta=beta, threshold=threshold
        ),
        formats=["bf16_d16", "fp32_d32", "bf16_d32"],
        max_ulp={
            "bf16_d16": 2,
            "bf16_d32": 2,
            "fp32_d32": 4096,
        },  # fp32: LLK1 measured <= 2294 (~1.4e-4 rel)
        dist=(-20.0, 20.0),
        p=(f32_bits(beta), f32_bits(1.0 / beta), f32_bits(threshold)),
        boundary=[
            0.0,
            -0.0,
            threshold / beta,
            threshold / beta + 0.5,
            -88.0,
            -100.0,
            50.0,
            1e-30,
            -1e-30,
        ],
        **({"shapes": shapes} if shapes else {}),
    )


SPEC = spec(1.0, 20.0, "")
globals().update(
    {f"test_llk2_sfpu_softplus_{k}": v for k, v in make_unary_tests(SPEC).items()}
)
SPEC_B2 = spec(2.0, 10.0, "-beta2", shapes=[(2, 2)])
globals().update(
    {
        f"test_llk2_sfpu_softplus_beta2_{k}": v
        for k, v in make_unary_tests(SPEC_B2).items()
        if k == "positive"
    }
)
