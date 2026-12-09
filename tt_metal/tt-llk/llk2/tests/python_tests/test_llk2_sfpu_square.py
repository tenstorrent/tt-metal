# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-SQUARE (CONTRACT.md §6): llk::vec_square<vec_modifiers{.region}>(acc) = x * x.

LLK 1.0 usage reproduced (Qwen: layernorm_large_tensor.cpp via ckl::square): square_tile_init() +
square_tile<DST_ACCUM_MODE, vec_mode>(idst). Golden: x * x in fp32 (overflow -> +inf, tiny -> 0 by FTZ).
"""

from __future__ import annotations

from llk2_sfpu_common import Fn, UnarySpec, make_unary_tests

BF16_NAN = "Float16_b NaN does not come out NaN (copy_tile into Dest + SFPU store gives +-inf / 0 / the other operand; G-13)"
OP = "OP-SFPU-SQUARE"
SPEC = UnarySpec(
    op=OP,
    nonfinite_xfail={"bf16_d16": BF16_NAN, "bf16_d32": BF16_NAN},
    fn=Fn.SQUARE,
    golden=lambda x, fmt: x * x,
    formats=["bf16_d16", "fp32_d32", "bf16_d32"],
    max_ulp={"bf16_d16": 1, "bf16_d32": 1, "fp32_d32": 1},
    dist=(-100.0, 100.0),
    boundary=[
        0.0,
        -0.0,
        1.0,
        -1.0,
        1.8446744073709552e19,
        -1.9e19,
        1e-20,
        -1e-20,
        3.0,
        1e30,
    ],
    regions=True,
)
globals().update(
    {f"test_llk2_sfpu_square_{k}": v for k, v in make_unary_tests(SPEC).items()}
)
