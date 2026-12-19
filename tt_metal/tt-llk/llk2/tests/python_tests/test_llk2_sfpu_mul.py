# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-MUL (CONTRACT.md §6): llk::vec_mul(acc, other) (two Dest tensors, D-09) and llk::vec_mul(acc, scalar)
(FP32 bits, run-time std::uint32_t or llk::ct<V>): acc = acc * other / acc * scalar.

LLK 1.0 usage reproduced: mul_binary_tile_init() + mul_binary_tile(idst0, idst1, odst = idst0) (Qwen:
eltwise_binary_sfpu_no_bcast.cpp, eltwise_binary_sfpu_scalar.cpp, chunk_gdn_prep.cpp, sdpa_flash_decode.cpp) and
binop_with_scalar_tile_init() + mul_unary_tile(idst, fp32 bits) (Qwen: layernorm.cpp / layernorm_large_tensor.cpp
1/W, reduce.cpp post-mul scaler, chunk_gdn_prep.cpp). Golden: fp32 product of the inputs as held (FTZ), rounded to
the output format. Integer vec_mul is not in this freeze (refused, host must-not-compile).
"""

from __future__ import annotations

from llk2_sfpu_common import (
    BFn,
    BinarySpec,
    Fn,
    UnarySpec,
    f32_bits,
    make_binary_tests,
    make_unary_tests,
)

BF16_NAN = "Float16_b NaN does not come out NaN (copy_tile into Dest + SFPU store gives +-inf / 0 / the other operand; G-13)"
OP = "OP-SFPU-MUL"
SPEC = BinarySpec(
    op=OP,
    nonfinite_xfail={"bf16_d16": BF16_NAN, "bf16_d32": BF16_NAN},
    fn=BFn.MUL,
    golden=lambda x, y, fmt, cmp: x * y,
    formats=["bf16_d16", "fp32_d32", "bf16_d32"],
    max_ulp={"bf16_d16": 0, "bf16_d32": 1, "fp32_d32": 0},
)
globals().update(
    {f"test_llk2_sfpu_mul_{k}": v for k, v in make_binary_tests(SPEC).items()}
)

for name, s in {"inv4096": 1.0 / 4096, "third": 0.3333333432674408}.items():
    us = UnarySpec(
        op=f"{OP}-scalar-{name}",
        nonfinite_xfail={"bf16_d16": BF16_NAN, "bf16_d32": BF16_NAN},
        fn=Fn.MUL_SCALAR,
        golden=lambda x, fmt, s=s: x * s,
        formats=["bf16_d16", "fp32_d32", "bf16_d32"],
        max_ulp={"bf16_d16": 1, "bf16_d32": 1, "fp32_d32": 0},
        dist=(-100.0, 100.0),
        p=(f32_bits(s), 0, 0),
        regions=name == "inv4096",
        ct_scalar=name == "inv4096",
        shapes=[(1, 1), (4, 2)],
    )
    globals().update(
        {
            f"test_llk2_sfpu_mul_scalar_{name}_{k}": v
            for k, v in make_unary_tests(us).items()
        }
    )
