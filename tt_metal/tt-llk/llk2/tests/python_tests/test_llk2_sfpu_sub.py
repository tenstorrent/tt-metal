# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-SUB (CONTRACT.md §6): llk::vec_sub(acc, other) = acc - other (two Dest tensors; float or Int32 by the Dest
format) and llk::vec_sub(acc, scalar) (float).

LLK 1.0 usage reproduced: sub_binary_tile_init() + sub_binary_tile(idst0, idst1, idst0) (Qwen: chunk_gdn_prep.cpp),
sub_int_tile_init() + sub_int_tile<Int32>(...), binop_with_scalar_tile_init() + sub_unary_tile(idst, bits). Golden: fp32
difference (float), wrapped integer difference (exact).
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
OP = "OP-SFPU-SUB"
SPEC = BinarySpec(
    op=OP,
    nonfinite_xfail={"bf16_d16": BF16_NAN, "bf16_d32": BF16_NAN},
    fn=BFn.SUB,
    golden=lambda x, y, fmt, cmp: x - y,
    formats=["bf16_d16", "fp32_d32", "int32_d32", "bf16_d32"],
    max_ulp={"bf16_d16": 1, "bf16_d32": 1, "fp32_d32": 0, "int32_d32": 0},
)
globals().update(
    {f"test_llk2_sfpu_sub_{k}": v for k, v in make_binary_tests(SPEC).items()}
)

US = UnarySpec(
    op=f"{OP}-scalar",
    nonfinite_xfail={"bf16_d16": BF16_NAN},
    fn=Fn.SUB_SCALAR,
    golden=lambda x, fmt: x - 0.75,
    formats=["bf16_d16", "fp32_d32"],
    max_ulp={"bf16_d16": 1, "fp32_d32": 0},
    dist=(-100.0, 100.0),
    p=(f32_bits(0.75), 0, 0),
    shapes=[(1, 1), (4, 2)],
)
globals().update(
    {f"test_llk2_sfpu_sub_scalar_{k}": v for k, v in make_unary_tests(US).items()}
)
