# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-ADD (CONTRACT.md §6): llk::vec_add(acc, other) (two Dest tensors; float or Int32 / UInt32 / UInt16 by the
Dest format) and llk::vec_add(acc, scalar) (float, FP32 bits).

LLK 1.0 usage reproduced: add_binary_tile_init() + add_binary_tile(idst0, idst1, idst0) (Qwen:
eltwise_binary_sfpu_no_bcast.cpp, sdpa_flash_decode.cpp), add_int_tile_init() + add_int_tile<fmt>(...) (Qwen:
eltwise_binary_sfpu_no_bcast.cpp, Int32), binop_with_scalar_tile_init() + add_unary_tile(idst, bits) (Qwen:
chunk_gdn_prep.cpp). Golden: fp32 sum (float; 16-bit Dest truncates the store, 1 ULP), wrapped integer sum (ints,
exact). OP-VEC-FORMATS covers the integer formats in more shapes.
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
OP = "OP-SFPU-ADD"
SPEC = BinarySpec(
    op=OP,
    nonfinite_xfail={"bf16_d16": BF16_NAN, "bf16_d32": BF16_NAN},
    fn=BFn.ADD,
    golden=lambda x, y, fmt, cmp: x + y,
    formats=["bf16_d16", "fp32_d32", "int32_d32", "bf16_d32", "uint16_d16"],
    max_ulp={
        "bf16_d16": 1,
        "bf16_d32": 1,
        "fp32_d32": 0,
        "int32_d32": 0,
        "uint16_d16": 0,
    },
)
globals().update(
    {f"test_llk2_sfpu_add_{k}": v for k, v in make_binary_tests(SPEC).items()}
)

US = UnarySpec(
    op=f"{OP}-scalar",
    nonfinite_xfail={"bf16_d16": BF16_NAN},
    fn=Fn.ADD_SCALAR,
    golden=lambda x, fmt: x + 1.5,
    formats=["bf16_d16", "fp32_d32"],
    max_ulp={"bf16_d16": 1, "fp32_d32": 0},
    dist=(-100.0, 100.0),
    p=(f32_bits(1.5), 0, 0),
    ct_scalar=True,
    shapes=[(1, 1), (4, 2)],
)
globals().update(
    {f"test_llk2_sfpu_add_scalar_{k}": v for k, v in make_unary_tests(US).items()}
)
