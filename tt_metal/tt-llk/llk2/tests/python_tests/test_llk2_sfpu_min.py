# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-MIN (CONTRACT.md §6): llk::vec_min(acc, other) (two Dest tensors; Int32, UInt32, float by the Dest format)
and llk::vec_min(acc, scalar).

LLK 1.0 usage reproduced: binary_min_int32_tile_init() + binary_min_int32_tile(idst0, idst1, idst0) (Qwen:
reduce.cpp through the ckl reduce helper, Int32 first), binary_min_tile / binary_min_uint32_tile,
unary_min_tile(idst, bits). Golden: torch.minimum. Exact; ties included.
"""

from __future__ import annotations

import torch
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
OP = "OP-SFPU-MIN"
SPEC = BinarySpec(
    op=OP,
    nonfinite_xfail={
        "bf16_d16": BF16_NAN,
        "fp32_d32": "binary_min_tile(NaN, y) / (x, NaN) returns the non-NaN operand (IEEE minimum: NaN)",
    },
    fn=BFn.MIN,
    golden=lambda x, y, fmt, cmp: torch.minimum(x, y),
    formats=["int32_d32", "bf16_d16", "fp32_d32", "uint32_d32"],
    max_ulp={k: 0 for k in ("bf16_d16", "fp32_d32", "int32_d32", "uint32_d32")},
    ties=True,
)
globals().update(
    {f"test_llk2_sfpu_min_{k}": v for k, v in make_binary_tests(SPEC).items()}
)

US = UnarySpec(
    op=f"{OP}-scalar",
    nonfinite_xfail={
        "bf16_d16": BF16_NAN,
        "fp32_d32": "unary_min_tile(NaN, s) returns s",
    },
    fn=Fn.MIN_SCALAR,
    golden=lambda x, fmt: torch.minimum(x, torch.tensor(2.5, dtype=x.dtype)),
    formats=["bf16_d16", "fp32_d32"],
    max_ulp={"bf16_d16": 0, "fp32_d32": 0},
    p=(f32_bits(2.5), 0, 0),
    boundary=[2.5, 2.484375, 2.515625, 0.0, -0.0],
    shapes=[(1, 1), (4, 2)],
)
globals().update(
    {f"test_llk2_sfpu_min_scalar_{k}": v for k, v in make_unary_tests(US).items()}
)
