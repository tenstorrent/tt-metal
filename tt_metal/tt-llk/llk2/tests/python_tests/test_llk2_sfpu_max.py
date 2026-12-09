# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-MAX (CONTRACT.md §6): llk::vec_max(acc, other) (two Dest tensors; float, Int32, UInt32 by the Dest format)
and llk::vec_max(acc, scalar) (float FP32 bits or integer).

LLK 1.0 usage reproduced: binary_max_tile_init() + binary_max_tile(idst0, idst1, idst0) (Qwen: sdpa_flash_decode.cpp
via ckl reduce helpers), binary_max_int32_tile / binary_max_uint32_tile, unary_max_tile_init() +
unary_max_tile(idst, bits) (Qwen: topk_route_prep_untilize_clamp.cpp CLAMP_BITS), unary_max_int32_tile. Golden:
torch.maximum. Exact (a selection); ties included.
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
OP = "OP-SFPU-MAX"
SPEC = BinarySpec(
    op=OP,
    nonfinite_xfail={"bf16_d16": BF16_NAN, "bf16_d32": BF16_NAN},
    fn=BFn.MAX,
    golden=lambda x, y, fmt, cmp: torch.maximum(x, y),
    formats=["bf16_d16", "fp32_d32", "int32_d32", "uint32_d32", "bf16_d32"],
    max_ulp={
        k: 0 for k in ("bf16_d16", "fp32_d32", "int32_d32", "uint32_d32", "bf16_d32")
    },
    ties=True,
)
globals().update(
    {f"test_llk2_sfpu_max_{k}": v for k, v in make_binary_tests(SPEC).items()}
)

US = UnarySpec(
    op=f"{OP}-scalar",
    nonfinite_xfail={"bf16_d16": BF16_NAN},
    fn=Fn.MAX_SCALAR,
    golden=lambda x, fmt: torch.maximum(x, torch.tensor(-1.25, dtype=x.dtype)),
    formats=["bf16_d16", "fp32_d32"],
    max_ulp={"bf16_d16": 0, "fp32_d32": 0},
    dist=(-4.0, 4.0),
    p=(f32_bits(-1.25), 0, 0),
    boundary=[-1.25, -1.2421875, -1.2578125, 0.0, -0.0],
    ct_scalar=True,
    shapes=[(1, 1), (4, 2)],
)
globals().update(
    {f"test_llk2_sfpu_max_scalar_{k}": v for k, v in make_unary_tests(US).items()}
)

US_INT = UnarySpec(
    op=f"{OP}-scalar-int32",
    fn=Fn.MAX_SCALAR,
    golden=lambda x, fmt: torch.maximum(x, torch.tensor(-1000.0, dtype=x.dtype)),
    formats=["int32_d32"],
    max_ulp={"int32_d32": 0},
    p=(-1000 & 0xFFFFFFFF, 0, 0),
    shapes=[(1, 1)],
)
globals().update(
    {
        f"test_llk2_sfpu_max_scalar_int32_{k}": v
        for k, v in make_unary_tests(US_INT).items()
        if k == "positive"
    }
)
