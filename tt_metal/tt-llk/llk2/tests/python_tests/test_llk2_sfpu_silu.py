# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-SILU (CONTRACT.md §6): llk::vec_silu<vec_modifiers{.thread}>(acc) = x * sigmoid(x).

LLK 1.0 usage reproduced: silu_tile_init() + silu_tile(idst) (eltwise_binary_sfpu_no_bcast.cpp, silu_glu) and the
pack-thread form silu_tile_init_pack() + silu_tile_pack<false>(idst) (Qwen qkv_causal_conv1d_silu.cpp; .thread =
Pack). Golden: torch.nn.functional.silu in fp32.
"""

from __future__ import annotations

import torch
from llk2_sfpu_common import Fn, UnarySpec, make_unary_tests

BF16_NAN = "Float16_b NaN does not come out NaN (copy_tile into Dest + SFPU store gives +-inf / 0 / the other operand; G-13)"
OP = "OP-SFPU-SILU"
SPEC = UnarySpec(
    op=OP,
    nonfinite_xfail={
        "bf16_d16": BF16_NAN,
        "bf16_d32": BF16_NAN,
        "fp32_d32": "silu_tile(-inf) is +inf (IEEE: NaN) and silu_tile(x <= -88) underflows to 0 where fp32 holds a normal value",
    },
    fn=Fn.SILU,
    golden=lambda x, fmt: torch.nn.functional.silu(x),
    formats=["bf16_d16", "fp32_d32", "bf16_d32"],
    max_ulp={"bf16_d16": 1, "bf16_d32": 1, "fp32_d32": 4},
    dist=(-10.0, 10.0),
    boundary=[0.0, 20.0, -20.0, 88.0, -80.0, 100.0, 1e-30, -1e-30, 0.5, -0.5],
    nonfinite=[
        float("inf"),
        float("-inf"),
        float("nan"),
        -0.0,
        -88.0,
        -100.0,
    ],  # -88 / -100: underflow
    pack_thread=True,
)
globals().update(
    {f"test_llk2_sfpu_silu_{k}": v for k, v in make_unary_tests(SPEC).items()}
)
