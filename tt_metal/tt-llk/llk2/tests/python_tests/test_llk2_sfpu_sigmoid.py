# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-SIGMOID (CONTRACT.md §6): llk::vec_sigmoid<vec_modifiers{.region, .thread}>(acc) = 1 / (1 + exp(-x)).

LLK 1.0 usage reproduced (Qwen: sigmoid_gated_rms_norm.cpp, eltwise_sfpu_metal2.cpp, eltwise_binary_sfpu_no_bcast.cpp
via ckl::Sigmoid): sigmoid_tile_init<false>() + sigmoid_tile<VectorMode::RC, false>(idst); pack-thread form
sigmoid_tile_init_pack<false>() + sigmoid_tile_pack(idst) (.thread = Pack). Golden: torch.sigmoid in fp32.
"""

from __future__ import annotations

import torch
from llk2_sfpu_common import Fn, UnarySpec, make_unary_tests

BF16_NAN = "Float16_b NaN does not come out NaN (copy_tile into Dest + SFPU store gives +-inf / 0 / the other operand; G-13)"
OP = "OP-SFPU-SIGMOID"
SPEC = UnarySpec(
    op=OP,
    nonfinite_xfail={
        "bf16_d16": BF16_NAN,
        "bf16_d32": BF16_NAN,
        "fp32_d32": "sigmoid_tile(NaN) is not NaN in a 32-bit Dest",
    },
    fn=Fn.SIGMOID,
    golden=lambda x, fmt: torch.sigmoid(x),
    formats=["bf16_d16", "fp32_d32", "bf16_d32"],
    max_ulp={"bf16_d16": 1, "bf16_d32": 1, "fp32_d32": 4},
    dist=(-10.0, 10.0),
    boundary=[0.0, 20.0, -20.0, 88.0, -88.0, 100.0, -100.0, 1e-30, -1e-30, 0.5, -0.5],
    nonfinite=[float("inf"), float("-inf"), float("nan"), -0.0],
    regions=True,
    pack_thread=True,
)
globals().update(
    {f"test_llk2_sfpu_sigmoid_{k}": v for k, v in make_unary_tests(SPEC).items()}
)
