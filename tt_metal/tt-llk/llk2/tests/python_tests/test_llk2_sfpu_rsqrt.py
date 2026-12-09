# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-RSQRT (CONTRACT.md §6): llk::vec_rsqrt<vec_modifiers{.region}>(acc) = 1/sqrt(x) in place.

LLK 1.0 usage reproduced (Qwen: layernorm*.cpp, sigmoid_gated_rms_norm.cpp, chunk_gdn_prep.cpp): rsqrt_tile_init() +
rsqrt_tile<RsqrtMode::Default>(idst[, VectorMode::C]) with APPROX = false (ckl::Rsqrt<Approx::Exact>); layernorm_sharded
uses VectorMode::C (LeftFaces). Golden: torch.rsqrt in fp32. Domain edges: rsqrt(0) = +inf, rsqrt(+inf) = 0, tiny and
huge positives; negative inputs (NaN) and NaN only in the non-finite test.
"""

from __future__ import annotations

import torch
from llk2_sfpu_common import Fn, UnarySpec, make_unary_tests

OP = "OP-SFPU-RSQRT"

SPEC = UnarySpec(
    op=OP,
    fn=Fn.RSQRT,
    golden=lambda x, fmt: torch.where(
        x == 0, torch.copysign(torch.full_like(x, float("inf")), x), torch.rsqrt(x)
    ),
    formats=["bf16_d16", "fp32_d32", "bf16_d32"],
    max_ulp={"bf16_d16": 1, "bf16_d32": 1, "fp32_d32": 2},
    dist=(0.001, 100.0),
    domain=(0.0, None),
    domain_fill=4.0,
    boundary=[
        0.0,
        1.0,
        4.0,
        0.25,
        1e-30,
        1.1754943508222875e-38,
        1e30,
        3.0e38,
        2.0,
        0.5,
        100.0,
        1e-3,
    ],
    nonfinite=[float("inf"), float("nan"), -1.0, -0.0],
    nonfinite_xfail={
        k: "Float16_b: rsqrt_tile(NaN), rsqrt_tile(-1) give +inf, rsqrt_tile(-0.0) gives +inf (Float32 in a 32-bit Dest: IEEE NaN / -inf)"
        for k in ("bf16_d16", "bf16_d32")
    },
    regions=True,
)
globals().update(
    {f"test_llk2_sfpu_rsqrt_{k}": v for k, v in make_unary_tests(SPEC).items()}
)
