# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-ROUND (CONTRACT.md §6): llk::vec_round<vec_modifiers{.round = Floor|Ceil|Trunc|Nearest}>(acc[, decimals]).

LLK 1.0 usage reproduced: rounding_op_tile_init() + floor_tile(idst) (Qwen sampling.cpp, after rand_tile),
ceil_tile, trunc_tile, round_tile(idst, decimals) (Nearest; decimals an int32 run-time scalar). Golden: torch.floor /
ceil / trunc; Nearest: round half to even of x * 10^d / 10^d (torch.round(x, decimals=d)). Floor / Ceil / Trunc
exact; values >= 2^23 (fp32) / 2^7 (bf16) are already integers.
"""

from __future__ import annotations

import torch
from llk2_sfpu_common import Fn, RoundMode, UnarySpec, make_unary_tests

BF16_NAN = "Float16_b NaN does not come out NaN (copy_tile into Dest + SFPU store gives +-inf / 0 / the other operand; G-13)"
OP = "OP-SFPU-ROUND"
BOUNDARY = [
    0.5,
    -0.5,
    1.5,
    2.5,
    -2.5,
    255.99998474121094,
    0.9999999403953552,
    -0.9999999403953552,
    1.0,
    -1.0,
    0.0,
    8388607.5,
    -8388607.5,
    1e-30,
    -1e-30,
    3.0e38,
]
GOLDEN = {
    RoundMode.Floor: lambda x, fmt: torch.floor(x),
    RoundMode.Ceil: lambda x, fmt: torch.ceil(x),
    RoundMode.Trunc: lambda x, fmt: torch.trunc(x),
}
for mode, g in GOLDEN.items():
    s = UnarySpec(
        op=f"{OP}-{mode.name}",
        fn=Fn.ROUND,
        golden=g,
        formats=(
            ["bf16_d16", "fp32_d32", "bf16_d32"]
            if mode is RoundMode.Floor
            else ["bf16_d16", "fp32_d32"]
        ),
        max_ulp={"bf16_d16": 0, "bf16_d32": 0, "fp32_d32": 0},
        dist=(-300.0, 300.0),
        mode=mode.value,
        boundary=BOUNDARY,
        nonfinite_xfail={k: BF16_NAN for k in ("bf16_d16", "bf16_d32")},
        shapes=[(1, 1), (4, 2)] if mode is RoundMode.Floor else [(2, 1)],
    )
    globals().update(
        {
            f"test_llk2_sfpu_round_{mode.name.lower()}_{k}": v
            for k, v in make_unary_tests(s).items()
        }
    )

for decimals in (0, 2):
    s = UnarySpec(
        op=f"{OP}-Nearest{decimals}",
        fn=Fn.ROUND,
        golden=lambda x, fmt, d=decimals: torch.round(x, decimals=d),
        formats=["bf16_d16", "fp32_d32"],
        max_ulp={"bf16_d16": 1, "fp32_d32": 1},
        dist=(-300.0, 300.0),
        mode=RoundMode.Nearest.value,
        p=(decimals, 0, 0),
        boundary=BOUNDARY[:8],
        shapes=[(2, 1)],
        nonfinite=[],
    )
    globals().update(
        {
            f"test_llk2_sfpu_round_nearest{decimals}_{k}": v
            for k, v in make_unary_tests(s).items()
            if k in ("positive", "negctl_not_applied")
        }
    )
