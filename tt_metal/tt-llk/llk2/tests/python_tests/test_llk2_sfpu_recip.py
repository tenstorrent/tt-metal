# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-RECIP (CONTRACT.md §6): llk::vec_recip<vec_modifiers{.region}>(acc) = 1 / x.

LLK 1.0 usage reproduced (Qwen: sampling.cpp recip_block_inplace, sdpa.cpp / sdpa_flash_decode.cpp): recip_tile_init()
+ recip_tile(idst) with the defaults (dest_acc from DST_ACCUM_MODE, ReciprocalApproxMode::Default = APPROX = false);
VectorMode R / C via recip_tile(idst, vm). Golden: 1 / x in fp32; edges recip(+-0) = +-inf, recip(+-inf) = +-0,
recip(huge) flushes to 0 (FTZ).
"""

from __future__ import annotations

import torch
from llk2_sfpu_common import Fn, UnarySpec, make_unary_tests

BF16_NAN = "Float16_b NaN does not come out NaN (copy_tile into Dest + SFPU store gives +-inf / 0 / the other operand; G-13)"
OP = "OP-SFPU-RECIP"
SPEC = UnarySpec(
    op=OP,
    nonfinite_xfail={
        "bf16_d16": BF16_NAN,
        "bf16_d32": BF16_NAN,
        "fp32_d32": "recip_tile(NaN) is 0 (and recip(-0.0) = +inf in a 16-bit Dest)",
    },
    fn=Fn.RECIP,
    golden=lambda x, fmt: torch.reciprocal(x),
    formats=["bf16_d16", "fp32_d32", "bf16_d32"],
    max_ulp={"bf16_d16": 1, "bf16_d32": 1, "fp32_d32": 2},
    dist=(-16.0, 16.0),
    boundary=[
        1.0,
        -1.0,
        2.0,
        3.0,
        0.5,
        1e-30,
        -1e-30,
        1e30,
        -1e30,
        3.0e38,
        1.1754943508222875e-38,
        7.0,
        1024.0,
    ],
    nonfinite=[0.0, -0.0, float("inf"), float("-inf"), float("nan")],
    regions=True,
)
globals().update(
    {f"test_llk2_sfpu_recip_{k}": v for k, v in make_unary_tests(SPEC).items()}
)
