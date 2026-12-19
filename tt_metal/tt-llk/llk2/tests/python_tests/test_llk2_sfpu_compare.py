# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-COMPARE (CONTRACT.md §6): llk::vec_compare<vec_modifiers{.compare = Eq|Ne|Lt|Gt|Le|Ge}>(acc, other):
acc = (acc OP other) ? 1 : 0 (1.0 / 0.0 for a float Dest tensor, 1 / 0 for an integer one).

LLK 1.0 usage reproduced: eq_binary_tile_init() + eq_binary_tile(idst0, idst1, idst0) and lt_binary_tile (Qwen:
eltwise_binary_sfpu_col_bcast.cpp, float), eq_int_tile_init<Int32>() + eq_int_tile<Int32>(...) (Qwen:
eltwise_binary_sfpu.cpp), lt/gt/le/ge/ne_int_tile<fmt>, ne/gt/le/ge_binary_tile. Golden: torch comparison. Exact;
~1/4 of the datums are ties so Eq / Le / Ge see true results.
"""

from __future__ import annotations

import torch
from llk2_sfpu_common import BFn, BinarySpec, Cmp, make_binary_tests

OP = "OP-SFPU-COMPARE"
OPS = {
    Cmp.Eq: torch.eq,
    Cmp.Ne: torch.ne,
    Cmp.Lt: torch.lt,
    Cmp.Gt: torch.gt,
    Cmp.Le: torch.le,
    Cmp.Ge: torch.ge,
}


def golden(x, y, fmt, cmp):
    return OPS[cmp](x, y).to(x.dtype)


SPEC = BinarySpec(
    op=OP,
    fn=BFn.COMPARE,
    golden=golden,
    formats=["bf16_d16", "fp32_d32", "int32_d32"],
    max_ulp={"bf16_d16": 0, "fp32_d32": 0, "int32_d32": 0, "uint16_d16": 0},
    cmps=[Cmp.Eq, Cmp.Lt, Cmp.Ne, Cmp.Gt, Cmp.Le, Cmp.Ge],
    shapes=[(1, 1), (2, 2)],
    ties=True,
)
globals().update(
    {f"test_llk2_sfpu_compare_{k}": v for k, v in make_binary_tests(SPEC).items()}
)

SPEC_U16 = BinarySpec(
    op=OP + "-uint16",
    fn=BFn.COMPARE,
    golden=golden,
    formats=["uint16_d16"],
    max_ulp={"uint16_d16": 0},
    cmps=[Cmp.Eq, Cmp.Lt],
    shapes=[(1, 1)],
    ties=True,
)
globals().update(
    {
        f"test_llk2_sfpu_compare_uint16_{k}": v
        for k, v in make_binary_tests(SPEC_U16).items()
        if k == "positive"
    }
)
