# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-NEGATIVE (CONTRACT.md §6): llk::vec_negative(acc) = -x (float: sign flip; Int32: two's complement negate).

LLK 1.0 usage reproduced (Qwen: chunk_gdn_prep.cpp): negative_tile_init() + negative_tile(idst) (float),
negative_tile_int32(idst) (Int32, chosen by the Dest tensor's format). Golden: -x. Exact.
"""

from __future__ import annotations

from llk2_sfpu_common import Fn, UnarySpec, make_unary_tests

BF16_NAN = "Float16_b NaN does not come out NaN (copy_tile into Dest + SFPU store gives +-inf / 0 / the other operand; G-13)"
OP = "OP-SFPU-NEGATIVE"
SPEC = UnarySpec(
    op=OP,
    nonfinite_xfail={"bf16_d16": BF16_NAN, "bf16_d32": BF16_NAN},
    fn=Fn.NEGATIVE,
    golden=lambda x, fmt: -x,
    formats=["bf16_d16", "fp32_d32", "bf16_d32", "int32_d32"],
    max_ulp={"bf16_d16": 0, "bf16_d32": 0, "fp32_d32": 0, "int32_d32": 0},
    dist=(-100.0, 100.0),
    keep_negzero=True,
    boundary=[0.0, -0.0, 1.0, -1.0, 3.0e38, -3.0e38, 1e-30],
)
globals().update(
    {f"test_llk2_sfpu_negative_{k}": v for k, v in make_unary_tests(SPEC).items()}
)
