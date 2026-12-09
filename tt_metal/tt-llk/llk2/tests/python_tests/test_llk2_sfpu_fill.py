# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-FILL (CONTRACT.md §6): llk::vec_fill(acc, value) — every datum of acc := value, given as the bit pattern
of acc's format (FP32 bits for a float Dest tensor, the integer for Int32 / UInt32 / UInt16); value is a run-time
std::uint32_t or a compile-time llk::ct<V>.

LLK 1.0 usage reproduced (Qwen: fill_pad_compute.cpp FILL_PAD_FILL_FN, eltwise_sfpu_metal2.cpp): fill_tile_init() +
fill_tile_bitcast(idst, fp32 bits) for float tensors and fill_tile_int<fmt>(idst, value) for integer ones. Golden:
the value as the output format holds it. Exact (fill writes the value; bf16 Dest keeps the top 16 bits: the
golden value is bf16-exact).
"""

from __future__ import annotations

import torch
from llk2_sfpu_common import Fn, UnarySpec, f32_bits, make_unary_tests

OP = "OP-SFPU-FILL"

FLOAT_VALUES = {
    "neg": -3.5,
    "big": 3.0e38 if False else 1.5e30,
    "inf": float("inf"),
    "negzero": -0.0,
}
for name, v in FLOAT_VALUES.items():
    vv = float(
        torch.tensor(v, dtype=torch.bfloat16)
    )  # bf16-exact so every format holds it
    s = UnarySpec(
        op=f"{OP}-{name}",
        fn=Fn.FILL,
        golden=lambda x, fmt, vv=vv: torch.full_like(x, vv),
        formats=["bf16_d16", "fp32_d32", "bf16_d32"],
        max_ulp={"bf16_d16": 0, "bf16_d32": 0, "fp32_d32": 0},
        p=(f32_bits(vv), 0, 0),
        nonfinite=[float("inf"), float("nan")],
        shapes=[(1, 1), (4, 2)] if name == "neg" else [(2, 1)],
        ct_scalar=name == "neg",
    )
    tests = make_unary_tests(s)
    if name != "neg":
        tests = {k: t for k, t in tests.items() if k == "positive"}
    globals().update({f"test_llk2_sfpu_fill_{name}_{k}": t for k, t in tests.items()})

INT_VALUES = {
    "int32_d32": -123456789 & 0xFFFFFFFF,
    "uint32_d32": 0xFFFFFFFE,
    "uint16_d16": 54321,
}
for key, bits in INT_VALUES.items():
    signed = bits - 2**32 if key == "int32_d32" and bits >= 2**31 else bits
    s = UnarySpec(
        op=f"{OP}-{key}",
        fn=Fn.FILL,
        golden=lambda x, fmt, v=signed: torch.full_like(x, float(v)),
        formats=[key],
        max_ulp={key: 0},
        p=(bits, 0, 0),
        shapes=[(1, 1), (2, 2)],
        ct_scalar=key == "int32_d32",
    )
    tests = make_unary_tests(s)
    globals().update({f"test_llk2_sfpu_fill_{key}_{k}": t for k, t in tests.items()})
