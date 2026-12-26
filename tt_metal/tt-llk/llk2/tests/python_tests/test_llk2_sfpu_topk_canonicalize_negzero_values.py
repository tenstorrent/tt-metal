# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-TOPK-CANONICALIZE-NEGZERO-VALUES (CONTRACT.md §OP-SFPU-TOPK-CANONICALIZE-NEGZERO-VALUES):
llk::vec_topk_canonicalize_negzero_values<{.topk_order = Descending, .topk_stable = true}>(values) rewrites every
-0.0 of the two value tiles to +0.0 and leaves every other datum (and the Dest past the values) untouched.

LLK 1.0 usage reproduced (Qwen sampling.cpp, stable_sort = true): topk_tile_init(); topk_canonicalize_negzero_values
(0) before topk_local_sort, so -0.0 and +0.0 tie on index order. In a 16-bit Dest the copy already canonicalises
+-0 (the call is a no-op there); in a 32-bit Dest it is the op that does it.

Cases: Float32 in a 32-bit Dest (4 Float32 tiles; tiles 2, 3 carry -0.0 and must keep it: the op touches the
values only) and Float16_b in a 16-bit Dest (Qwen's format). Exact, sign-aware rule on the bit patterns.
"""

from __future__ import annotations

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation
from llk2_common import (
    assert_matches,
    assert_negative_control,
    equivalence,
    impl_params,
)
from llk2_topk_common import HEADERS, TOPK_EDGES, Stage, run_topk_kernel

OP = "OP-SFPU-TOPK-CANONICALIZE-NEGZERO-VALUES"
IMPLS = impl_params("vec", *HEADERS)
F = DataFormat
U32 = F.UInt32
CASES = {
    "fp32_dest32": (F.Float32, DestAccumulation.Yes),
    "bf16_dest16": (F.Float16_b, DestAccumulation.No),
}


def stimuli(seed: int, fmt) -> list[torch.Tensor]:
    """Four row-major tiles: random values with ~1/4 -0.0, +0.0 and the topk edge samples sprinkled in."""
    gen = torch.Generator().manual_seed(seed)
    tdt = torch.bfloat16 if fmt == F.Float16_b else torch.float32
    out = []
    for t in range(4):
        v = (torch.rand((32, 32), generator=gen, dtype=torch.float64) * 20 - 10).to(tdt)
        sel = torch.randint(0, 4, (32, 32), generator=gen)
        v[sel == 0] = -0.0
        v[sel == 1] = 0.0
        e = torch.tensor(TOPK_EDGES, dtype=tdt)
        v.view(-1)[t * 7 : t * 7 + len(e)] = e
        out.append(v)
    return out


def bits(x: torch.Tensor) -> torch.Tensor:
    """Bit patterns as exact integers (sign of zero kept)."""
    if x.dtype == torch.bfloat16:
        return (x.view(torch.int16).to(torch.int64) & 0xFFFF).double()
    return (x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF).double()


def plus_zero(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x == 0, torch.zeros_like(x), x)


def run(impl, case, seed=0):
    fmt, acc = CASES[case]
    t = stimuli(seed, fmt)
    r = run_topk_kernel(
        impl,
        Stage.Canonicalize,
        (t[0], t[1]),
        (t[2], t[3]),
        {"TRANSPOSE": False, "STABLE": True, "LOGK": 5, "M_ITER": 0, "SKIP_SECOND": 0},
        fmt=fmt,
        dest_acc=acc,
    )
    tdt = t[0].dtype
    res = [r[0], r[1], r[2].to(tdt), r[3].to(tdt)]
    return fmt, t, res


def golden(fmt, t):
    """Value tiles: -0 -> +0. Tiles 2, 3: unchanged in a 32-bit Dest; the 16-bit copy canonicalises them too."""
    g = [plus_zero(t[0]), plus_zero(t[1])]
    g += [t[2], t[3]] if fmt == F.Float32 else [plus_zero(t[2]), plus_zero(t[3])]
    return g


def flat(tiles):
    return torch.cat([bits(x).flatten() for x in tiles])


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("seed", [0, 1])
def test_llk2_sfpu_topk_canonicalize_negzero_values(impl, case, seed):
    fmt, t, res = run(impl, case, seed)
    assert_matches(flat(golden(fmt, t)), flat(res), U32, exact=True)
    equivalence(f"{OP}-{case}-s{seed}", impl, flat(res), U32, bitwise_expected=True)


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_canonicalize_negzero_values_negctl_keeps_negzero(impl):
    """The identity golden (value tiles keep -0.0) must fail: the op is observable in a 32-bit Dest."""
    fmt, t, res = run(impl, "fp32_dest32")
    assert_negative_control(flat(t), flat(res), U32, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_canonicalize_negzero_values_negctl_touches_indices(impl):
    """Canonicalising the tiles past the values too (tiles 2, 3) must fail: the op owns the values only."""
    fmt, t, res = run(impl, "fp32_dest32")
    assert_negative_control(flat([plus_zero(x) for x in t]), flat(res), U32, exact=True)
