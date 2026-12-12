# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-TOPK-MARK-NEGINF-INDICES (CONTRACT.md §OP-SFPU-TOPK-MARK-NEGINF-INDICES):
llk::vec_topk_mark_neginf_indices<{.topk_k = K}>(values, indices) sets the index word to 0xFFFFFFFF wherever the
value word at the same position of the K-sequence is exactly fp32 -inf (0xFF800000); everything else unchanged.

LLK 1.0 usage reproduced (Qwen topk_large_indices compute.cpp, 32-bit Dest, Float32 survivor values + UInt32
indices): topk_large_indices_mark_neginf_indices_init(); topk_large_indices_mark_neginf_indices<K>(0) after the
final rebuild, before packing.

Golden (ckernel_sfpu_topk_xl.h:3850-3877): a bitwise compare (XOR == 0): +inf, NaN with the -inf exponent
(0xFF800001), -FLT_MAX (0xFF7FFFFF), -0.0 do not mark; K = 512 covers rows 0..15. Bitwise, exact rule.
"""

from __future__ import annotations

import pytest
import torch
from helpers.format_config import DataFormat
from llk2_common import (
    assert_matches,
    assert_negative_control,
    equivalence,
    impl_params,
)
from llk2_topk_common import (
    HEADERS,
    INVALID_INDEX,
    NEG_INF_WORD,
    XL_TILES,
    run_xl_kernel,
    xl_covered,
    xl_words,
)

OP = "OP-SFPU-TOPK-MARK-NEGINF-INDICES"
IMPLS = impl_params("vec", *HEADERS)
U32 = DataFormat.UInt32
STAGE = 3
NEAR = [
    0x7F800000,
    0xFF800001,
    0xFF7FFFFF,
    0x80000000,
    0x00000000,
    0xFFC00000,
    0x7F800001,
    0x3F800000,
]


def stimuli(seed: int, frac: float = 0.3) -> list[torch.Tensor]:
    """4 tiles: fp32 value words (random, ~frac exactly -inf, the near-miss words above sprinkled), any tile may be
    read as values or indices."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(4):
        v = (torch.rand((32, 32), generator=gen, dtype=torch.float64) * 200 - 100).to(
            torch.float32
        )
        w = v.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        w[torch.rand((32, 32), generator=gen) < frac] = NEG_INF_WORD
        pos = torch.randperm(1024, generator=gen)[: 4 * len(NEAR)]
        w.view(-1)[pos] = torch.tensor(NEAR * 4)
        out.append(w)
    return out


def golden(t, k, cov=None, word=NEG_INF_WORD):
    out = [x.clone() for x in t]
    T = XL_TILES[k]
    cov = xl_covered(k) if cov is None else cov
    for tile in range(T):
        out[T + tile] = torch.where(
            cov & (t[tile] == word),
            torch.full_like(t[tile], INVALID_INDEX),
            t[T + tile],
        )
    return out


def run(impl, k, seed=0, frac=0.3):
    t = stimuli(seed, frac)
    return t, run_xl_kernel(impl, t, {"STAGE": STAGE, "TOPK_K": k, "CHUNK_ID": 0})


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("seed", [0, 1])
def test_llk2_sfpu_topk_mark_neginf_indices(impl, k, seed):
    t, res = run(impl, k, seed)
    assert_matches(xl_words(golden(t, k)), xl_words(res), U32, exact=True)
    equivalence(f"{OP}-k{k}-s{seed}", impl, xl_words(res), U32, bitwise_expected=True)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("frac", [0.0, 1.0], ids=["none", "all"])
def test_llk2_sfpu_topk_mark_neginf_indices_extremes(impl, frac):
    """No -inf at all (indices untouched) / every value -inf (every covered index marked)."""
    t, res = run(impl, 2048, 9, frac)
    assert_matches(xl_words(golden(t, 2048)), xl_words(res), U32, exact=True)


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_mark_neginf_indices_negctl_identity(impl):
    """Nothing marked as the golden must fail."""
    t, res = run(impl, 1024, 3)
    assert_negative_control(xl_words(t), xl_words(res), U32, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_mark_neginf_indices_negctl_full_tile_512(impl):
    """K = 512 marking rows 16..31 too as the golden must fail."""
    t, res = run(impl, 512, 4)
    assert_negative_control(
        xl_words(golden(t, 512, cov=xl_covered(1024))), xl_words(res), U32, exact=True
    )
