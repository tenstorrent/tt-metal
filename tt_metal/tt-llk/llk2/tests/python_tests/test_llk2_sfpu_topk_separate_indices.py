# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-TOPK-SEPARATE-INDICES (CONTRACT.md §OP-SFPU-TOPK-SEPARATE-INDICES): llk::vec_topk_separate_indices<{.topk_k
= K}>(keys, indices, chunk_base) splits each fused [bf16 value | stamp] word of the K-sequence: the key word keeps its
value half (low 16 bits cleared), and the index word at the same position of `indices` (the Dest tiles right after
the keys) becomes chunk_base | the stamp decoded to the datum's position in its L1 chunk.

LLK 1.0 usage reproduced (Qwen topk_large_indices compute.cpp, 32-bit Dest): topk_xl_separate_indices_row_major_
init_static<0, 0>() once, then per chunk reinit() + separate_indices_row_major<K>(0) + advance_chunk_base<K>()
(LREG12 state, chunk b gets base b * K). LLK 2.0 takes the base as an explicit runtime argument (D-21).

Golden (ckernel_sfpu_topk_xl.h:3373-3447): decode(raw) = col_lo4 | row_lo4 << 4 | col_hi << 8 | row_hi << 9 |
(K = 2048: tile << 10) of the stamp (row, col, tile) (the 5-bit chunk id in bits 15:11 is dropped); rows outside the
sequence (K = 512: rows 16..31) unchanged in both regions. Bitwise, exact rule. BLOCKS = 3 chunks per run.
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
    XL_TILES,
    run_xl_kernel,
    xl_covered,
    xl_decode,
    xl_garbage,
    xl_random_keys,
    xl_stamp,
    xl_words,
)

OP = "OP-SFPU-TOPK-SEPARATE-INDICES"
IMPLS = impl_params("vec", *HEADERS)
U32 = DataFormat.UInt32
STAGE = 2
BLOCKS = 3


def stimuli(k: int, seed: int, chunk_id: int) -> list[torch.Tensor]:
    """Per block: the sequence tiles hold sorted-looking fused words (a random permutation of the K stamps, chunk_id
    in bits 15:11, over random bf16 values); every other tile arbitrary words."""
    gen = torch.Generator().manual_seed(seed)
    tiles = []
    T = XL_TILES[k]
    for b in range(BLOCKS):
        blk = [xl_garbage(seed * 100 + b * 4 + i) for i in range(4)]
        stamps = torch.stack([xl_stamp(k, t, chunk_id) for t in range(T)])
        cov = torch.stack([xl_covered(k)] * T)
        vals = stamps[cov]
        stamps[cov] = vals[torch.randperm(vals.numel(), generator=gen)]
        for t in range(T):
            key = xl_random_keys(seed * 100 + b * 4 + t) | stamps[t]
            blk[t] = torch.where(xl_covered(k), key, blk[t])
        tiles += blk
    return tiles


def golden(
    t: list[torch.Tensor], k: int, base_of=lambda b, k: b * k, decode=xl_decode
) -> list[torch.Tensor]:
    out = [x.clone() for x in t]
    T = XL_TILES[k]
    cov = xl_covered(k)
    for b in range(BLOCKS):
        for tile in range(T):
            w = t[4 * b + tile]
            out[4 * b + tile] = torch.where(cov, w & 0xFFFF0000, w)
            idx = base_of(b, k) | decode(w & 0xFFFF, k)
            out[4 * b + T + tile] = torch.where(cov, idx, t[4 * b + T + tile])
    return out


def run(impl, k, seed=0, chunk_id=0):
    t = stimuli(k, seed, chunk_id)
    return t, run_xl_kernel(
        impl, t, {"STAGE": STAGE, "TOPK_K": k, "CHUNK_ID": 0}, blocks=BLOCKS
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("chunk_id", [0, 21])
def test_llk2_sfpu_topk_separate_indices(impl, k, chunk_id):
    t, res = run(impl, k, seed=k + chunk_id, chunk_id=chunk_id)
    assert_matches(xl_words(golden(t, k)), xl_words(res), U32, exact=True)
    equivalence(
        f"{OP}-k{k}-c{chunk_id}", impl, xl_words(res), U32, bitwise_expected=True
    )


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_separate_indices_negctl_chunk_base(impl):
    """Every chunk at base 0 (the base not advanced / not applied) as the golden must fail."""
    t, res = run(impl, 1024, seed=7)
    assert_negative_control(
        xl_words(golden(t, 1024, base_of=lambda b, k: 0)),
        xl_words(res),
        U32,
        exact=True,
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_separate_indices_negctl_raw_stamp(impl):
    """The raw column-major stamp (no decode) as the index golden must fail."""
    t, res = run(impl, 2048, seed=8)
    assert_negative_control(
        xl_words(golden(t, 2048, decode=lambda raw, k: raw & 0x7FF)),
        xl_words(res),
        U32,
        exact=True,
    )
