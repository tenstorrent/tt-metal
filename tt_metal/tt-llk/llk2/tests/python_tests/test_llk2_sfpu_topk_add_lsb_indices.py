# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-TOPK-ADD-LSB-INDICES (CONTRACT.md §OP-SFPU-TOPK-ADD-LSB-INDICES): llk::vec_topk_add_lsb_indices<{.topk_k =
K}>(keys, chunk_id) ORs the column-major index stamp into the low 16 bits of every fused [bf16 value | index] word of
the K-sequence's Dest tiles; chunk_id is llk::ct<V> (LLK1 topk_xl_add_lsb_indices<K, core_id>) or std::uint32_t
(LLK1 topk_xl_add_lsb_indices_rt<K>(idst, chunk_id)), < 32 either way.

LLK 1.0 usage reproduced (Qwen experimental topk_large_indices compute.cpp, 32-bit Dest, fp32_dest_acc_en): the
stamp right after the fused copy, before the XL local sort; K in {512, 1024, 2048}.

Golden (ckernel_sfpu_topk_xl.h:3020-3027, 3063-3140): word |= (chunk_id << 11) | (col * 64 + tile * 32 + row) for
(tile, row, col) in the sequence (K = 512: rows 0..15 of tile 0; 1024: tile 0; 2048: tiles 0, 1); every other
word unchanged. Bitwise (UInt32 transport), exact rule.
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
    xl_garbage,
    xl_random_keys,
    xl_stamp,
    xl_words,
)

OP = "OP-SFPU-TOPK-ADD-LSB-INDICES"
IMPLS = impl_params("vec", *HEADERS)
U32 = DataFormat.UInt32
STAGE_CT, STAGE_RT = 0, 1


def stimuli(seed: int, low_bits: bool) -> list[torch.Tensor]:
    """4 tiles of fused keys (low half 0, as the fused copy leaves it; low_bits: arbitrary low halves, so the OR is
    observable as an OR)."""
    t = [xl_random_keys(seed + i) for i in range(4)]
    if low_bits:
        t = [x | (xl_garbage(seed + 10 + i) & 0xFFFF) for i, x in enumerate(t)]
    return t


def golden(
    t: list[torch.Tensor], k: int, chunk_id: int, stamp=xl_stamp
) -> list[torch.Tensor]:
    out = [x.clone() for x in t]
    for tile in range(XL_TILES[k]):
        out[tile] = t[tile] | stamp(k, tile, chunk_id)
    return out


def run(impl, k, stage, chunk_id, seed=0, low_bits=False):
    t = stimuli(seed, low_bits)
    return t, run_xl_kernel(
        impl, t, {"STAGE": stage, "TOPK_K": k, "CHUNK_ID": chunk_id}
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("stage", [STAGE_CT, STAGE_RT], ids=["ct", "rt"])
@pytest.mark.parametrize("chunk_id", [0, 17, 31])
def test_llk2_sfpu_topk_add_lsb_indices(impl, k, stage, chunk_id):
    t, res = run(impl, k, stage, chunk_id, seed=chunk_id)
    assert_matches(xl_words(golden(t, k, chunk_id)), xl_words(res), U32, exact=True)
    equivalence(
        f"{OP}-k{k}-{stage}-c{chunk_id}",
        impl,
        xl_words(res),
        U32,
        bitwise_expected=True,
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("k", [1024, 2048])
def test_llk2_sfpu_topk_add_lsb_indices_or(impl, k):
    """Low halves already set: the stamp is ORed in, not stored."""
    t, res = run(impl, k, STAGE_RT, 9, seed=5, low_bits=True)
    assert_matches(xl_words(golden(t, k, 9)), xl_words(res), U32, exact=True)


# ---- negative controls -----------------------------------------------------------------------------------------


def _row_major_stamp(k, tile, chunk_id):
    r = torch.arange(32).unsqueeze(1)
    c = torch.arange(32).unsqueeze(0)
    s = (chunk_id << 11) | (tile * 1024 + r * 32 + c)
    return torch.where(r < (16 if k == 512 else 32), s, torch.zeros_like(s))


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_add_lsb_indices_negctl_row_major(impl):
    """The row-major numbering (tile * 1024 + row * 32 + col) as the golden must fail."""
    t, res = run(impl, 1024, STAGE_CT, 3, seed=3)
    assert_negative_control(
        xl_words(golden(t, 1024, 3, _row_major_stamp)), xl_words(res), U32, exact=True
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_add_lsb_indices_negctl_full_tile_512(impl):
    """K = 512 stamping the whole tile (rows 16..31 too) as the golden must fail."""
    t, res = run(impl, 512, STAGE_RT, 3, seed=3)
    assert_negative_control(
        xl_words(golden(t, 512, 3, lambda k, tile, c: xl_stamp(1024, tile, c))),
        xl_words(res),
        U32,
        exact=True,
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_topk_add_lsb_indices_negctl_chunk_id(impl):
    """The rt chunk id ignored (stamp with id 0) as the golden must fail."""
    t, res = run(impl, 2048, STAGE_RT, 17, seed=17)
    assert_negative_control(
        xl_words(golden(t, 2048, 0)), xl_words(res), U32, exact=True
    )
