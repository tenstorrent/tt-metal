# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device): image tokens in the engram hash. Every implementation (reference, numba, C++) gives them no table
row, stops the look-back at them, and turns a missing row into zero bytes; the rule is the checkpoint's own
inference/engram.py NgramHashState with token_mask False on the image span."""

import numpy as np
import pytest
import torch

from models.demos.deepseek_v41_flash_d_p.reference.ngram import DEAD, IMAGE_TOKEN_ID, NO_ROW, EngramHasher
from models.demos.deepseek_v41_flash_d_p.tt import engram_bfp8 as nb
from models.demos.deepseek_v41_flash_d_p.tt import engram_host_cpp as cpp

VOCAB, HEADS, N = 129_280, 8, 4


def _hasher() -> EngramHasher:
    g = torch.Generator().manual_seed(0)
    token_map = torch.randint(0, 100_000, (VOCAB,), generator=g)
    token_map[IMAGE_TOKEN_ID] = DEAD
    return EngramHasher(
        layer_ids=(1, 14),
        max_ngram_size=N,
        n_heads=HEADS,
        token_map=token_map,
        pad_id=2,
        multipliers=torch.randint(1, 2**61, (2, N), generator=g) * 2 + 1,
        primes=torch.randint(1_000, 4_000, (2, N - 1, HEADS), generator=g),
        offsets=torch.randint(0, 10_000, (2, (N - 1) * HEADS), generator=g),
    )


def _official(hs, ids, li):
    """NgramHashState.forward for one sequence from position 0, its token_mask False at image tokens."""
    mask = ids != IMAGE_TOKEN_ID
    cache = torch.where(mask, hs.token_map[ids], -1)
    pos = torch.arange(ids.numel())
    toks, blocked = [], torch.zeros_like(pos, dtype=torch.bool)
    for shift in range(N):
        src = cache[(pos - shift).clamp_min(0)]
        blocked = blocked | (pos < shift) | (src == -1)
        toks.append(torch.where(blocked, hs.pad_id, src))
    prods = torch.stack(toks, -1) * hs.multipliers[li]
    rolling, out = prods[:, 0], []
    for i in range(1, N):
        rolling = torch.bitwise_xor(rolling, prods[:, i])
        out.append(rolling.unsqueeze(-1) % hs.primes[li, i - 1])
    return torch.cat(out, -1) + hs.offsets[li], mask


def _prompt(n: int, spans) -> torch.Tensor:
    ids = torch.randint(0, 129_000, (n,), generator=torch.Generator().manual_seed(n))
    for a, b in spans:
        ids[a:b] = IMAGE_TOKEN_ID
    return ids


SPANS = [[(0, 5)], [(7, 8)], [(60, 200)], [(100, 140), (141, 180)], [(290, 300)], [(0, 300)]]


@pytest.mark.parametrize("spans", SPANS)
@pytest.mark.parametrize("cut", [300, 64, 128, 141, 142])
def test_hash_follows_the_official_mask(spans, cut):
    hs = _hasher()
    ids = _prompt(300, spans)
    for li, layer in enumerate(hs.layer_ids):
        want, mask = _official(hs, ids, li)
        for impl in (
            hs.hashes,
            lambda i, la, t: nb.ngram_hashes(hs, i, la, t, 4),
            lambda i, la, t: cpp.ngram_hashes(hs, i, la, t, 4),
        ):
            tail, got = hs.new_tail(), []
            for part in (ids[:cut], ids[cut:]):  # (the tail carries the image token over a chunk boundary)
                if part.numel():
                    rows, tail = impl(part, layer, tail)
                    got.append(rows)
            got = torch.cat(got)
            assert torch.equal(got[mask], want[mask])
            assert bool((got[~mask] == NO_ROW).all())


def test_a_missing_row_is_zero_bytes():
    hs = _hasher()
    ids = _prompt(256, [(30, 97)])
    packed = np.random.default_rng(1).integers(1, 255, (16_384, 272), dtype=np.uint8)
    q, slots = 64, (N - 1) * HEADS
    nbytes = q * slots * 256 * 17 // 16
    rows, _ = hs.hashes(ids, 1, hs.new_tail())
    got = {}
    for name, impl in (("numba", nb), ("cpp", cpp)):
        outs = tuple(np.full(nbytes, 0xAB, dtype=np.uint8) for _ in range(4))
        impl.tile_rows_chips(packed, rows, 256, outs, q, 4)
        got[name] = np.stack(outs)
    assert np.array_equal(got["numba"], got["cpp"])
    fused = tuple(np.full(nbytes, 0xAB, dtype=np.uint8) for _ in range(4))
    cpp.hash_tile_chips(hs, ids, 1, hs.new_tail(), packed, fused, q, 4)
    assert np.array_equal(np.stack(fused), got["cpp"])
    # tile [64 exponents | 4 faces of 16 x 16 magnitudes]: row r of a tile is face 2 (r // 16) and the next
    tiles = got["cpp"].reshape(4, q // 32, -1, 1088)
    for t in range(256):
        chip, tr, r = t // q, t % q // 32, t % 32
        mags = tiles[chip, tr, :, 64:].reshape(-1, 4, 16, 16)[:, 2 * (r // 16) : 2 * (r // 16) + 2, r % 16]
        assert bool(mags.any()) != (30 <= t < 97), t
