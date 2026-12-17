# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prefill KV cache -> the layout Ergo decode reads.

Prefill keeps one kv head per TP column and the sequence block-cyclic over the SP rows
(``blockcyclic_positions`` is the inverse). Ergo decode (tt-blaze ``blaze_models/ergo/attention.py``) keeps,
per layer, K and V as ``[1, 8 kv heads, cache_len, 128]`` bfloat8_b tiles, one kv head per chip of its 4x2 mesh,
height-sharded over ``DECODE_BANKS`` DRAM banks with 128-token chunks dealt round-robin: logical chunk ``c``
sits in bank ``c % banks`` at slot ``c // banks``. K is stored after k_norm and RoPE (none on global layers).
"""

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions

DECODE_BANKS = 8
DECODE_CHUNK = 128


def read_layer_kv(mesh_device, kv_cache, slot, layer, n_tokens, chunk_size) -> tuple[torch.Tensor, torch.Tensor]:
    """One layer's K and V ``[kv_heads, n_tokens, head_dim]`` in token order, read from the prefill cache."""
    rows, cols = tuple(mesh_device.shape)
    cache_k, cache_v, batch_idx, capacity, bounded = kv_cache.layer_view(slot, layer)
    assert not bounded, "bounded sliding caches are not exported"
    positions = blockcyclic_positions(rows, chunk_size, capacity)
    keep = torch.nonzero(positions < n_tokens, as_tuple=True)[0]
    keep = keep[torch.argsort(positions[keep])]

    def gather(cache):
        shards = ttnn.get_device_tensors(cache)
        heads = [
            torch.cat([ttnn.to_torch(shards[r * cols + c])[batch_idx, 0].float() for r in range(rows)])[keep]
            for c in range(cols)
        ]
        return torch.stack(heads)

    return gather(cache_k), gather(cache_v)


def _bank_chunk_perm(cache_len: int) -> torch.Tensor:
    chunks = cache_len // DECODE_CHUNK
    per_bank = chunks // DECODE_BANKS
    return torch.tensor([(c % DECODE_BANKS) * per_bank + c // DECODE_BANKS for c in range(chunks)])


def to_decode_order(cache: torch.Tensor) -> torch.Tensor:
    """Token-ordered ``[..., cache_len, d]`` -> decode's bank-interleaved row order."""
    *lead, seq, dim = cache.shape
    chunked = cache.reshape(*lead, seq // DECODE_CHUNK, DECODE_CHUNK, dim)
    physical = torch.empty_like(chunked)
    physical[..., _bank_chunk_perm(seq), :, :] = chunked
    return physical.reshape(cache.shape)


def from_decode_order(cache: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`to_decode_order`."""
    *lead, seq, dim = cache.shape
    chunked = cache.reshape(*lead, seq // DECODE_CHUNK, DECODE_CHUNK, dim)
    return chunked[..., _bank_chunk_perm(seq), :, :].reshape(cache.shape)


def decode_cache_tensor(kv: torch.Tensor, cache_len: int) -> ttnn.Tensor:
    """Host bfloat8_b tiles of one layer's K or V ``[kv_heads, n_tokens, d]`` in decode's row order."""
    heads, n_tokens, dim = kv.shape
    assert cache_len % (DECODE_CHUNK * DECODE_BANKS) == 0 and n_tokens <= cache_len
    full = torch.zeros(1, heads, cache_len, dim)
    full[0, :, :n_tokens] = kv
    return ttnn.from_torch(to_decode_order(full).to(torch.bfloat16), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
