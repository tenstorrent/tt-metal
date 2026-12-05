# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo RoPE for the sliding-window layers: interleaved pairs, theta 1e6, angles in fp64.

HF Ergo rotates adjacent pairs ``(x0, x1), (x2, x3), ...`` with ``cos/sin`` repeated per pair, which is the
convention ``rotary_embedding_indexed`` and its transformation matrix implement, so the checkpoint's q/k
projections need no permutation. Angles are formed in fp64 from the fp32 inverse frequencies, as HF does,
because fp32 angles lose their phase at long positions. Global layers use no position embedding.
"""

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.utils import block_cyclic_reorder


def ergo_cos_sin(head_dim: int, seq_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved ``[c0, c0, c1, c1, ...]`` cos/sin ``[seq_len, head_dim]`` in fp32."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
    freqs = torch.arange(seq_len, dtype=torch.float64)[:, None] * inv_freq.double()
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    return emb.cos().float(), emb.sin().float()


def build_indexed_rope(mesh_device, *, head_dim, theta, max_seq_len, chunk_size, sp_axis=0):
    """Whole-cache cos/sin, block-cyclic over ``chunk_size`` and sharded on the SP axis, built once.

    ``rotary_embedding_indexed`` picks each chunk's rows on device from the cached prefix length, the same
    block-cyclic math the KV-cache writer uses.
    """
    sp = mesh_device.shape[sp_axis]
    assert chunk_size % (ttnn.TILE_SIZE * sp) == 0, f"chunk_size {chunk_size} must be a multiple of {32 * sp}"
    assert max_seq_len % chunk_size == 0, f"max_seq_len {max_seq_len} must be a multiple of chunk_size {chunk_size}"
    cos, sin = ergo_cos_sin(head_dim, max_seq_len, theta)
    dims = [None, None]
    dims[sp_axis] = 2
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=tuple(dims))
    return [
        ttnn.from_torch(
            block_cyclic_reorder(t[None, None], chunk_size // sp, sp, seq_dim=2),
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )
        for t in (cos, sin)
    ]
