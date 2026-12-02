# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``PagedSparseSdpa``: tt-metal's ``sparse_sdpa`` (the sparse DSA prefill attention) with the K rows read straight out
of the paged bf16 TILE latent cache instead of a whole-prefix ROW_MAJOR copy: ``ttnn.transformer.sparse_sdpa`` with
``paged_kv`` (contract in README.md). One program per (H, S, TOPK, k_dim, v_dim, blocks_per_seq, scale); the user's
slot (``slot_block0``) and the tensor addresses are runtime values, so every DSA layer and every user share it.
"""

from __future__ import annotations

import ttnn

TILE = 32
SENTINEL = 0xFFFFFFFF


class PagedSparseSdpa:
    """``op(q, cache, indices, slot_block0=, blocks_per_seq=, v_dim=, scale=)`` -> ``out`` [1,H,S,v_dim] bf16 ROW_MAJOR.

    ``q`` [1,H,S,K_DIM] bf16 ROW_MAJOR (H a multiple of 32), ``cache`` [max_blocks,1,32,K_DIM] bf16 TILE, ``indices``
    [1,1,S,TOPK] uint32 ROW_MAJOR (4-token pools at 4-aligned row positions, the tail pool's ids, sentinels).
    ``slot_block0``: the user's first physical block in ``cache`` (identity page table); ``blocks_per_seq``: the
    user's block count (ids outside it read as zero rows). ``k_chunk_size`` and ``pool`` as the DSA path uses them."""

    def __init__(self, device, *, k_chunk_size: int = 128, pool: int = 4):
        self.device = device
        self.k_chunk = int(k_chunk_size)
        self.pool = int(pool)
        if self.k_chunk % TILE:
            raise ValueError(f"k_chunk_size {self.k_chunk} must be a multiple of {TILE}")
        if 16 % self.pool:
            raise ValueError(f"pool {self.pool} must divide a 16-row tile face")

    @staticmethod
    def check_indices(indices_host) -> None:
        """The index-row contract the paged gather relies on (host tensor [.., S, TOPK] of int64 / uint32): below the
        first sentinel every 4-aligned position starts a run of consecutive ids whose first id is 4-aligned (the
        indexer's pool expansion), and the sentinels are a contiguous tail."""
        import torch

        rows = indices_host.reshape(-1, indices_host.shape[-1]).to(torch.int64)
        for row in rows:
            sent = (row == SENTINEL).nonzero().flatten()
            nv = int(sent[0]) if len(sent) else row.numel()
            if len(sent) and not bool((row[nv:] == SENTINEL).all()):
                raise ValueError("sentinels must be a contiguous tail")
            valid = row[:nv]
            for g0 in range(0, nv, 4):
                run = valid[g0 : g0 + 4]
                if int(run[0]) % 4:
                    raise ValueError(f"row position {g0}: id {int(run[0])} is not pool-aligned")
                if not bool((run == run[0] + torch.arange(len(run))).all()):
                    raise ValueError(f"row position {g0}: ids {run.tolist()} are not one pool's consecutive tokens")

    def __call__(
        self,
        q: ttnn.Tensor,
        cache: ttnn.Tensor,
        indices: ttnn.Tensor,
        *,
        slot_block0: int,
        blocks_per_seq: int,
        v_dim: int,
        scale: float,
    ) -> ttnn.Tensor:
        return ttnn.transformer.sparse_sdpa(
            q,
            cache,
            indices,
            v_dim=v_dim,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=scale,
            k_chunk_size=self.k_chunk,
            paged_kv=ttnn.transformer.SparsePagedKV(
                slot_block0=int(slot_block0), blocks_per_seq=int(blocks_per_seq), pool=self.pool
            ),
        )
