# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding


class TtV41Embedding(LightweightModule):
    """Initialize Flash layer zero from a caller-placed token embedding."""

    def __init__(self, embedding: TtParallelEmbedding, local_tokens: int) -> None:
        if local_tokens <= 0 or local_tokens % ttnn.TILE_SIZE:
            raise ValueError("Expected a positive tile-aligned local token count")
        self.embedding = embedding
        # No preceding FFN at layer zero. Its attention reads only stream zero.
        pre = torch.zeros(1, 1, local_tokens, 4, dtype=torch.float32)
        pre[..., 0] = 1
        self._pre = ttnn.from_torch(pre, device=embedding.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

    def forward(self, token_ids: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Return FP32 [1,1,T,4*H] streams and borrowed read-only [1,1,T,4] pre for forward_with_pre."""
        if tuple(token_ids.shape) != (1, 1, self._pre.shape[-2]) or token_ids.dtype != ttnn.uint32:
            raise ValueError("Expected uint32 token IDs [1,1,local_tokens]")
        embedded = ttnn.unsqueeze_to_4D(self.embedding(token_ids))
        return mhc_expand(ttnn.typecast(embedded, ttnn.float32), self._pre.shape[-1]), self._pre
