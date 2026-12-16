# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule


def routing_counts(expert_ids: torch.Tensor) -> torch.Tensor:
    """Count rows for all 384 experts, including idle experts in skew statistics."""
    if (
        expert_ids.ndim != 2
        or not expert_ids.shape[0]
        or expert_ids.shape[1] != 6
        or expert_ids.dtype not in (torch.int32, torch.int64, torch.uint32, torch.uint16)
        or expert_ids.device.type != "cpu"
    ):
        raise ValueError("Expected host integer expert IDs [tokens, 6]")
    ids = expert_ids.long().sort(dim=1).values
    if ids.min() < 0 or ids.max() >= 384 or (ids[:, 1:] == ids[:, :-1]).any():
        raise ValueError("Expected six distinct experts in [0, 384) per token")
    return torch.bincount(ids.flatten(), minlength=384)


class TtV41Combine(LightweightModule):
    """Local MoE reduction for one supplied routing, independent of router rank order."""

    def __init__(self, device: ttnn.MeshDevice, expert_ids: torch.Tensor) -> None:
        counts = routing_counts(expert_ids)
        self.rows = {e: n for e, n in enumerate(counts.tolist()) if n}
        self.tokens = expert_ids.shape[0]
        # Stable sort gives the concatenation order (expert, then token).
        # Invert it to gather one row per token at each ascending expert rank.
        ids = expert_ids.long().sort(dim=1).values
        positions = ids.flatten().argsort(stable=True).argsort().reshape_as(ids)
        self.indices = [
            ttnn.from_torch(column[None].contiguous(), dtype=ttnn.uint32, device=device) for column in positions.T
        ]

    def forward(self, routed: dict[int, ttnn.Tensor], shared: ttnn.Tensor) -> ttnn.Tensor:
        """Sum preweighted w2 outputs in FP32, then shared, returning BF16 [T,H].

        Supply tiled BF16 shared [T,H] and one [count,H] per active expert,
        in ascending token order. T and counts may be one or uneven. H is tile aligned.
        """
        if (
            len(shared.shape) != 2
            or shared.shape[0] != self.tokens
            or not shared.shape[1]
            or shared.shape[1] % ttnn.TILE_SIZE
            or shared.dtype != ttnn.bfloat16
            or shared.layout != ttnn.TILE_LAYOUT
        ):
            raise ValueError("Expected tiled BF16 shared outputs [tokens, hidden]")
        if routed.keys() != self.rows.keys():
            raise ValueError("Expected outputs for exactly the selected experts")
        hidden = shared.shape[1]
        parts = []
        for e, count in self.rows.items():
            x = routed[e]
            if tuple(x.shape) != (count, hidden) or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
                raise ValueError(f"Expected tiled BF16 expert {e} outputs [{count}, {hidden}]")
            parts.append(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT))
        table = ttnn.concat(parts, dim=0)
        total = None
        for indices in self.indices:
            rows = ttnn.embedding(indices, table, layout=ttnn.ROW_MAJOR_LAYOUT)
            rows = ttnn.to_layout(ttnn.reshape(rows, (self.tokens, hidden)), ttnn.TILE_LAYOUT)
            term = ttnn.typecast(rows, ttnn.float32)
            total = term if total is None else ttnn.add(total, term)
        return ttnn.typecast(ttnn.add(total, ttnn.typecast(shared, ttnn.float32)), ttnn.bfloat16)
