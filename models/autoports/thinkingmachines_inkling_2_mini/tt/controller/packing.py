# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A controller consumes the current block mix and a message from the previous pass."""

import torch

from ..packing import column_tiles

BRANCHES = ("attn", "k", "v", "mlp")


def controller_weights(w):
    """All down tiles, then interleaved forget/gain blocks. Per group 576 tiles."""
    batches = []
    for name in BRANCHES:
        prefix = f"controllers.{name}."
        down = column_tiles(w[prefix + "down_weight"]).reshape(2, 4, 36, 32, 32)
        # Interleave the two 32-column output tiles within each 1152-wide K shard.
        down = down.transpose(0, 1).reshape(288, 32, 32)
        up = torch.stack(
            [column_tiles(w[prefix + k + "_weight"]).view(24, 3, 64, 32) for k in ("forget", "gain")], dim=1
        )
        batches.append(torch.cat((down, up.reshape(288, 32, 32))))
    return torch.cat(batches).bfloat16()


def residual_params(ckpt, index, w):
    """Per-branch residual query, previous-pass query and post-gate norm gamma."""
    q = ckpt.tensor(f"attn_res.attn_queries.{index-1}").reshape(-1, 2304).expand(3, -1)
    mq = ckpt.tensor(f"attn_res.mlp_queries.{index}")
    a, m = ckpt.tensor("middle_cycle_cross_pass_queries").view(12, 2, 2304)[index - 6]
    k, v = ckpt.tensor("middle_cycle_cross_pass_kv_queries").view(12, 2, 2304)[index - 6]
    gamma = [w[f"{name}_input_norm.weight"] for name in "qkv"] if index % 6 == 5 else [w["attn_norm.weight"]] * 3
    return torch.stack([torch.stack(t) for t in zip((*q, mq), (a, k, v, m), (*gamma, w["mlp_norm.weight"]))]).reshape(
        12, 2304
    )
