# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP4 projection layout. Each worker streams one column tile, K contiguous."""

import torch
from torch.nn import functional as F


def column_tiles(matrix):
    """[output, input] -> [output tile, input, 32]. Tile each output stripe independently."""
    n, k = matrix.shape
    if n % 32 or k % 32:
        raise ValueError(f"Non-tile dimensions {matrix.shape}")
    return matrix.reshape(n // 32, 32, k).transpose(1, 2).contiguous()


def projection(weights, rank):
    if rank not in range(4):
        raise ValueError(rank)

    def local(name):
        return weights["attn." + name].chunk(4, dim=0)[rank]

    def padded(x):
        return F.pad(x, (0, 0, 0, 32 - x.shape[0]))

    def taps(which):
        name = which + "_sconv.weight_proj"
        if "attn." + name in weights:
            return padded(local(name))
        return local("attn_sink_proj.weight").new_zeros((32, 2304))

    return column_tiles(
        torch.cat(
            [
                local("wq_du.weight"),
                local("gate_attn.weight"),
                local("wr_du.weight"),
                padded(local("attn_sink_proj.weight")),
                local("wk_dv.weight"),
                taps("k"),
                local("wv_dv.weight"),
                taps("v"),
            ]
        )
    )


def output(weights, rank):
    return column_tiles(weights["attn.wo_ud.weight"].chunk(4, dim=1)[rank])


def expert(weights, rank):
    """Keep paired gate/up in adjacent tiles and local down-projection channels in matching order."""
    w13 = weights["mlp.experts.w13_weight"].chunk(4, dim=1)[rank]
    down = weights["mlp.experts.w2_weight"].chunk(4, dim=2)[rank]
    n = w13.size(0)
    a = w13.view(n, 9, 32, 2, 2304).permute(0, 1, 3, 4, 2).contiguous()
    b = down.view(n, 72, 32, 288).transpose(-1, -2).contiguous()
    return a, b
