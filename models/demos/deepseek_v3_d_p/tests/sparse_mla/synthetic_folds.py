# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""A folds file (utils/kv_folds.py) for random indexer weights, whose keys the folds fitted to a checkpoint do not suit.

The fold drops one NoPE key dimension, whose share of the scores is lost.
"""

from pathlib import Path

import torch
from safetensors.torch import save_file

from models.demos.deepseek_v3_d_p.utils.kv_folds import INDEX_KEY_DIM, INDEX_ROPE_DIM, spreading_matrix

DROPPED_KEY_DIM = 100


def save_synthetic_folds(path: Path, key_bias: torch.Tensor, layer: int, seed: int = 0) -> None:
    """Write ``layer``'s IndexerKeyFold for keys whose norm has the bias ``key_bias`` [128]."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.arange(INDEX_KEY_DIM)
    order[[DROPPED_KEY_DIM, -1]] = order[[-1, DROPPED_KEY_DIM]]
    # RoPE's dimensions have no mean.
    offset = key_bias.float().clone()
    offset[:INDEX_ROPE_DIM] = 0
    whitening = torch.eye(INDEX_KEY_DIM, dtype=torch.float64)
    nope = slice(INDEX_ROPE_DIM, INDEX_KEY_DIM - 1)
    size = INDEX_KEY_DIM - 1 - INDEX_ROPE_DIM
    whitening[nope, nope] = torch.linalg.qr(torch.randn(size, size, generator=generator, dtype=torch.float64))[0]
    query_map = torch.linalg.inv(whitening).T @ torch.eye(INDEX_KEY_DIM, dtype=torch.float64)[order]
    query_map[-1] = offset
    fold = {
        "order": order,
        "offset": offset,
        "key_matrix": (spreading_matrix() @ whitening).float(),
        "query_map": query_map.float(),
    }
    save_file({f"layers.{layer}.key_{name}": value.contiguous() for name, value in fold.items()}, path)
