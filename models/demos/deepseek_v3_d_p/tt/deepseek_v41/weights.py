# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import json
from pathlib import Path

import torch
from safetensors import safe_open

CHECKPOINT_INDEX = "model.safetensors.index.json"


@functools.lru_cache(maxsize=4)
def _weight_map(checkpoint_dir: Path, generation: int) -> dict[str, str]:
    """The index's key-to-shard map; a layer load reads it once per expert batch."""
    with (checkpoint_dir / CHECKPOINT_INDEX).open(encoding="utf-8") as handle:
        return json.load(handle)["weight_map"]


def load_checkpoint_tensors(checkpoint_dir: Path, names: list[str]) -> dict[str, torch.Tensor]:
    """Read ``names`` from the shards the index puts each in, opening each shard once.

    The export is one shard per layer, so a layer's ~1150 expert matrices sit in a single file of
    tens of GiB. Grouping by shard is therefore not tidiness: opening one per tensor would open and
    parse that file once for every matrix in it.
    """
    weight_map = _weight_map(checkpoint_dir, (checkpoint_dir / CHECKPOINT_INDEX).stat().st_ctime_ns)
    missing = sorted(name for name in names if name not in weight_map)
    if missing:
        raise ValueError(f"{checkpoint_dir} index is missing {len(missing)} keys, first: {missing[:4]}")

    by_shard: dict[str, list[str]] = {}
    for name in names:
        by_shard.setdefault(weight_map[name], []).append(name)

    tensors: dict[str, torch.Tensor] = {}
    for shard, keys in by_shard.items():
        with safe_open(checkpoint_dir / shard, framework="pt", device="cpu") as handle:
            for key in keys:
                tensors[key] = handle.get_tensor(key)
    return tensors
