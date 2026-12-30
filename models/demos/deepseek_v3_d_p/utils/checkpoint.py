# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Selective CPU reads from an indexed safetensors checkpoint."""

from __future__ import annotations

import functools
import json
from collections.abc import KeysView
from pathlib import Path

import torch
from safetensors import safe_open

CHECKPOINT_INDEX = "model.safetensors.index.json"


@functools.lru_cache(maxsize=4)
def _read_index(path: Path, generation: tuple[int, int, int, int]) -> dict[str, str]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["weight_map"]


def _weight_map(checkpoint_dir: Path) -> dict[str, str]:
    # Reuse the index across expert batches. Detect in-place edits and atomic
    # replacement even when the replacement preserves the modification time.
    path = Path(checkpoint_dir) / CHECKPOINT_INDEX
    stat = path.stat()
    # Two quick writes can share a ctime even when the second adds quantization scales.
    return _read_index(path, (stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_size))


def checkpoint_keys(checkpoint_dir: Path) -> KeysView[str]:
    """Expose available names without giving callers the cached mapping."""
    return _weight_map(checkpoint_dir).keys()


def load_tensors(checkpoint_dir: Path, names: dict[str, str]) -> dict[str, torch.Tensor]:
    """Read {alias: full checkpoint key}, opening each requested shard once."""
    checkpoint_dir = Path(checkpoint_dir)
    weight_map = _weight_map(checkpoint_dir)
    missing = sorted(key for key in names.values() if key not in weight_map)
    if missing:
        raise ValueError(f"{checkpoint_dir} index is missing {len(missing)} weights, e.g. {missing[:3]}")

    by_shard: dict[str, list[tuple[str, str]]] = {}
    for alias, key in names.items():
        by_shard.setdefault(weight_map[key], []).append((alias, key))

    tensors: dict[str, torch.Tensor] = {}
    for shard, entries in by_shard.items():
        with safe_open(checkpoint_dir / shard, framework="pt", device="cpu") as handle:
            for alias, key in entries:
                tensors[alias] = handle.get_tensor(key)
    return tensors
