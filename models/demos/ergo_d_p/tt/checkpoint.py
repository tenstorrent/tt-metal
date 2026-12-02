# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo checkpoint reader: tensors by their checkpoint names, one decoder layer at a time.

The BF16 checkpoint is 2.2 TB, so only the layer being built is ever read. Names stay as the checkpoint
spells them (``attention.wqkv.weight``, ``feed_forward.up_proj``, ...) with the ``layers.{i}.`` prefix
stripped; the matmul weights of the experts and the shared expert are stored ``[in, out]``.
"""

import json
from pathlib import Path

import torch
from safetensors import safe_open


class ErgoCheckpoint:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.weight_map = json.loads((self.model_dir / "model.safetensors.index.json").read_text())["weight_map"]

    def tensors(self, names: list[str]) -> dict[str, torch.Tensor]:
        """Read the named tensors."""
        out = {}
        for file in sorted({self.weight_map[n] for n in names}):
            with safe_open(str(self.model_dir / file), framework="pt", device="cpu") as fh:
                for name in names:
                    if self.weight_map[name] == file:
                        out[name] = fh.get_tensor(name)
        return out

    def layer(self, layer_idx: int) -> dict[str, torch.Tensor]:
        """Every tensor of one decoder layer, keyed without the ``layers.{i}.`` prefix."""
        prefix = f"layers.{layer_idx}."
        names = [n for n in self.weight_map if n.startswith(prefix)]
        return {n[len(prefix) :]: t for n, t in self.tensors(names).items()}
