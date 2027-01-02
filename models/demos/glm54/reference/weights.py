# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Read GLM-5.4 BF16 tensors from the published safetensors files."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator, Mapping
from functools import cached_property
from pathlib import Path

import torch
from safetensors import safe_open

from models.demos.glm54.reference.checkpoint_layout import PREFIX, text_tensors
from models.demos.glm54.tt.config import GLM54Config


class Checkpoint:
    """A GLM-5.4-BF16 folder. Files that are not there yet matter only for the tensors that need them."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.cfg = GLM54Config.from_hf(self.path)

    @cached_property
    def _files(self) -> dict[str, str]:
        return json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]

    @cached_property
    def _shapes(self) -> dict[str, tuple[int, ...]]:
        return dict(text_tensors(self.cfg))

    def missing_files(self, names: list[str]) -> set[str]:
        return {f for f in {self._files[n] for n in names} if not (self.path / f).exists()}

    def layer_names(self, layer: int) -> list[str]:
        prefix = f"{PREFIX}layers.{layer}."
        return [n for n in self._shapes if n.startswith(prefix)]

    def read(self, names: list[str]) -> dict[str, torch.Tensor]:
        """The tensors by full name. Raises if a shape differs from the config's."""
        by_file = defaultdict(list)
        for name in names:
            by_file[self._files[name]].append(name)
        out = {}
        for file, in_file in by_file.items():
            with safe_open(self.path / file, framework="pt") as f:
                out |= {name: f.get_tensor(name) for name in in_file}
        for name, tensor in out.items():
            if tuple(tensor.shape) != self._shapes[name]:
                raise ValueError(f"{name}: {tuple(tensor.shape)} in the file, {self._shapes[name]} from the config")
        return out

    def layer(self, layer: int) -> dict[str, torch.Tensor]:
        """The layer's tensors without the ``model.language_model.layers.N.`` prefix."""
        prefix = f"{PREFIX}layers.{layer}."
        return {n.removeprefix(prefix): t for n, t in self.read(self.layer_names(layer)).items()}

    def lazy_layer(self, layer: int) -> "LazyLayer":
        """As ``layer``, but each tensor is read when it is asked for."""
        return LazyLayer(self, layer)

    def gate(self, cycle: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(weight [1, hidden], bias [1]) of the damp gate that closes ``cycle``."""
        names = [f"loop_region_gate_1_{cycle}.{part}" for part in ("weight", "bias")]
        tensors = self.read(names)
        return tensors[names[0]], tensors[names[1]]


class LazyLayer(Mapping):
    """The tensors of one layer by short name, read from the files on access."""

    def __init__(self, checkpoint: Checkpoint, layer: int):
        self.checkpoint, self.prefix = checkpoint, f"{PREFIX}layers.{layer}."
        self.names = [name.removeprefix(self.prefix) for name in checkpoint.layer_names(layer)]

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.checkpoint.read([self.prefix + name])[self.prefix + name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)
