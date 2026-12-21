# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash SC1 checkpoint and immutable packed artifact identities."""

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from math import prod
from pathlib import Path

import torch
from safetensors import safe_open

from models.demos.deepseek_v3_d_p.reference.deepseek_v41_config import FlashConfig

from .checkpoint import PrefillCheckpoint
from .schedule import ENGRAM_LAYERS, INDEX_ALIASES, KV_HEAD, PAIR_LAYERS

EXPERTS = FlashConfig.NUM_ROUTED_EXPERTS
HIDDEN = FlashConfig.EMB_SIZE
INNER = FlashConfig.MOE_INTERMEDIATE_SIZE
REVISION = "5254448103b6254fc646dacbca1cbbf20e9216c1"
# Small content sentinels from the calibration checkpoint. These distinguish
# the known revision collision, but do not authenticate the complete model.
_SENTINELS = {
    "layers.1.hc_attn_scale": "c64ba77478e3624fe91a69b078839ff2accb8e6b4abb2e843b82a8857a8f8ae9",
    "layers.0.ffn.experts.0.w1.weight": "84c55fa21fcbf91d97372c49ab1556220d50fd613219b9fe975da493e071d9a4",
}


def check_revision(root: Path) -> None:
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    for name, digest in _SENTINELS.items():
        with safe_open(root / index[name], framework="pt") as shard:
            data = shard.get_tensor(name).view(torch.uint8).contiguous().numpy()
            actual = hashlib.sha256(data).hexdigest()
            if actual != digest:
                raise ValueError(f"{name} differs from the Flash reference at {REVISION}, got SHA-256 {actual}")


def _generation(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size]


class FlashCheckpoint(PrefillCheckpoint):
    """One SC1 graph shared by runner, checkpoint reader and cache preparation."""

    def __init__(self, root: Path):
        super().__init__(root)
        if (
            tuple(self.text["kv_source_layer_ids"]) != (*PAIR_LAYERS, KV_HEAD)
            or tuple(self.text["index_source_layer_ids"]) != (*PAIR_LAYERS, KV_HEAD, *INDEX_ALIASES)
            or tuple(self.text["engram_layer_ids"]) != ENGRAM_LAYERS
        ):
            raise ValueError("Unexpected Flash KV or Engram layer schedule")
        self.hidden_size = self.text["hidden_size"]
        if (self.hidden_size, self.text["moe_intermediate_size"], self.text["n_routed_experts"]) != (
            HIDDEN,
            INNER,
            EXPERTS,
        ):
            raise ValueError("Unexpected Flash expert dimensions")

    def verify_revision(self) -> None:
        check_revision(self.root)

    @cached_property
    def identity(self) -> dict:
        # A checkpoint is immutable for the lifetime of a runner or pack job.
        # The revision identifies the reference. Local generation checks also
        # catch partial shard replacements between runs under the same path.
        self.verify_revision()
        index = (self.root / "model.safetensors.index.json").read_bytes()
        mapping = json.loads(index)["weight_map"]
        files = {name: _generation(self.root / name) for name in sorted({mapping[k] for k in self.names})}
        return {
            "revision": REVISION,
            "config": hashlib.sha256(json.dumps(self.text, sort_keys=True).encode()).hexdigest(),
            "index": hashlib.sha256(index).hexdigest(),
            "shards": hashlib.sha256(json.dumps(files).encode()).hexdigest(),
        }


@dataclass(frozen=True)
class PackedArtifact:
    """Keep manifests next to immutable files. Re-adopt after copying to another filesystem."""

    path: Path
    source: dict
    layer: int
    format: str
    shape: tuple[int, ...]
    itemsize: int

    @property
    def manifest(self) -> Path:
        return self.path.with_name(self.path.name + ".json")

    def _record(self) -> dict:
        generation = _generation(self.path)
        if generation[-1] != prod(self.shape) * self.itemsize:
            raise ValueError(f"Invalid packed length for {self.path}")
        return dict(
            source=self.source,
            layer=self.layer,
            format=self.format,
            shape=list(self.shape),
            itemsize=self.itemsize,
            generation=generation,
        )

    def publish(self) -> None:
        tmp = self.manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._record(), sort_keys=True))
        tmp.replace(self.manifest)

    def verify(self) -> Path:
        if not self.manifest.is_file() or json.loads(self.manifest.read_text()) != self._record():
            raise ValueError(f"Missing or incompatible Flash cache manifest for {self.path}")
        return self.path
