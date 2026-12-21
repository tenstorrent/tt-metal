# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Build the Flash MoE block's routed tensorbins offline on a mock Galaxy."""

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import TtRoutedExpert

from .identity import EXPERTS, HIDDEN, INNER, FlashCheckpoint, _generation
from .schedule import KV_HEAD

MESH = (8, 4)
LOCAL = EXPERTS // 32


class _Experts(Sequence):
    """Decode only the expert requested by the shared builder's per-slot gather."""

    def __init__(self, checkpoint, layer):
        self.checkpoint = checkpoint
        self.layer = layer

    def __len__(self):
        return EXPERTS

    def __getitem__(self, i):
        if not 0 <= i < EXPERTS:
            raise IndexError(i)
        prefix = f"layers.{self.layer}.ffn.experts.{i}."
        keys = [prefix + f"w{j}.weight" for j in (1, 2, 3)]
        tensors = self.checkpoint.load(*keys)
        gate, down, up = (tensors[k].bfloat16() for k in keys)
        if gate.shape != (INNER, HIDDEN) or up.shape != gate.shape or down.shape != (HIDDEN, INNER):
            raise ValueError(f"Invalid expert geometry for {prefix}")
        return {"gate_proj": gate, "up_proj": up, "down_proj": down}


def _record(source, root, layer):
    prefix = f"layer_{layer}.routed_expert"
    files = {}
    for slot in range(LOCAL):
        for proj in ("gate", "up", "down"):
            name = f"{prefix}.local_{slot}_{proj}_dtype_BFLOAT4_B_layout_TILE.tensorbin"
            files[name] = _generation(root / name)
    return dict(source=source, layer=layer, format="bfp4-b-8x4-sp0-v1", files=files)


def expert_cache(checkpoint: FlashCheckpoint, cache: Path, layer: int) -> Path:
    root = cache / f"routed_{layer:02d}"
    manifest = root / "manifest.json"
    if not manifest.is_file() or json.loads(manifest.read_text()) != _record(checkpoint.identity, root, layer):
        raise ValueError(f"Missing or incompatible Flash routed cache at {root}")
    return root


def pack_experts(checkpoint: FlashCheckpoint, cache: Path, layer: int, mesh):
    """Publish one complete layer atomically. Never reuse partial tensorbins."""
    if not 0 <= layer < KV_HEAD or tuple(mesh.shape) != MESH:
        raise ValueError("Expected a full Flash block on an 8 by 4 Galaxy")
    target = cache / f"routed_{layer:02d}"
    if target.exists():
        return expert_cache(checkpoint, cache, layer)
    source = checkpoint.identity
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache, prefix=target.name + ".") as tmp:
        root = Path(tmp)
        TtRoutedExpert.build_ttnn_cache(
            _Experts(checkpoint, layer), LOCAL, mesh, ttnn.bfloat4_b, root, f"layer_{layer}.routed_expert"
        )
        (root / "manifest.json").write_text(json.dumps(_record(source, root, layer), sort_keys=True))
        root.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("layers", type=int, nargs="+")
    args = parser.parse_args()
    if not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        parser.error("Set TT_METAL_MOCK_CLUSTER_DESC_PATH to blackhole_galaxy.yaml")
    checkpoint = FlashCheckpoint(args.checkpoint)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MESH))
    try:
        for layer in args.layers:
            print(pack_experts(checkpoint, args.cache, layer, mesh), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
