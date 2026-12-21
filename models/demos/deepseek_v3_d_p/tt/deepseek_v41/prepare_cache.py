# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Verify the Flash SC1 cache selected by the runner, or build it on a mock Galaxy."""

import argparse
import os
from pathlib import Path

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import KV_HEAD
from models.demos.deepseek_v3_d_p.tt.runners.adapters.deepseek_v41_flash import FlashAdapter

from .engram_cache import engram_artifact, prepare
from .expert_cache import MESH, expert_cache, pack_experts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pack", type=int, nargs="*", metavar="LAYER", help="build selected layers (default all)")
    mode.add_argument("--adopt", type=Path, metavar="FROM", help="sample and link trusted Engram files, build experts")
    args = parser.parse_args()
    build = args.pack is not None or args.adopt is not None
    if build and not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        parser.error("Set TT_METAL_MOCK_CLUSTER_DESC_PATH to blackhole_galaxy.yaml")
    layers = sorted(set(args.pack)) if args.pack else range(KV_HEAD)
    if any(not 0 <= layer < KV_HEAD for layer in layers):
        parser.error(f"Expected layer IDs in [0, {KV_HEAD})")

    adapter = FlashAdapter()
    checkpoint = adapter.load_hf_config()
    cache = adapter.weight_cache_path(MESH)
    if args.adopt is not None:
        cache.mkdir(parents=True, exist_ok=False)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MESH)) if build else None
    size = 0
    try:
        for layer in layers:
            if checkpoint.roles[layer].engram:
                if build:
                    prepare(checkpoint, cache, layer, adopt=args.adopt)
                size += engram_artifact(checkpoint, cache, layer).verify().stat().st_size
            if build:
                pack_experts(checkpoint, cache, layer, mesh)
            root = expert_cache(checkpoint, cache, layer)
            size += sum(path.stat().st_size for path in root.glob("*.tensorbin"))
    finally:
        if mesh is not None:
            ttnn.close_mesh_device(mesh)
    print(f"Verified Flash cache at {cache}, layers={len(layers)}, {size} packed bytes", flush=True)


if __name__ == "__main__":
    main()
