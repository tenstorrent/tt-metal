# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Verify the Flash SC1 cache selected by the runner, and optionally prepare its Engram tables."""

import argparse
from pathlib import Path

from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import KV_HEAD
from models.demos.deepseek_v3_d_p.tt.runners.adapters.deepseek_v41_flash import FlashAdapter

from .engram_cache import engram_artifact, prepare
from .expert_cache import MESH, expert_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pack", type=int, nargs="*", metavar="LAYER", help="build selected layers (default all)")
    mode.add_argument("--adopt", type=Path, metavar="FROM", help="sample and link trusted Engram files")
    args = parser.parse_args()
    build = args.pack is not None or args.adopt is not None
    layers = sorted(set(args.pack)) if args.pack else range(KV_HEAD)
    if any(not 0 <= layer < KV_HEAD for layer in layers):
        parser.error(f"Expected layer IDs in [0, {KV_HEAD})")

    adapter = FlashAdapter()
    checkpoint = adapter.load_hf_config()
    cache = adapter.weight_cache_path(MESH)
    if args.adopt is not None:
        cache.mkdir(parents=True, exist_ok=True)
    size = 0
    for layer in layers:
        if checkpoint.roles[layer].engram:
            if build:
                prepare(checkpoint, cache, layer, adopt=args.adopt)
            size += engram_artifact(checkpoint, cache, layer).verify().stat().st_size
        size += sum(path.stat().st_size for path in expert_cache(checkpoint, cache, layer))
    print(f"Verified Flash cache at {cache}, layers={len(layers)}, {size} packed bytes", flush=True)


if __name__ == "__main__":
    main()
