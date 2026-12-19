# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One clean four-chip QuietBox 2 open/workload/close in a fresh process."""

import argparse
import json
import time
from pathlib import Path

import torch
import ttnn


def make_input(mesh, iteration):
    shape = (1, 1, 32, 128)
    golden = ((torch.arange(4096).reshape(shape) + iteration) % 97).to(torch.bfloat16)
    mapper = ttnn.ShardTensor2dMesh(mesh, dims=(3, None), mesh_shape=tuple(mesh.shape))
    local = ttnn.from_torch(golden, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
    return golden, local


def check_collective(mesh, iteration):
    golden, local = make_input(mesh, iteration)
    gathered = ttnn.all_gather(local, dim=3, cluster_axis=0)
    shards = ttnn.get_device_tensors(gathered)
    if len(shards) != 4 or not all(torch.equal(ttnn.to_torch(shard), golden) for shard in shards):
        raise AssertionError("Four-chip all-gather readback differs from the host input")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["collective", "idle", "mux-1d", "mux-2d", "queued"])
    parser.add_argument("result", type=Path)
    parser.add_argument("--soak-seconds", type=int, default=0)
    args = parser.parse_args()
    if ttnn.get_num_devices() != 4:
        raise RuntimeError("This QuietBox 2 probe requires four devices")
    config = ttnn.FabricConfig.FABRIC_1D_RING
    shape = ttnn.MeshShape(4, 1)
    if args.case == "mux-2d":
        config = ttnn.FabricConfig.FABRIC_2D
        shape = ttnn.MeshShape(2, 2)
    elif args.case == "mux-1d":
        config = ttnn.FabricConfig.FABRIC_1D
    mux = ttnn.FabricTensixConfig.MUX if args.case.startswith("mux-") else ttnn.FabricTensixConfig.DISABLED
    ttnn.set_fabric_config(config, fabric_tensix_config=mux)
    start = time.monotonic()
    mesh = ttnn.open_mesh_device(mesh_shape=shape, l1_small_size=32768)
    opened = time.monotonic()
    iterations = 0
    queued = []
    try:
        if args.case != "idle":
            while True:
                check_collective(mesh, iterations)
                iterations += 1
                if iterations % 10000 == 0:
                    print(f"{iterations} collectives verified", flush=True)
                if time.monotonic() - opened >= args.soak_seconds:
                    break
        if args.case == "queued":
            # Keep outputs alive across close. The normal command queue owns a finite batch.
            _, local = make_input(mesh, 1)
            for _ in range(128):
                queued.append(ttnn.all_gather(local, dim=3, cluster_axis=0))
    finally:
        closing = time.monotonic()
        ttnn.close_mesh_device(mesh)
    args.result.write_text(
        json.dumps(
            {
                "open_s": opened - start,
                "close_s": time.monotonic() - closing,
                "work_s": closing - opened,
                "collectives": iterations,
                "queued_before_close": len(queued),
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
