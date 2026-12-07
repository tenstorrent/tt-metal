# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Canary of a claimed 1 x 4 mesh (F3 window), its OWN process after every launch: opens the (1, 4) mesh, round-trips a replicated DRAM tensor to every device and runs one
stock ``ttnn.add``; prints ``CANARY OK`` / ``CANARY FAIL``.  ``chips.sh run b2-moeblock -- timeout -s TERM 120 python canary_mesh.py``."""

import sys

import torch

import ttnn


def main() -> int:
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
    try:
        x = (torch.arange(32 * 64) % 64).reshape(1, 1, 32, 64).float()
        t = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )
        ok_rt = all(bool((ttnn.to_torch(d).float() == x).all()) for d in ttnn.get_device_tensors(t))
        y = ttnn.add(t, t)
        ok_add = all(bool((ttnn.to_torch(d).float() == 2 * x).all()) for d in ttnn.get_device_tensors(y))
        print(f"canary devices={mesh.get_num_devices()} round_trip={ok_rt} add={ok_add}", flush=True)
        return 0 if ok_rt and ok_add and mesh.get_num_devices() == 4 else 1
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    rc = main()
    print("CANARY OK" if rc == 0 else "CANARY FAIL", flush=True)
    sys.exit(rc)
