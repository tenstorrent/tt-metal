# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Chip canary for the moe_front smoke ladder: run in its OWN process after every rung (never alongside one).  Opens the claimed
chip, round-trips a small DRAM tensor (PCIe -> NoC -> DRAM), runs one stock ``ttnn.add`` (dispatch + worker path) and reads it
back.  Prints ``CANARY OK`` and exits 0, else ``CANARY FAIL``.  Run as
  chips.sh run b2-moeblock -- timeout -s TERM 90 python canary.py"""

import sys

import torch

import ttnn


def main() -> int:
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        x = (torch.arange(32 * 64) % 64).reshape(1, 1, 32, 64).float()
        t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        back = ttnn.to_torch(t).float()
        ok_rt = bool((back == x).all())
        y = ttnn.to_torch(ttnn.add(t, t)).float()
        ok_add = bool((y == 2 * x).all())
        print(f"canary round_trip={ok_rt} add={ok_add}", flush=True)
        return 0 if ok_rt and ok_add else 1
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    rc = main()
    print("CANARY OK" if rc == 0 else "CANARY FAIL", flush=True)
    sys.exit(rc)
