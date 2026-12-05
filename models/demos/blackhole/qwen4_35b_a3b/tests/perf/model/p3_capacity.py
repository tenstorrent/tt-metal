# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-gdn: DRAM allocator delta of the GDN state in the two layouts (interleaved ``[32, 8, 128, 128]`` vs head-major height-sharded
``[8, 32, 128, 128]``), 30 layers, allocation only (no kernel, no write)."""

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs  # noqa: E402


def view(mesh):
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return dict(allocated=v.total_bytes_allocated_per_bank * v.num_banks, per_bank=v.total_bytes_allocated_per_bank,
                free_per_bank=v.total_bytes_free_per_bank, largest_free_per_bank=v.largest_contiguous_bytes_free_per_bank)  # fmt: skip


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
try:
    out = dict(open=view(mesh))
    for name, shape, mc in (
        ("interleaved", (32, 8, 128, 128), ttnn.DRAM_MEMORY_CONFIG),
        ("head_sharded", (8, 32, 128, 128), gs.state_memory_config(32, mesh)),
    ):
        ts = [
            ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.float32, ttnn.TILE_LAYOUT, mesh, mc)
            for _ in range(30)
        ]
        out[name] = view(mesh)
        for t in ts:
            ttnn.deallocate(t)
        out[name + "_after_free"] = view(mesh)
    for k in ("interleaved", "head_sharded"):
        out[k + "_delta_bytes"] = out[k]["allocated"] - out["open"]["allocated"]
        out[k + "_delta_per_bank"] = out[k]["per_bank"] - out["open"]["per_bank"]
    print(json.dumps(out))
finally:
    ttnn.close_mesh_device(mesh)
