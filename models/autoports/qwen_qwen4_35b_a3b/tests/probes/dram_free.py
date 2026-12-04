# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Free device DRAM per chip on the 1x4 mesh, and whether one DRAM tensor of several GB (the PLE table shard of one
head, ~2.5 GB bf16) allocates and round-trips (addresses past 4 GB overall, per-bank offsets past 2^31).
  tools/devjob.sh dram_free 900 python models/autoports/qwen_qwen4_35b_a3b/tests/probes/dram_free.py
"""

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def view(mesh):
    v = ttnn._ttnn.device.GetMemoryView(mesh, ttnn.BufferType.DRAM)
    names = [n for n in dir(v) if not n.startswith("_")]
    return {n: getattr(v, n) for n in names if isinstance(getattr(v, n), (int, float))}


def main():
    mesh = open_mesh()
    try:
        v0 = view(mesh)
        print("DRAM view at open:", v0)
        held = []
        rows = 10_000_384  # one PLE head (prime ~1e7 rows) rounded up, x 128 bf16 = 2.56 GB per chip
        for i in range(8):
            try:
                t = ttnn.allocate_tensor_on_device(ttnn.Shape([rows, 128]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT,
                                                   mesh, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            except Exception as e:  # noqa: BLE001
                print(f"head tensor {i}: allocation failed: {e}")
                break
            held.append(t)
            print(f"head tensor {i}: addr {t.buffer_address():#x}", view(mesh))
        # round trip of the last rows of the last tensor (per-bank offset past 2 GB)
        if held:
            t = held[-1]
            probe = torch.arange(1024 * 128, dtype=torch.float32).reshape(1024, 128) % 251
            host = ttnn.from_torch(torch.zeros(rows, 128, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
            hs = ttnn.to_torch(host)
            hs[-1024:] = probe.to(torch.bfloat16)
            host = ttnn.from_torch(hs, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
            ttnn.copy_host_to_device_tensor(host, t)
            back = ttnn.to_torch(ttnn.get_device_tensors(t)[3]).float()
            print("round trip of the last 1024 rows:", bool(torch.equal(back[-1024:], probe)))
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
