# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""debug: test_mk_layer on a poisoned L1. Right after the mesh opens, fill every worker core's free L1 with a garbage
pattern (QMK_POISON, u32, default 0x7F7F7F7F: fp32 3.4e38 / bf16 3.4e38 pairs; 0x7FC07FC0: bf16 NaN pairs), then
free it: whatever the programs read before writing (static CBs, L1 tensors) holds that pattern instead of what an
earlier job left. Same CLI as test_mk_layer, e.g.
  QMK_LAYER_DBG=1 python -m models.autoports.qwen_qwen4_35b_a3b.tests.dbg_poison_l1 --layer 3 --B 32 --tiny --steps 2
QMK_POISON_DRAM=MB also fills that many MB of DRAM per chip (interleaved) the same way.
"""

import os

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tests import test_mk_layer as L

_open = L.open_mesh


def poison(mesh):
    pat = int(os.environ.get("QMK_POISON", "0x7F7F7F7F"), 0)
    pat = pat - (1 << 32) if pat >= 1 << 31 else pat
    g = mesh.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    n = g.x * g.y
    held, total = [], 0
    for words in (16384, 4096, 1024, 256):  # 64 KB, 16 KB, 4 KB, 1 KB per core
        while True:
            spec = ttnn.ShardSpec(cores, [1, words], ttnn.ShardOrientation.ROW_MAJOR)
            mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
            try:
                t = ttnn.from_torch(torch.full([n, words], pat, dtype=torch.int32), dtype=ttnn.uint32,
                                    layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc)  # fmt: skip
            except Exception:  # noqa: BLE001  (L1 full at this size)
                break
            held.append(t)
            total += 4 * words
    mb = int(os.environ.get("QMK_POISON_DRAM", 0))
    dram = []
    for _ in range(mb):
        dram.append(ttnn.from_torch(torch.full([256, 1024], pat, dtype=torch.int32), dtype=ttnn.uint32,
                                    layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG))  # fmt: skip
    ttnn.synchronize_device(mesh)
    for t in held + dram:
        t.deallocate(True)
    print(f"POISON: {total // 1024} KB per core of L1 and {mb} MB of DRAM per chip filled with {pat & 0xFFFFFFFF:#x}",
          flush=True)  # fmt: skip


def _open_poisoned(*a, **k):
    m = _open(*a, **k)
    poison(m)
    return m


L.open_mesh = _open_poisoned

if __name__ == "__main__":
    L.main()
