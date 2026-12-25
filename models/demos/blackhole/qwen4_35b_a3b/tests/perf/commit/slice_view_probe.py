# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Does slicing a ttnn tensor on a DRAM interleaved buffer give a zero-copy VIEW (aliasing the parent) or a copy?

The rows-scan fix wants ``GdnCommitWide``'s ``ring_stack`` [1, 1, 32 (W + 3), 2048] and a dense snapshot slab while the scan keeps writing the
per-page / per-snapshot tensors it has today.  If ``stack[..., a:b, :]`` aliases, the per-page tensors can be views of the stack: one program
commit, no kernel change, no extra bytes.  If it copies, the commit has to carry per-page addresses instead.

  python .../perf/commit/slice_view_probe.py
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402

DRAM = ttnn.DRAM_MEMORY_CONFIG
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=16 << 20)


def push(fn, dtype, layout):
    z = torch.zeros(1, 1, 64, 2048)
    z[0, 0, 32:64] = 7.0  # role 1 = the upper half of the stack
    t = ttnn.from_torch(z, dtype=dtype, layout=layout, device=mesh, memory_config=DRAM)
    return t


def probe(dtype, layout, label):
    t = push(None, dtype, layout)
    print(f"== {label}: shape {tuple(t.shape)} dtype {dtype} layout {layout}")
    try:
        v = t[0:1, 0:1, 32:64, 0:2048]
    except Exception as e:  # noqa: BLE001
        print(f"  slice failed: {type(e).__name__}: {e}")
        return
    print(f"  slice ok: shape {tuple(v.shape)}")
    h = ttnn.to_torch(v)
    print(f"  slice values: min {h.min().item()} max {h.max().item()} (expect 7.0)")
    # write 3.0 into the slice and read the PARENT back: aliasing <=> the parent's upper half becomes 3.0
    w = ttnn.full((1, 1, 32, 2048), 3.0, dtype=dtype, layout=layout, device=mesh, memory_config=DRAM)
    ttnn.copy(w, v)
    ttnn.synchronize_device(mesh)
    p = ttnn.to_torch(t)
    lo, hi = p[0, 0, 0:32].max().item(), p[0, 0, 32:64].max().item()
    print(
        f"  parent after writing the slice: lower half max {lo} upper half max {hi} (view => {hi} == 3.0, copy => 7.0)"
    )
    # and the slice's own address vs the parent's (the only direct evidence of a shared buffer)
    print(f"  slice buffer address 0x{v.buffer_address():x}  parent 0x{t.buffer_address():x}")
    print(f"  VERDICT {label}: {'VIEW' if abs(hi - 3.0) < 1e-3 else 'COPY'}")


probe(ttnn.bfloat16, ttnn.TILE_LAYOUT, "bf16 tile")
probe(ttnn.float32, ttnn.TILE_LAYOUT, "fp32 tile")
ttnn.close_mesh_device(mesh)
