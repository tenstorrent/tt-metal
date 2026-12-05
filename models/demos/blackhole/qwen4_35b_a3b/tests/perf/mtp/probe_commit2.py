# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP2b probe 2: broadcast forms of ttnn.where for the V2 commit (PLE stacked ring [9,4,32,2048] <- one stash [1,4,32,2048]; GDN ring rows [1,1,B,2048])."""
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, REPO.as_posix())
import torch  # noqa: E402

import ttnn  # noqa: E402

emit = lambda **kw: print(json.dumps(kw), flush=True)  # noqa: E731
DRAM = ttnn.DRAM_MEMORY_CONFIG
B = int(sys.argv[1]) if len(sys.argv) > 1 else 4


def timed(mesh, fn, reps=20, windows=3):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    w = []
    for _ in range(windows):
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(reps):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        w.append((time.perf_counter() - t0) / reps * 1e6)
    ttnn.release_trace(mesh, tid)
    return sorted(w)[len(w) // 2]


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
try:
    up = lambda t, mc=DRAM: ttnn.from_torch(
        t.bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc
    )  # noqa: E731
    ring = up(torch.randn(9, 4, 32, 2048))
    st = up(torch.randn(1, 4, 32, 2048))
    m = torch.zeros(9, 1, 32, 1)
    for l in range(B):
        m[(l * 2 + 1) % 9, 0, l, 0] = 1
    md = up(m)
    r0, s0 = ttnn.to_torch(ring).float(), ttnn.to_torch(st).float()
    ref = torch.where(m.bool(), s0, r0)
    tries = {
        "where_bcast_true": lambda: ttnn.where(md, st, ring, output_tensor=ring),
        "where_bcast_true_new": lambda: ttnn.where(md, st, ring, memory_config=DRAM),
        "mul_add": lambda: ttnn.add(ttnn.multiply(ring, ttnn.rsub(md, 1.0)), ttnn.multiply(st, md), memory_config=DRAM),
    }
    for name, fn in tries.items():
        try:
            ring_back = ttnn.to_torch(ring).float()
            out = fn()
            ttnn.synchronize_device(mesh)
            got = ttnn.to_torch(out).float()
            ok = float((got - ref).abs().max())
            emit(ev=name, maxdiff=ok, us=round(timed(mesh, fn), 1))
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(r0.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), ring
            )
        except Exception as e:  # noqa: BLE001
            emit(ev=name, error=str(e).strip().splitlines()[-1][:300])
            traceback.print_exc(limit=1)
    # GDN ring rows with logical rows = B
    for mc_name, mc in (("L1", ttnn.L1_MEMORY_CONFIG), ("DRAM", DRAM)):
        ra, rb, rc = (up(torch.randn(1, 1, B, 2048), mc) for _ in range(3))
        mk = up(torch.tensor([1.0, 0.0] * 16)[:B].reshape(1, 1, B, 1))
        try:
            fn = lambda: ttnn.where(mk, ra, rb, output_tensor=rc)  # noqa: E731
            out = fn()
            ref2 = torch.where(ttnn.to_torch(mk).float().bool(), ttnn.to_torch(ra).float(), ttnn.to_torch(rb).float())
            emit(
                ev="ring_rowsB_where",
                mem=mc_name,
                maxdiff=float((ttnn.to_torch(rc).float() - ref2).abs().max()),
                us=round(timed(mesh, fn), 1),
            )
        except Exception as e:  # noqa: BLE001
            emit(ev="ring_rowsB_where", mem=mc_name, error=str(e).strip().splitlines()[-1][:300])
finally:
    ttnn.close_mesh_device(mesh)
