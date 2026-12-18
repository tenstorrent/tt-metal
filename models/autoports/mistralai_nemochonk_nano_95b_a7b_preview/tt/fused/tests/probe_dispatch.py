"""Per-program dispatch cost in a trace (back-to-back programs), by program shape: synthetic NOP programs varying
cores, kernel groups (core ranges), per-core / common runtime args, CBs, semaphores, kernel length.

    python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.probe_dispatch
Each line: config, us per program (trace replay of N programs), us per program minus the kernel's own length.
"""
from __future__ import annotations

import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mesh as fmesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.program import (
    KERNEL_DIR, FusedProgram, Role, Variant)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_dense_ffn import time_pair

SRC = f"{KERNEL_DIR}/nop_role.cpp"


def build(mesh, name, *, cores, groups=1, rt_words=0, common_words=0, cbs=0, sems=0, wait_us=0.0, tag=0,
          contiguous=False, cb_cores=None):
    p = FusedProgram(mesh, name)
    if groups > 1 and contiguous:
        n = (len(cores) + groups - 1) // groups
        chunks = [cores[i * n:(i + 1) * n] for i in range(groups)]
    else:
        chunks = [cores[i::groups] for i in range(groups)] if groups > 1 else [cores]
    defines = (["NOP_WAIT"] if wait_us else []) + [f"PROBE_CFG_{tag}"]  # distinct program-cache entries
    com = [int(wait_us * 1350)] + [7] * max(0, common_words - 1) if (wait_us or common_words) else []
    for gi, ch in enumerate(chunks):
        per = {r: (lambda chip, c, gi=gi: [(c.x * 131 + c.y * 17 + k + gi) & 0xFFFF for k in range(rt_words)])
               for r in ("ncrisc", "brisc", "trisc")} if rt_words else {}
        p.add_role(Role(f"nop{gi}", SRC, {}, [Variant(ch)], defines=defines,
                        common={r: com for r in ("ncrisc", "brisc", "trisc")} if com else {}, per_core=per))
    for i in range(cbs):
        p.cb(f"cb{i}", cb_cores or cores, ttnn.bfloat16, 2)
    for i in range(sems):
        p.sem(f"s{i}", cores)
    p.io_tensors += _dummies(mesh)
    return p


_D = []


def _dummies(mesh):
    if not _D:
        import torch

        for _ in range(2):
            _D.append(ttnn.from_torch(torch.zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)))
    return list(_D)


def main():
    mesh = fmesh.open_mesh()
    try:
        g = mesh.compute_with_storage_grid_size()
        grid = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        one = grid[:1]
        checker = [c for c in grid if (c.x + c.y) % 2 == 0]  # 55 cores, 55 single-core ranges
        configs = [
            ("1 core", dict(cores=one)),
            ("grid, 1 range", dict(cores=grid)),
            ("grid, 8 contiguous groups", dict(cores=grid, groups=8, contiguous=True)),
            ("checker 55 cores (55 ranges), 1 group", dict(cores=checker)),
            ("checker 55 cores, 30 CBs", dict(cores=checker, cbs=30)),
            ("grid 1 range, 30 CBs on checker cores", dict(cores=grid, cbs=30, cb_cores=checker)),
            ("grid, 8 groups", dict(cores=grid, groups=8)),
            ("grid, 32 groups", dict(cores=grid, groups=32)),
            ("grid, 110 groups", dict(cores=grid, groups=len(grid))),
            ("grid, rt 16 w x3 riscs", dict(cores=grid, rt_words=16)),
            ("grid, rt 64 w x3 riscs", dict(cores=grid, rt_words=64)),
            ("grid, rt 200 w x3 riscs", dict(cores=grid, rt_words=200)),
            ("grid, common 200 w", dict(cores=grid, common_words=200)),
            ("grid, 30 CBs", dict(cores=grid, cbs=30)),
            ("grid, 15 sems", dict(cores=grid, sems=15)),
            ("1 core, kernel 20 us", dict(cores=one, wait_us=20.0)),
            ("grid, kernel 20 us", dict(cores=grid, wait_us=20.0)),
            ("grid, 32 groups, rt 64, 30 CBs, 15 sems, kernel 20 us",
             dict(cores=grid, groups=32, rt_words=64, cbs=30, sems=15, wait_us=20.0)),
        ]
        for i, (name, kw) in enumerate(configs):
            a, b = build(mesh, name + " a", tag=i, **kw), build(mesh, name + " b", tag=i, **kw)
            a.run()
            b.run()
            ttnn.synchronize_device(mesh)
            us = time_pair(mesh, [a, b], reps=20, iters=5)
            print(f"RES {name:55s} {us:7.2f} us/program  minus kernel {us - kw.get('wait_us', 0.0):7.2f}", flush=True)
    finally:
        fmesh.close_mesh(mesh)


if __name__ == "__main__":
    main()
