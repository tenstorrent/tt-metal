# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-RINGLITE S1b: the harvesting question on the pair (2,3).

  1. host API: ``mesh.worker_core_from_logical_core`` for every logical core (MeshDevice validates that all devices agree: it throws if not),
     ``get_optimal_dram_bank_to_logical_worker_assignment`` per mesh coordinate (NOC_0 / NOC_1).
  2. device probe: the merged NoC probe kernel (every core writes its own ``my_x/my_y``) run as ONE SPMD generic_op on both devices; the
     per-device maps are compared (``ttnn.get_device_tensors``) with each other and with the host API.
  3. the existing builders' own probe/map functions on the 2-device mesh (gr_read / qsa_gr_read / qsa_block / moe_front), each in a try: which
     of them already handle a mesh and which raise (``to_torch`` of a mesh tensor needs a composer).
Writes only to a DRAM tile; no multicast, no semaphores.   Run: chips.sh run b5-ringlite -- timeout -s TERM 120 python s1_noc.py
"""

import json
import os
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
OUT = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-ringlite/logs")
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_gr_read as qgr  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
fo = open(OUT / "s1_noc.jsonl", "w")


def rec(**k):
    s = json.dumps(k, default=str)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=16 << 20)
try:
    grid = mesh.compute_with_storage_grid_size()
    rec(
        ev="mesh",
        shape=list(mesh.shape),
        ids=list(mesh.get_device_ids()),
        grid=[grid.x, grid.y],
        dram_grid=str(mesh.dram_grid_size()),
    )
    # 1. host API
    try:
        api = {}
        for x in range(grid.x):
            for y in range(grid.y):
                c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                api[(x, y)] = (int(c.x), int(c.y))
        xs, ys = sorted({v[0] for v in api.values()}), sorted({v[1] for v in api.values()})
        rec(ev="api_worker_map", ok=True, cores=len(api), noc_x=xs, noc_y=ys)
    except Exception as e:  # noqa: BLE001
        api = None
        rec(ev="api_worker_map", ok=False, err=str(e)[:300])
    for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
        per = []
        for col in range(2):
            m = mesh.get_optimal_dram_bank_to_logical_worker_assignment(noc, ttnn.MeshCoordinate(0, col))
            per.append({int(k): (int(v.x), int(v.y)) for k, v in m.items()})
        rec(
            ev="optimal_dram_assignment",
            noc=str(noc),
            devices_equal=per[0] == per[1],
            dev0=per[0],
            dev1=per[1] if per[0] != per[1] else "same",
        )

    # 2. SPMD probe, per-device maps
    cores = [ttnn.CoreCoord(x, y) for x in range(grid.x) for y in range(grid.y)]
    out = fp.allocate((1, 1, 32, 32 * len(cores)), ttnn.uint32, ttnn.TILE_LAYOUT, mesh)
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    probe = fp.writer_kernel(
        qgr.NOC_PROBE, core_set, fp.accessor_args(out), [(c, [out.buffer_address(), i]) for i, c in enumerate(cores)]
    )
    fp.run_program(
        [out, out],
        fp.program_descriptor([probe], cbs=[fp.cb_descriptor(0, ttnn.uint32, fp.TILE_BYTES[ttnn.uint32], 1, core_set)]),
    )
    ttnn.synchronize_device(mesh)
    maps = []
    for shard in ttnn.get_device_tensors(out):
        w = ttnn.to_torch(shard).reshape(32, len(cores), 32)[0]
        maps.append({(c.x, c.y): (int(w[i, 0]), int(w[i, 1])) for i, c in enumerate(cores)})
    ttnn.deallocate(out)
    rec(
        ev="probe_map",
        devices=len(maps),
        maps_equal=maps[0] == maps[1],
        matches_api=[m == api for m in maps] if api else None,
    )
    if maps[0] != maps[1]:
        diff = [(k, maps[0][k], maps[1][k]) for k in maps[0] if maps[0][k] != maps[1][k]]
        rec(ev="probe_map_diff", n=len(diff), first=diff[:10])

    # 3. existing builders
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read, moe_front, qsa_block

    for name, fn in (
        ("gr_read.noc_map", lambda: gr_read.noc_map(mesh)),
        ("qsa_gr_read.noc_map", lambda: qgr.noc_map(mesh)),
        ("qsa_block.noc_coords", lambda: qsa_block.noc_coords(mesh, [ttnn.CoreCoord(0, 0)])),
        ("moe_front.api_noc_map", lambda: moe_front.api_noc_map(mesh)),
        ("moe_front.probe_noc_map", lambda: moe_front.probe_noc_map(mesh)),
    ):
        try:
            r = fn()
            rec(ev="builder_probe", fn=name, ok=True, entries=len(r), equals_api=(r == api) if api else None)
        except Exception as e:  # noqa: BLE001
            rec(ev="builder_probe", fn=name, ok=False, err=str(e).replace("\n", " ")[:260])
    rec(ev="verdict", ok=True)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    rec(ev="done")
