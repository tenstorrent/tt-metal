"""GDP decode role inside a FusedProgram (tt/gdp/role.py) vs the fp64 reference, over consecutive steps.

A feeder core multicasts each (head, row tile) landing image (the projection tiles of real text, as the projection
streamers will) to the GDP cores and raises their landing semaphore; a sink core stands in for the wo streamers: it
waits for the 6 B item signals, its L1 landing holds p in the [R, 32] activation layout. Checks p (rounded to the
LoFi srcB precision, as the wo matvec will see it) and, at the end, the state and the conv history.

  NEMOCHONK_MESH=1x2 python tests/test_gdp_role.py --batch 16 --upc 2 --steps 40
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
import ttnn  # noqa: E402

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.hub import to_rtiles  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.program import (  # noqa: E402
    KERNEL_DIR, NO_SEM, FusedProgram, Role, Variant, crs)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import (  # noqa: E402
    Dest, noc_xy, round_srcb)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import decode as gd  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import role as gr  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_gdp_decode import (  # noqa: E402
    block0_inputs, text_ids)


def l1_on(mesh, core, n, dtype):
    shard = ttnn.ShardSpec(crs([core]), [1, n], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, n]), dtype, ttnn.ROW_MAJOR_LAYOUT, mesh, mc), mc


def from_rtiles(flat, R, RT, K, B):
    per = flat.reshape(RT, K // 32, 2, R, 16)
    return torch.cat([per[rt].permute(2, 0, 1, 3).reshape(R, K) for rt in range(RT)])[:B]


def landing_images(proj_c, R, RT):
    """proj_c [B, 4640] (one chip) -> [RT, 6, LAND_SLOTS * R * 32] landing images in the [R, 32] tile layout."""
    tiles = to_rtiles(proj_c, R, RT).reshape(RT, gd.PROJ_W // 32, R * 32)
    out = torch.zeros(RT, gd.H_LOCAL, gr.LAND_SLOTS, R * 32)
    for h in range(gd.H_LOCAL):
        for T in range(gd.PROJ_W // 32):
            hh, s = gr.landing_slot(T)
            if hh is None or hh == h:
                out[:, h, s] = tiles[:, T]
    return out.reshape(RT, gd.H_LOCAL, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--upc", type=int, default=1)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--time-iters", type=int, default=0)
    a = ap.parse_args()
    B, T, upc = a.batch, a.steps, a.upc
    block = ckpt.blocks()[a.block]
    t0 = time.time()
    w = gd.GdpWeights(block)
    shape = tuple(int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))
    NC = shape[0] * shape[1]
    Wd = [gd.projection_weight(w, c).bfloat16().double() for c in range(NC)]
    ids = text_ids(T + 37 * B + 8)
    H_in = [block0_inputs(block, ids[u * 37: u * 37 + T]) for u in range(B)]
    proj = [torch.stack([(H_in[u].double() @ Wd[c]).bfloat16().float() for c in range(NC)], 1) for u in range(B)]
    print(f"[gdp-role] host prep {time.time() - t0:.1f}s", flush=True)

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    try:
        slots = 2 * B + 1
        slot_of = [slots - 1 - 2 * u for u in range(B)]
        consts = gd.GdpDecode(mesh, w, slots)
        stab = gd.slot_table(mesh, slot_of)
        prog = FusedProgram(mesh, "gdp_role_test")
        grid = mesh.compute_with_storage_grid_size()
        feeder, sink = ttnn.CoreCoord(grid.x - 1, 0), ttnn.CoreCoord(grid.x - 1, 1)
        R, RT = gr.rows_for(B)
        sink_n = RT * gr.ROW_TILE_TILES * R * 32
        sink_t, _ = l1_on(mesh, sink, sink_n, ttnn.bfloat16)
        wo_sem = prog.sem("wo", [sink])
        sx, sy = noc_xy(mesh, sink)
        role = gr.GdpRole(prog, consts, stab, batch=B, users_per_core=upc, origin=(0, 0),
                          wo_dest=lambda chip: Dest(0, sx, sy, sx, sy, sink_t.buffer_address(), wo_sem, 1),
                          land_count=lambda chip, core: 1)
        feed_n = RT * gd.H_LOCAL * role.land_bytes // 2
        feed_t, feed_mc = l1_on(mesh, feeder, feed_n, ttnn.bfloat16)
        prog.io_tensors += [sink_t, feed_t]

        def feeder_brisc(chip, core):
            args = [RT * gd.H_LOCAL]
            for rt in range(RT):
                for h in range(gd.H_LOCAL):
                    col = role.column(h, rt)
                    (x0, y0), (x1, y1) = noc_xy(mesh, col[0]), noc_xy(mesh, col[-1])
                    src = feed_t.buffer_address() + (rt * gd.H_LOCAL + h) * role.land_bytes
                    d = Dest(1, x0, y0, x1, y1, role.landing.buffer_address(), role.land_sem, len(col))
                    args += [NO_SEM, 0, src, 1, role.land_bytes, 1, *d.words()]
            return args

        prog.add_role(Role("feeder", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([feeder])],
                           per_core={"brisc": feeder_brisc, "ncrisc": lambda chip, core: [0]}))
        prog.add_role(Role("sink", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([sink])],
                           per_core={"brisc": lambda chip, core: [0],
                                     "ncrisc": lambda chip, core: [1, wo_sem, gd.H_LOCAL * B]}))
        if a.time_iters:
            prog.enable_trace()
        desc = prog.descriptor()
        print(f"[gdp-role] program built: {len(role.cores)} GDP cores, R={R} RT={RT} upc={upc}", flush=True)

        S_ref = [torch.zeros(24, 64, 128, dtype=torch.float64) for _ in range(B)]
        C_ref = [torch.zeros(24, 3, gd.CH, dtype=torch.float64) for _ in range(B)]
        p_err, gains = [], []
        for t in range(T):
            img = torch.stack([landing_images(torch.stack([proj[u][t, c] for u in range(B)]), R, RT)
                               for c in range(NC)])  # [NC, RT, 6, n]
            host = ttnn.from_torch(img.reshape(NC, 1, feed_n), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
            ttnn.copy_host_to_device_tensor(host, feed_t)
            prog.run(descriptor=desc)
            outs = [ttnn.to_torch(x).float().reshape(-1) for x in ttnn.get_device_tensors(sink_t)]
            errs = []
            for c in range(NC):
                pd = from_rtiles(outs[c], R, RT, gd.H_LOCAL * gd.V, B)
                for u in range(B):
                    for h in range(gd.H_LOCAL):
                        H = c * gd.H_LOCAL + h
                        p, C_ref[u][H], S_ref[u][H], _ = gd.reference_step(
                            proj[u][t, c], C_ref[u][H], S_ref[u][H], w, c, h)
                        pdev = pd[u, h * 64:(h + 1) * 64].double()
                        errs.append(((pdev - p).norm() / p.norm().clamp_min(1e-30)).item())
                        gains.append(((pdev * p).sum() / (p * p).sum()).item())
                        exp = round_srcb(pdev.float()).double()
                        assert torch.equal(exp, pdev), "p not rounded to the LoFi srcB precision"
            p_err.append(errs)
            if (t + 1) % 10 == 0 or t == T - 1:
                pe = torch.tensor(p_err[-10:])
                print(f"[gdp-role] step {t + 1}: p relerr max {pe.max():.3e} median {pe.median():.3e} "
                      f"gain {torch.tensor(gains).mean():.5f}", flush=True)
        se = []
        nh = NC * gd.H_LOCAL
        for u in range(B):
            Sd, Cd = consts.get_state(slot_of[u])
            se.append(((Sd[:nh].double() - S_ref[u][:nh]).flatten(1).norm(dim=1)
                       / S_ref[u][:nh].flatten(1).norm(dim=1).clamp_min(1e-30)))
            cref = torch.zeros(3, 16896, dtype=torch.float64)
            for H in range(nh):
                cref[:, gd.local_channels(H)] = C_ref[u][H]
            assert torch.equal(Cd.double(), cref.bfloat16().double()), f"conv state mismatch (user {u})"
        se = torch.stack(se)
        pe = torch.tensor(p_err)
        print(f"[gdp-role] RESULT B={B} upc={upc} steps={T}: p relerr max {pe.max():.3e} median {pe.median():.3e}; "
              f"mean gain {torch.tensor(gains).mean():.5f}; S relerr max {se.max():.3e} median {se.median():.3e}; "
              f"conv exact", flush=True)
        if a.time_iters:
            for _ in range(a.time_iters):
                prog.run(descriptor=desc)
            ttnn.synchronize_device(mesh)
            tr = prog.read_trace()[0]
            ev = {}
            for (x, y), risks in tr.items():
                for risc, lst in risks.items():
                    for e, tt in lst:
                        ev.setdefault((risc, e), []).append(tt)
            t0 = min(min(v) for v in ev.values())
            for k in sorted(ev, key=lambda k: sorted(ev[k])[len(ev[k]) // 2]):
                v = sorted(x - t0 for x in ev[k])
                print(f"[gdp-role] RESULT trace {k[0]:7s} {hex(k[1]):6s} n={len(v):3d} us@1.35GHz "
                      f"min {v[0] / 1350:7.2f} med {v[len(v) // 2] / 1350:7.2f} max {v[-1] / 1350:7.2f}")
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
