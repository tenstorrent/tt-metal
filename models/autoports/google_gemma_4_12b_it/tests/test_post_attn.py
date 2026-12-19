"""Fused post-attention program: correctness vs fp32 torch on real layer weights, and timing (traced loop).
usage: python test_post_attn.py [layer ...]   (env P4_FULL=0 tests only O + all-reduce + norm)"""
import os
import sys
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt import weights
from models.autoports.google_gemma_4_12b_it.tt.fused import post_attn as pa
from models.autoports.google_gemma_4_12b_it.tt.fused.smm import crs
from models.autoports.google_gemma_4_12b_it.tt.model_config import Gemma4Config


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def dev_tensor(mesh, t, dtype, per_chip=False, th=32):
    mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if per_chip else ttnn.ReplicateTensorToMesh(mesh)
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile([th, 32]),
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mapper,
    )


def tile_h(B):
    th = os.environ.get("P4_TH", "auto")
    if th == "auto":
        return 1 if B == 1 else 16
    return int(th)


NAMES = [
    "start",
    "in0",
    "O done",
    "AR1 rem",
    "psum1 sent",
    "rinv1",
    "x1 ready",
    "GU in",
    "rinv2",
    "GU done",
    "D in",
    "D done",
    "AR2 rem",
    "rinv3",
    "end",
]


def show_prof(p, dt):
    """p: [NW, 64] cycles. writer stamps 0..14, reader start 32, seg ends 33..35, ring-full stall 40..42."""
    pf, pg, pr = p[pa.NW], p[pa.NW + 1], p[pa.NW + 2]
    p = p[: pa.NW]
    t0 = p[:, 0].min()
    end = (p[:, 14] - t0).max().item()
    cyc_per_us = end / (dt * 1e6)  # rough: assumes the program span ~ the loop period
    print(f"  prof: span {end} cyc; loop period {dt*1e6:.1f} us -> {cyc_per_us:.0f} cyc/us if span==period")
    for i, n in enumerate(NAMES):
        col = (p[:, i] - t0).float() / 1350.0
        print(f"    {n:12s} min {col.min():7.1f} med {col.median():7.1f} max {col.max():7.1f} us@1.35GHz")
    fn = {
        0: "hub start",
        1: "attn read",
        2: "in0 mcast done",
        3: "peer AR1 in",
        4: "peer AR2 in",
        8: "fab go",
        9: "fab gather1",
        10: "peer ready",
        11: "fab sent1",
        12: "fab gather2",
        13: "ready consumed",
        14: "fab sent2",
    }
    print("    F: " + "  ".join(f"{n} {(int(pf[i]) - int(t0)) / 1350.0:.1f}" for i, n in fn.items()))
    rel = lambda v: (int(v) - int(t0)) / 1350.0
    print(
        "    G: "
        + "  ".join(
            f"{n} {rel(pg[i]):.1f}"
            for i, n in enumerate(["start", "zeroed", "x gathered", "x mcast done", "h gathered", "h mcast done"])
        )
    )
    print(
        "    R: "
        + "  ".join(f"r{r} in {rel(pr[3*r-2]):.1f} rinv {rel(pr[3*r-1]):.1f} out {rel(pr[3*r]):.1f}" for r in (1, 2, 3))
    )
    for j, n in enumerate(["O", "GU", "D"]):
        col = (p[:, 33 + j] - t0).float() / 1350.0
        st = p[:, 40 + j].float() / 1350.0
        print(
            f"    rd {n:3s} end  min {col.min():7.1f} med {col.median():7.1f} max {col.max():7.1f}  "
            f"ring-full stall (cum) med {st.median():6.1f} max {st.max():6.1f}"
        )


def run_layer(mesh, cfg, layer, batches, full, ready, iters=int(os.environ.get("P4_ITERS", "50"))):
    t0 = time.time()
    lw = [weights.layer_weights(layer, cfg, c) for c in range(2)]
    W = pa.PostAttnWeights(mesh, lw, cfg, layer)
    print(f"layer {layer}: weights ready in {time.time()-t0:.0f}s (KTO={W.kto}, s={W.layer_scalar:.4f})", flush=True)
    for B in batches:
        torch.manual_seed(B)
        K = W.kto * 32
        attn = [torch.randn(B, K) * 0.3 for _ in range(2)]
        x = torch.randn(B, 3840) * 2.0
        pad = lambda t: torch.cat([t, torch.zeros(32 - t.shape[0], t.shape[1])])
        # attention rows live in L1 (as the SDPA/concat-heads output will), width-sharded [32, 256] per core
        ncores = K // 256
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(3, 0), ttnn.CoreCoord(6, ncores // 4 - 1))})
        attn_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [32, 256], ttnn.ShardOrientation.ROW_MAJOR),
        )
        attn_h = ttnn.from_torch(
            torch.stack([pad(a.bfloat16().float()) for a in attn])[:, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        attn_d = ttnn.to_device(attn_h, mesh, memory_config=attn_mem)
        th = tile_h(B)
        xres_d = dev_tensor(mesh, pad(x)[:th], ttnn.float32, th=th)
        xo_d = dev_tensor(mesh, torch.zeros(th, 3840), ttnn.float32, th=th)
        xob_d = dev_tensor(mesh, torch.zeros(th, 3840), ttnn.bfloat16, th=th)
        prof_d = None
        if os.environ.get("P4_PROF") == "1" and full:
            prof_d = ttnn.from_torch(
                torch.zeros(pa.NW + 3, 64, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )
        prog = pa.build_program(
            mesh,
            W,
            attn_d,
            xres_d,
            xo_d,
            xob_d,
            B,
            ready,
            full=full,
            prof=prof_d,
            th=th,
            ring_blocks=int(os.environ.get("P4_RING", "0")) or None,
        )
        io = [attn_d, xres_d, xo_d, xob_d, W.w["o"], W.w["gu"], W.w["d"], W.gam(th)] + ([prof_d] if prof_d else [])
        ttnn.generic_op(io, prog)
        ttnn.synchronize_device(mesh)
        outs = [ttnn.to_torch(t).float().reshape(th, 3840)[:B] for t in ttnn.get_device_tensors(xo_d)]
        ref = pa.reference([a.bfloat16().float() for a in attn], x, lw, cfg, full=full)
        same = (outs[0] - outs[1]).abs().max().item()
        rel = ((outs[0] - ref).norm() / ref.norm()).item()
        if os.environ.get("P4_DEBUG"):
            o = outs[0][0]
            r = ref[0]
            xx = x[0]
            print("    dev[:8]", [round(v, 3) for v in o[:8].tolist()])
            print("    ref[:8]", [round(v, 3) for v in r[:8].tolist()])
            print("    x  [:8]", [round(v, 3) for v in xx[:8].tolist()])
            d1, d2 = o - xx, r - xx
            print(f"    delta pcc {pcc(d1, d2):.4f} ratio {(d1.norm() / d2.norm()).item():.4f}")
            for ci in range(2):
                rr = pa.reference([attn[ci].bfloat16().float()], x, [lw[ci]], cfg, full=False)[0]
                print(f"    only chip{ci} partial: pcc {pcc(o, rr):.4f}")
            # 2x the local partial (remote replaced by own)
            for ci in range(2):
                rr = pa.reference([attn[ci].bfloat16().float()] * 2, x, [lw[ci]] * 2, cfg, full=False)[0]
                print(f"    2x chip{ci} partial: pcc {pcc(o, rr):.4f}")
            for c in range(0, 3840, 640):
                print(f"    cols {c}: pcc {pcc(o[c:c+640], r[c:c+640]):.4f}")
        print(
            f"  B={B} th={th} full={full}: pcc={pcc(outs[0], ref):.6f} rel_err={rel:.4e} chip0-chip1 max|d|={same:.3e}",
            flush=True,
        )
        # timing
        # P4_ALT=1: alternate two program objects built alike (as consecutive layers are distinct programs);
        # P4_ALT=2: the second program uses layer + 1's weights; P4_PAR=1: and swaps x in / out (as the model does)
        progs, ios = [prog], [io]
        if os.environ.get("P4_ALT") in ("1", "2"):
            W2 = W
            if os.environ.get("P4_ALT") == "2":
                lw2 = [weights.layer_weights(layer + 1, cfg, c) for c in range(2)]
                W2 = pa.PostAttnWeights(mesh, lw2, cfg, layer + 1)
            xi, xo2, xob2 = xres_d, xo_d, xob_d
            if os.environ.get("P4_PAR") == "1":
                xi, xo2 = xo_d, xres_d
            progs.append(pa.build_program(mesh, W2, attn_d, xi, xo2, xob2, B, ready, full=full, prof=prof_d, th=th))
            ios.append(
                [attn_d, xi, xo2, xob2, W2.w["o"], W2.w["gu"], W2.w["d"], W2.gam(th)] + ([prof_d] if prof_d else [])
            )
            ttnn.generic_op(ios[1], progs[1])
        # P4_NPROG=n: n program objects built alike (same weights), run in turn
        for _ in range(int(os.environ.get("P4_NPROG", "1")) - 1):
            progs.append(
                pa.build_program(mesh, W, attn_d, xres_d, xo_d, xob_d, B, ready, full=full, prof=prof_d, th=th)
            )
            ios.append(io)
            ttnn.generic_op(io, progs[-1])
        # P4_AG=k: a small ttnn.all_gather (as the decode sampler runs once per step) before every k-th iteration
        ag = int(os.environ.get("P4_AG", "0"))
        agt = None
        if ag:
            agt = ttnn.from_torch(
                torch.zeros(2, 1, 32, 64),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            )
            ttnn.deallocate(ttnn.all_gather(agt, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear))
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for i in range(iters):
            if ag and i % ag == 0:
                ttnn.all_gather(agt, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)
            ttnn.generic_op(ios[i % len(progs)], progs[i % len(progs)])
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        reps = []
        for _ in range(5):
            t1 = time.perf_counter()
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            reps.append((time.perf_counter() - t1) / iters)
        dt = sorted(reps)[len(reps) // 2]
        print("    reps (us): " + " ".join(f"{r * 1e6:.1f}" for r in reps), flush=True)
        ttnn.release_trace(mesh, tid)
        if prof_d is not None:
            for di, pt in enumerate(ttnn.get_device_tensors(prof_d)):
                print(f"  chip {di}:")
                show_prof(ttnn.to_torch(pt).to(torch.int64) & 0xFFFFFFFF, dt)
        tiles = pa.NC * W.kto + (2 * pa.NP * pa.KTX + pa.NC * pa.KTH if full else 0)
        nbytes = tiles * pa.NW * pa.TILE_BYTES[W.wdtype]
        print(
            f"  B={B} full={full}: {dt*1e6:.1f} us/iter, {nbytes/1e6:.1f} MB/chip -> {nbytes/dt/1e9:.1f} GB/s "
            f"(floor@512: {nbytes/512e9*1e6:.1f} us)",
            flush=True,
        )
        for t in (attn_d, xres_d, xo_d, xob_d):
            ttnn.deallocate(t)
    for t in W.w.values():
        ttnn.deallocate(t)
    for t in W._gam.values():
        ttnn.deallocate(t)


def main():
    layers = [int(a) for a in sys.argv[1:]] or [0]
    full = os.environ.get("P4_FULL", "1") == "1"
    batches = [int(b) for b in os.environ.get("P4_B", "1,16").split(",")]
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    # P4_MODEL_L1=1: open the device as the model is served (worker_l1_size, model_config.WORKER_L1_SIZE)
    kw = {}
    if os.environ.get("P4_MODEL_L1") == "1":
        from models.autoports.google_gemma_4_12b_it.tt.model_config import WORKER_L1_SIZE

        kw = {"worker_l1_size": WORKER_L1_SIZE}
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20, **kw)
    try:
        cfg = Gemma4Config()
        ready = ttnn.create_global_semaphore(mesh, crs([pa.F_CORE]), 0)
        for layer in layers:
            run_layer(mesh, cfg, layer, batches, full, ready)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
