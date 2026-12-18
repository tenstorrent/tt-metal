"""Fused pre-attention program (P1): q/k/v vs fp32 torch on real layer weights at random positions, and timing.

Usage: python tests/test_pre_attn.py [layers...]   env: P1_B (batches, default "1,16"), P1_TH (tile height or auto)
"""
import os
import sys
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt import weights
from models.autoports.google_gemma_4_12b_it.tt.fused import pre_attn as p1
from models.autoports.google_gemma_4_12b_it.tt.fused.smm import TILE_BYTES
from models.autoports.google_gemma_4_12b_it.tt.model_config import Gemma4Config

MAX_POS = 40960


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def tile_h(B):
    th = os.environ.get("P1_TH", "auto")
    return (1 if B == 1 else 16) if th == "auto" else int(th)


def run_layer(mesh, cfg, layer, batches, ropes, iters=50):
    t0 = time.time()
    lw = [weights.layer_weights(layer, cfg, c) for c in range(2)]
    W = p1.PreAttnWeights(mesh, lw, cfg, layer)
    glob = cfg.is_global(layer)
    hd = W.hd
    print(
        f"layer {layer} ({'global' if glob else 'sliding'}): weights in {time.time()-t0:.0f}s, nh={W.nh} "
        f"slots={W.nslot} units/worker={[len(p[0]) for p in W.plan]}",
        flush=True,
    )
    kind = "global" if glob else "sliding"
    nkv = 1 if glob else 4
    for B in batches:
        th = tile_h(B)
        torch.manual_seed(100 + B)
        x = (torch.randn(B, 3840) * 2.0).bfloat16().float()
        pos = torch.randint(0, MAX_POS, (B,))
        pos[0] = MAX_POS - 1
        xpad = torch.zeros(th, 3840)
        xpad[:B] = x
        x_d = ttnn.from_torch(
            xpad,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            tile=ttnn.Tile([th, 32]),
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        pos_d = ttnn.from_torch(
            pos.to(torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        q_d, k_d, v_d = p1.qkv_out_tensors(mesh, B, 8, nkv, hd)
        tiles = {kd: p1.rope_tiles_tensor(mesh, ropes[kd].shape[1], th) for kd in ("sliding", "global")}
        p1.rope_prep(mesh, ropes, pos_d, tiles, B, th)
        rope = tiles[kind]
        prog = p1.build_program(mesh, W, x_d, rope, pos_d, q_d, k_d, v_d, B, th)
        io = [x_d, rope, pos_d, q_d, k_d, v_d, W.w, W.gam(th)]
        ttnn.generic_op(io, prog)
        ttnn.synchronize_device(mesh)
        for chip in range(2):
            rq, rk, rv = p1.reference(x, lw[chip], cfg, layer, pos)
            outs = [ttnn.to_torch(ttnn.get_device_tensors(t)[chip]).float()[0] for t in (q_d, k_d, v_d)]
            msg = []
            for name, o, r in zip("qkv", outs, (rq, rk, rv)):
                rel = ((o - r).norm() / r.norm()).item()
                msg.append(f"{name}: pcc {pcc(o, r):.6f} rel {rel:.3e}")
            print(f"  B={B} th={th} chip{chip}: " + "  ".join(msg), flush=True)
            if os.environ.get("P1_DEBUG"):
                for name, o, r in zip("qkv", outs, (rq, rk, rv)):
                    print(
                        f"    {name} dev",
                        o.shape,
                        [round(t, 3) for t in o[0, 0, :6].tolist()],
                        "ref",
                        [round(t, 3) for t in r[0, 0, :6].tolist()],
                    )
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(iters):
            ttnn.generic_op(io, prog)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        reps = []
        for _ in range(5):
            t1 = time.perf_counter()
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            reps.append((time.perf_counter() - t1) / iters)
        ttnn.release_trace(mesh, tid)
        dt = sorted(reps)[2]
        nbytes = sum(2 * KT * len(p[0]) for p, KT in zip(W.plan, [p1.KTX] * p1.NW)) * TILE_BYTES[W.wdtype]
        print(
            f"  B={B} th={th}: {dt*1e6:.1f} us/iter, {nbytes/1e6:.1f} MB/chip -> {nbytes/dt/1e9:.1f} GB/s "
            f"(floor@512: {nbytes/512e9*1e6:.1f} us)",
            flush=True,
        )
        for t in (x_d, pos_d, q_d, k_d, v_d, *tiles.values()):
            ttnn.deallocate(t)
    ttnn.deallocate(W.w)


def main():
    layers = [int(a) for a in sys.argv[1:]] or [0, 5]
    batches = [int(b) for b in os.environ.get("P1_B", "1,16").split(",")]
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20)
    try:
        cfg = Gemma4Config()
        ropes = {}
        for kind in ("sliding", "global"):
            cos, sin = weights.rope_tables(cfg, kind, MAX_POS)
            ropes[kind] = p1.rope_table(mesh, cos, sin)
        for layer in layers:
            run_layer(mesh, cfg, layer, batches, ropes)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
