"""Device test + timing of the routed-expert decode stage (tt/moe/kernels/expert_stage.hpp) on real block-3 weights.

python tests/test_moe_expert_stage.py [--fmt bfp8] [--block 3] [--time]
"""
import argparse
import os
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import heartbeat
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.moe import expert_op as X
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.moe import layout as L


def upload_experts(mesh, block_idx, fmt):
    t0 = time.time()
    with heartbeat(f"upload experts b{block_idx}", every=30):
        rows = torch.cat([L.load_chip_rows(block_idx, c, fmt) for c in range(mesh.get_num_devices())], dim=0)
        t = ttnn.from_torch(rows.view(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        t = ttnn.to_device(t, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    print(f"RES upload block {block_idx} {fmt}: {time.time() - t0:.1f} s", flush=True)
    return t


def round_mant(v, bits):
    """Round fp32 values to `bits` explicit mantissa bits (half away from zero)."""
    i = v.float().contiguous().view(torch.int32)
    drop = 23 - bits
    i = (i + (1 << (drop - 1))) & ~((1 << drop) - 1)
    return i.view(torch.float32)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", default="bfp8")
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-sweep", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    blk = ckpt.blocks()[a.block]
    pre = ckpt.sub(blk, "ffn")

    # realistic latent x: W_down @ RMSNorm(random shortcut read)
    c = torch.randn(ckpt.D)
    u = c * torch.rsqrt(c.pow(2).mean() + 1e-5) * ckpt.vec(pre + "shortcut_moe_pre_norm.weight")
    u = u.bfloat16().float()
    x = (ckpt.linear(pre + "routed_expert_down_proj") @ u).bfloat16()  # [768]
    ids = torch.randperm(L.E)[: L.TOPK]
    p = torch.rand(L.TOPK) * 0.5 + 0.25
    wts = p / p.sum() * 3.16
    route = torch.zeros(1, 32, dtype=torch.int32)
    route[0, :10] = ids.int()
    route[0, 16:26] = wts.float().view(torch.int32)

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*[int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x")]))
    try:
        w = upload_experts(mesh, a.block, a.fmt)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        route_t = ttnn.from_torch(route, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)
        x_t = ttnn.from_torch(x.reshape(1, 768), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                              mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_t = ttnn.from_torch(torch.zeros(64, 768), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        results = {}
        x_r = round_mant(x.float(), 6).bfloat16()  # srcB-exact latent for the rounding variant
        x_rt = ttnn.from_torch(x_r.reshape(1, 768), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        variants = [  # (noc, workers per bank, pattern B, rounding, ne)
            (ttnn.NOC.NOC_0, 4, 0, 0, 10), (ttnn.NOC.NOC_0, 4, 0, 1, 10), (ttnn.NOC.NOC_0, 4, 0, 0, 5),
            (ttnn.NOC.NOC_0, 4, 0, 0, 1), (ttnn.NOC.NOC_0, 2, 0, 0, 10), (ttnn.NOC.NOC_0, 2, 0, 0, 5),
            (ttnn.NOC.NOC_1, 2, 0, 0, 10), (ttnn.NOC.NOC_0, 1, 0, 0, 10),
        ]
        if a.full_sweep:
            variants += [(ttnn.NOC.NOC_1, 4, 0, 0, 10), (ttnn.NOC.NOC_0, 1, 0, 0, 10), (ttnn.NOC.NOC_0, 4, 1, 0, 10)]
        for noc, per_bank, pb, rnd, ne in variants:
            cores = X.worker_cores(mesh, noc, per_bank)
            prog = X.build_program(w, route_t, x_rt if rnd else x_t, out_t, cores, fmt=a.fmt, noc=noc,
                                   pattern_b=bool(pb), act_round=bool(rnd), ne=ne)
            key = f"{noc}/w{per_bank}" + ("/patternB" if pb else "") + ("/rnd" if rnd else "") + f"/ne{ne}"
            ttnn.generic_op([w, route_t, x_rt if rnd else x_t, out_t], prog)
            ttnn.synchronize_device(mesh)
            outs = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out_t)]
            if ne == L.TOPK and not pb:
                results[key] = (outs, per_bank)
            if a.time:
                xx = x_rt if rnd else x_t
                fn = lambda: ttnn.generic_op([w, route_t, xx, out_t], prog)
                fn()
                ttnn.synchronize_device(mesh)
                reps, iters = 20, 10
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                try:
                    for _ in range(reps):
                        fn()
                finally:
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                t0 = time.perf_counter()
                for _ in range(iters):
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                us = (time.perf_counter() - t0) / (reps * iters) * 1e6
                ttnn.release_trace(mesh, tid)
                nbytes = ne * L.BANKS * L.expert_stride(a.fmt)
                print(f"RES time {a.fmt} {key}: {us:.2f} us/op, {nbytes / 1e6:.2f} MB/chip -> {nbytes / us / 1e3:.1f} GB/s "
                      f"(floor {nbytes / 512e3:.1f} us)", flush=True)
                # device wall clock of the last run (AICLK ticks, 1.35 GHz): t0 start, t1 prologue, t2 reads done,
                # t3 compute done, t4 written
                nw = L.BANKS * per_bank
                for chip, tt_ in enumerate(ttnn.get_device_tensors(out_t)):
                    tk = ttnn.to_torch(tt_).float()[32 : 32 + nw, :5].contiguous().view(torch.int32).long()
                    tk = tk - tk[:, 0].min()
                    f = lambda v: f"{float(v) / 1350:.2f}"
                    print(f"RES ticks {key} chip {chip}: span {f(tk[:, 4].max())} us | start skew {f(tk[:, 0].max())} | "
                          f"prologue max {f((tk[:, 1] - tk[:, 0]).max())} | reads done med/max {f(tk[:, 2].median())}/"
                          f"{f(tk[:, 2].max())} | compute done max {f(tk[:, 3].max())} | read stream med "
                          f"{f((tk[:, 2] - tk[:, 1]).median())} us -> {nbytes / 1e3 / max(1.0, float((tk[:, 2].max() - tk[:, 1].min())) / 1350):.0f} GB/s",
                          flush=True)
    finally:
        n_chips = mesh.get_num_devices()
        ttnn.close_mesh_device(mesh)

    w1s = [ckpt.mxfp4(f"{pre}experts.{int(e)}.w1") for e in ids]
    w2s = [ckpt.mxfp4(f"{pre}experts.{int(e)}.w2") for e in ids]
    full = 0
    with heartbeat("golden", every=30):
        gold = [X.golden_core_partials(w1s, w2s, wts, x.float(), chip) for chip in range(n_chips)]
    for noc, (outs, per_bank) in results.items():
        tot_g, tot_t = 0, 0
        nw = L.BANKS * per_bank
        for chip in range(n_chips):
            g = gold[chip].reshape(nw, -1, L.LATENT).sum(1)  # hidden tiles -> workers
            t = outs[chip][:nw]  # rows 32.. hold ticks
            tot_g, tot_t = tot_g + g.sum(0), tot_t + t.sum(0)
            print(f"RES {noc} chip {chip}: per-core PCC {pcc(t, g):.6f} rel {((t - g).norm() / g.norm()).item():.4e}")
        rel = ((tot_t - tot_g).norm() / tot_g.norm()).item()
        gain = float((tot_t * tot_g).sum() / (tot_g * tot_g).sum())
        print(f"RES {noc} routed latent (sum cores+chips): PCC {pcc(tot_t, tot_g):.6f} rel {rel:.4e} gain {gain:.5f}")


if __name__ == "__main__":
    main()
