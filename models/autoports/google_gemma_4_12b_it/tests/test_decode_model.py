"""Full decode model: teacher-forced decode over a golden text from position 0 (B=1), logits vs the fp32 golden
logits (KL, top-1 per position bucket), then traced step timing at given contexts and batch sizes.
env: DM_TEXT (gpqa), DM_STEPS (all), DM_TIME ("1:4096,1:32768,16:4096" batch:context pairs; empty = skip),
DM_PROF (batch:context pairs run eagerly for the device profiler), DM_PROFT (one traced step, profiled)
"""
import json
import os
import sys
import time

import torch
from safetensors import safe_open

import ttnn
from models.autoports.google_gemma_4_12b_it.reference import accuracy as acc
from models.autoports.google_gemma_4_12b_it.tt import decode as dm
from models.autoports.google_gemma_4_12b_it.tt import kv_cache as kvc
from models.autoports.google_gemma_4_12b_it.tt.model_config import RING_EXTRA_KB

GOLD = "/home/ttuser/bringup-gemma4-12b-p300/goldens"


def use_bucket(M, B):
    """Bucket B with the other buckets' persistent L1 freed (as the generator does: one set of decode L1 at a time)."""
    for ob, obk in M.buckets.items():
        if ob != B and not getattr(obk, "l1_freed", False):
            M.free_bucket_l1(ob)
    if B in M.buckets and getattr(M.buckets[B], "l1_freed", False):
        return M.realloc_bucket_l1(B)
    return M.bucket(B)


def tables_for(mesh, B, ctx, cfg, share=False):
    """Block ids per group: user b of group g gets its own contiguous range (share: all users the same range, for
    timing only); returns (num_blocks, {group: tensor})."""
    ns = (ctx + kvc.SLIDING_BLOCK - 1) // kvc.SLIDING_BLOCK
    ng = (ctx + kvc.GLOBAL_BLOCK - 1) // kvc.GLOBAL_BLOCK
    # timing (share): sliding groups get real blocks only for the window's last slots, the rest the null block 0
    # (as vLLM frees blocks that left the window); a 262144 context then needs ~1.1K blocks instead of ~21K
    live = cfg.window // kvc.SLIDING_BLOCK + 4 if share else ns
    nxt = 1
    host = {}
    for g in range(6):
        n = ng if g == 5 else ns
        k = n if g == 5 else min(n, live)
        t = torch.zeros(B, n, dtype=torch.int32)
        for b in range(B):
            t[b, n - k :] = torch.arange(nxt, nxt + k)
            if not share or b == B - 1:
                nxt += k
        host[g] = t
    dev = {
        g: ttnn.from_torch(
            t,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        for g, t in host.items()
    }
    # the stock paged_update_cache requires table width <= pool blocks (a served 262144 pool has >= 4100 blocks)
    return max(nxt, max(t.shape[1] for t in host.values()) + 1), dev


def main():
    text = os.environ.get("DM_TEXT", "gpqa")
    steps = os.environ.get("DM_STEPS", "")
    timing = os.environ.get("DM_TIME", "1:4096,1:32768,16:4096")
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    ring_kb = int(os.environ.get("DM_RING_EXTRA_KB", str(RING_EXTRA_KB)))  # kernel-config ring growth (served: 32)
    # the ring is the L1 between KERNEL_CONFIG and the worker L1 region: default 69 KB (bh_hal_tensix.cpp)
    kw = {"worker_l1_size": ttnn.get_max_worker_l1_unreserved_size() - ((69 + ring_kb) << 10)} if ring_kb else {}
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=256 << 20, **kw)
    try:
        t0 = time.time()
        wdt = {"bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}[os.environ.get("DM_WDTYPE", "bfp8")]
        tspec = os.environ.get("DM_TIME", "1:4096,1:32768,16:4096")
        maxctx = max([32768] + [int(v.split(":")[1]) for v in tspec.split(",") if v])
        M = dm.DecodeModel(mesh, max_pos=maxctx + 1024, wdtype=wdt)
        print(f"load {time.time()-t0:.0f}s (layers {M.load_s[0]:.0f}s, rest {M.load_s[1]:.0f}s)", flush=True)
        cfg = M.cfg
        if text:
            f = safe_open(f"{GOLD}/{text}.safetensors", "pt")
            ids = f.get_tensor("ids")
            role = torch.tensor(json.load(open(f"{GOLD}/{text}.json"))["role"])
            S = ids.shape[0] if not steps else min(int(steps), ids.shape[0])
            # DM_TEXT_B=B: the B-user bucket, every user its own cache pages and the same tokens; user 0 is scored
            # and every other user's logits must equal it (batch invariance; preloads that L1 placement can break)
            TB = int(os.environ.get("DM_TEXT_B", "1"))
            nb, tabs = tables_for(mesh, TB, S + 64, cfg)
            cache = kvc.allocate(mesh, nb, cfg)
            bk = M.bucket(TB)
            out = torch.zeros(S, cfg.vocab)
            worst = 0.0
            t1 = time.time()
            for p in range(S):
                M.set_inputs(bk, [int(ids[p])] * TB, [p] * TB)
                M.step(bk, cache, tabs, sample=False)
                lg = M.logits_host(bk)
                out[p] = lg[0]
                if TB > 1:
                    worst = max(worst, float((lg[1:TB].float() - lg[0:1].float()).abs().max()))
            print(f"teacher-forced {S} steps {time.time()-t1:.0f}s", flush=True)
            if TB > 1:
                print(f"batch {TB}: max |logit(user b) - logit(user 0)| over steps = {worst:.6f}", flush=True)
            ref = f.get_tensor("logits")[:S].float()
            rep = acc.compare_logits(out, ref, role=role, offset=0)
            print(acc.format_report(rep), flush=True)
            # greedy agreement with the golden's next tokens on model-written rows
            nxt = ids[1 : S + 1]
            m = role[1 : S + 1] == 1
            print(
                f"device argmax == written token on model rows: {(out[: len(nxt)].argmax(-1)[m[: len(nxt)]] == nxt[m[: len(nxt)]]).float().mean():.4f}"
                f" (ref argmax: {(ref[: len(nxt)].argmax(-1)[m[: len(nxt)]] == nxt[m[: len(nxt)]]).float().mean():.4f})",
                flush=True,
            )
            cache.deallocate()
        for spec in [s for s in timing.split(",") if s]:
            B, ctx = (int(v) for v in spec.split(":"))
            nb, tabs = tables_for(mesh, B, ctx + 256, cfg, share=True)
            cache = kvc.allocate(mesh, nb, cfg)
            bk = use_bucket(M, B)
            M.set_inputs(bk, [1] * B, [ctx - 1] * B)
            M.step(bk, cache, tabs)
            M.set_inputs(bk, [1] * B, [ctx - 1] * B)
            n = 16
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            for _ in range(n):
                M.step(bk, cache, tabs)
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            M.set_inputs(bk, [1] * B, [ctx - n - 1] * B)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            M.set_inputs(bk, [1] * B, [ctx - n - 1] * B)
            ts = []
            for _ in range(3):
                t = time.perf_counter()
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                ts.append((time.perf_counter() - t) / n)
                M.set_inputs(bk, [1] * B, [ctx - n - 1] * B)
            ttnn.release_trace(mesh, tid)
            pl = os.environ.get("GEMMA4_P4_PROF_LAYER")
            if pl:
                from models.autoports.google_gemma_4_12b_it.tests.test_post_attn import show_prof

                for di, pt in enumerate(ttnn.get_device_tensors(M.layers[int(pl)].p4prof)):
                    print(f"  P4 stamps layer {pl} chip {di}:")
                    show_prof(ttnn.to_torch(pt).to(torch.int64) & 0xFFFFFFFF, 221e-6)
            ms = sorted(ts)[1] * 1e3
            print(f"TIME B={B} ctx={ctx}: {ms:.2f} ms/step  {B/ms*1e3:.1f} tok/s total", flush=True)
            cache.deallocate()
            for t in tabs.values():
                ttnn.deallocate(t)
        # DM_PROF="B:ctx[,B:ctx]": eager steps for the device profiler (run under `python -m tracy -r -p`); the
        # profiler buffer is read after every step so no zones are dropped
        for spec in [s for s in os.environ.get("DM_PROF", "").split(",") if s]:
            B, ctx = (int(v) for v in spec.split(":"))
            nb, tabs = tables_for(mesh, B, ctx + 256, cfg, share=True)
            cache = kvc.allocate(mesh, nb, cfg)
            bk = use_bucket(M, B)
            for j in range(3):
                M.set_inputs(bk, [1] * B, [ctx - 3 + j] * B)
                M.step(bk, cache, tabs)
                ttnn.synchronize_device(mesh)
                ttnn.ReadDeviceProfiler(mesh)
            print(f"PROF B={B} ctx={ctx}: 3 eager steps", flush=True)
            cache.deallocate()
            for t in tabs.values():
                ttnn.deallocate(t)
        # DM_PROFT="B:ctx[,...]": one traced step replayed under the device profiler (timeline of the real step; cores
        # keep ~125 zones per RISC, so later layers' zones may be dropped: read the first layers)
        for spec in [s for s in os.environ.get("DM_PROFT", "").split(",") if s]:
            B, ctx = (int(v) for v in spec.split(":"))
            nb, tabs = tables_for(mesh, B, ctx + 256, cfg, share=True)
            cache = kvc.allocate(mesh, nb, cfg)
            bk = M.bucket(B)
            M.set_inputs(bk, [1] * B, [ctx - 2] * B)
            M.step(bk, cache, tabs)
            M.set_inputs(bk, [1] * B, [ctx - 1] * B)
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            M.step(bk, cache, tabs)
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ttnn.synchronize_device(mesh)
            ttnn.ReadDeviceProfiler(mesh)
            M.set_inputs(bk, [1] * B, [ctx - 1] * B)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            ttnn.synchronize_device(mesh)
            ttnn.ReadDeviceProfiler(mesh)
            ttnn.release_trace(mesh, tid)
            print(f"PROFT B={B} ctx={ctx}: 1 traced step", flush=True)
            cache.deallocate()
            for t in tabs.values():
                ttnn.deallocate(t)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    sys.exit(main())
