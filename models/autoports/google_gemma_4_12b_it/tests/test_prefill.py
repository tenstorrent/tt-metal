"""Prefill tests (run each through scripts/devjob.sh).

  python tests/test_prefill.py layers  [--layers 0,1,5] [--text NAME|--selfref N]   per-layer vs fp32 (PCC, gain)
  python tests/test_prefill.py logits  [--text NAME]                                  48 layers, KL/top-1 vs fp32
  python tests/test_prefill.py chunked                                                continuation == one-shot
  python tests/test_prefill.py timing  [--lens 128,4096,32768]                        seconds, FPU utilization
  python tests/test_prefill.py build   [--layers ...]                                  build the weight cache only
  python tests/test_prefill.py prof    [--len 256]   one short chunk (served path: traced) timed, and with
                                       PF_PROF=1 run once eager + once traced for the device profiler (python -m tracy)
"""
import argparse
import json
import os
import sys
import time

import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, HERE)

from models.autoports.google_gemma_4_12b_it.tt import prefill as P  # noqa: E402
from models.autoports.google_gemma_4_12b_it.tt.kv_cache import allocate, vllm_layer_groups  # noqa: E402
from models.autoports.google_gemma_4_12b_it.tt.model_config import WORKER_L1_SIZE, Gemma4Config  # noqa: E402

GOLD = "/home/ttuser/bringup-gemma4-12b-p300/goldens"
OUT = "/home/ttuser/bringup-gemma4-12b-p300/logs/prefill"
os.makedirs(OUT, exist_ok=True)
CFG = Gemma4Config()


def open_mesh():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    return ttnn.open_mesh_device(
        ttnn.MeshShape(1, 2), l1_small_size=24576, trace_region_size=64 << 20, worker_l1_size=WORKER_L1_SIZE
    )


def to_host(t, mesh, check_replicas=True):
    x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
    n = x.shape[0] // 2
    if check_replicas:
        d = (x[:n] - x[n:]).abs().max().item()
        if d != 0:
            print(f"  WARNING replicas differ by {d}")
    return x[:n]


def tables_for(sim_rows, width=4096):
    from vllm_tables import VllmBlockSim

    return VllmBlockSim.per_layer_tables([sim_rows], width, vllm_layer_groups(CFG))


def selfref_text(n):
    """n token ids of natural text (python source + prose), for when goldens are absent."""
    from ref_model import SNAP
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SNAP)
    src = open(os.path.join(MODEL, "reference", "make_goldens.py")).read()
    src += open(os.path.join(MODEL, "serving", "PLUGIN_CONTRACT.md")).read()
    ids = tok(src, add_special_tokens=True).input_ids
    assert len(ids) >= n, len(ids)
    return torch.tensor(ids[:n])


def load_gold(name, keys):
    if name.startswith("selfref"):
        from safetensors import safe_open

        with safe_open(f"{OUT}/{name}.safetensors", "pt") as f:
            out = {k: f.get_tensor(k) for k in keys}
        out["role"] = None
        return out
    from accuracy import load_golden

    return load_golden(name, keys=keys)


# --------------------------------------------------------------------------------------------- per-layer
def run_layers(args):
    from accuracy import compare_hidden

    layers = [int(x) for x in args.layers.split(",")]
    if args.text:
        g = load_gold(args.text, ["ids"] + [f"layer{i}.{s}" for i in layers for s in ("in", "out")])
        ids = g["ids"]
        ref_in = {i: g[f"layer{i}.in"] for i in layers}
        ref_out = {i: g[f"layer{i}.out"] for i in layers}
    else:
        from ref_model import RefModel

        ids = selfref_text(args.selfref)
        need = list(range(max(layers) + 1))
        m = RefModel(layers=need)
        ref_in, ref_out = {}, {}
        with torch.no_grad():
            h = m.embed(ids)
            cache = m.new_cache()
            for i in need:
                if i in layers:
                    ref_in[i] = h.clone()
                h = m.layer(i, h, cache, 0)
                if i in layers:
                    ref_out[i] = h.clone()
        del m
    S = len(ids)
    print(f"text {args.text or 'selfref'} S={S} layers {layers}", flush=True)
    mesh = open_mesh()
    try:
        pm = P.PrefillModel(mesh, layers=layers, load_embedding=False, **pm_kwargs(args))
        from vllm_tables import VllmBlockSim

        res = {}
        for mode in args.modes.split(","):
            cache = allocate(mesh, 512)
            sim = VllmBlockSim(512)
            # mode "one": one chunk call per layer (whole text); "split": two calls, the second starting at s1
            # (unaligned, crosses the window when S > 1024+s1-...) feeding the same reference inputs
            splits = [(0, S)] if mode == "one" else [(0, args.split), (args.split, S)]
            outs = {i: [] for i in layers}
            for s0, e in splits:
                rows = sim.step("r", s0, e - s0)
                tabs = tables_for(rows)
                row_tables = {g: tabs[i][0] for i, (g, _) in enumerate(vllm_layer_groups(CFG))}
                for a, s, ee, Sp in pm.plan_row(s0, e):
                    for i in layers:
                        xin = torch.zeros(1, 1, Sp, CFG.hidden)
                        xin[0, 0, : ee - a] = ref_in[i][a:ee]
                        x = ttnn.from_torch(
                            xin,
                            dtype=pm.res_dt,
                            layout=ttnn.TILE_LAYOUT,
                            device=mesh,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                        )
                        y = pm.forward_chunk(None, cache, row_tables, a, s, x=x, layers=[i])
                        outs[i].append(to_host(y, mesh)[0, 0, s - a : ee - a])
                        ttnn.deallocate(y)
            for i in layers:
                o = torch.cat(outs[i])
                r = compare_hidden(o, ref_out[i])
                # error relative to the layer's own update (out - in), the part the layer computes
                d = compare_hidden(o - ref_in[i], ref_out[i] - ref_in[i])
                res[f"{mode}.{i}"] = {"out": r, "delta": d}
                print(
                    f"[{mode}] layer {i:2d} {'G' if CFG.is_global(i) else 'S'}: pcc {r['pcc']:.6f} gain {r['gain']:.5f} "
                    f"relL2 {r['rel_l2']:.2e} rowpcc_min {r['row_pcc_min']:.5f} | update: pcc {d['pcc']:.5f} "
                    f"gain {d['gain']:.4f} relL2 {d['rel_l2']:.3e}",
                    flush=True,
                )
            cache.deallocate()
        json.dump(res, open(f"{OUT}/layers_{args.text or 'selfref'}_{args.fid}.json", "w"), indent=1)
    finally:
        ttnn.close_mesh_device(mesh)


FID = {"hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi, "hifi4": ttnn.MathFidelity.HiFi4}


# --------------------------------------------------------------------------------------------- chained per-layer drift
def run_chain(args):
    from accuracy import compare_hidden, compare_logits, format_report

    name = args.text
    g = load_gold(name, ["ids", "logits"] + [f"layer{i}.out" for i in range(48)])
    ids = g["ids"][: args.len] if args.len else g["ids"]
    S = len(ids)
    mesh = open_mesh()
    try:
        pm = P.PrefillModel(mesh, **pm_kwargs(args))
        from vllm_tables import VllmBlockSim

        lm = torch.cat([P.W.lm_head(CFG, 0), P.W.lm_head(CFG, 1)], 1)
        for kvd in args.kvdtypes.split(","):
            print(f"--- kv cache dtype {kvd}", flush=True)
            cache = allocate(mesh, 512, dtype=WDT[kvd])
            sim = VllmBlockSim(512)
            rows = sim.step("r", 0, S)
            tabs = tables_for(rows)
            row_tables = {gg: tabs[i][0] for i, (gg, _) in enumerate(vllm_layer_groups(CFG))}
            ((a, s0, e, Sp),) = pm.plan_row(0, S)
            cid = torch.zeros(Sp, dtype=torch.int64)
            cid[:S] = ids
            ctx = pm._chunk_ctx(cache, row_tables, 0, 0, Sp)
            x = pm._res(pm.embed(cid))
            for i in range(48):
                xn = pm.layer_forward(i, x, ctx)
                ttnn.deallocate(x)
                x = xn
                if args.rows or i % 6 == 5 or i == 47:
                    h = to_host(x, mesh, False)[0, 0, :S]
                    ref = g[f"layer{i}.out"][:S]
                    r = compare_hidden(h, ref)
                    print(
                        f"chain layer {i:2d}: pcc {r['pcc']:.6f} gain {r['gain']:.5f} relL2 {r['rel_l2']:.3e} "
                        f"rowpcc_min {r['row_pcc_min']:.5f}",
                        flush=True,
                    )
                    if args.rows:
                        ac, bc = h - h.mean(-1, keepdim=True), ref - ref.mean(-1, keepdim=True)
                        rp = (ac * bc).sum(-1) / (ac.norm(dim=-1) * bc.norm(dim=-1) + 1e-30)
                        worst = rp.argsort()[:6].tolist()
                        print("    worst rows", [(j, round(rp[j].item(), 4)) for j in worst], flush=True)
            pm._free_ctx(ctx)
            ttnn.deallocate(x)
            lg = torch.cat([P.host_logits(h[j : j + 256], CFG, lm) for j in range(0, S, 256)])
            rep = compare_logits(lg, g["logits"][:S], role=g.get("role"))
            print(f"== {name} fid={args.fid} w={args.wdtype} kv={kvd}\n" + format_report(rep), flush=True)
            cache.deallocate()
    finally:
        ttnn.close_mesh_device(mesh)


def pm_kwargs(args):
    kw = dict(chunk=args.chunk, mm_fidelity=FID[args.fid], weight_dtype=WDT[args.wdtype])
    kw["residual_fp32"] = args.res_fp32
    if args.sdpa_acc:
        kw["sdpa_fp32_acc"] = {k: bool(int(v)) for k, v in (x.split("=") for x in args.sdpa_acc.split(","))}
    if args.sdpa_chunks:  # sliding=256x256,global=128x128
        kw["sdpa_chunks"] = {
            k: tuple(int(t) for t in v.split("x")) for k, v in (x.split("=") for x in args.sdpa_chunks.split(","))
        }
    return kw


WDT = {"bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}


# --------------------------------------------------------------------------------------------- full model helpers
def run_prompt(pm, mesh, ids, cache, sim, rid, segments, all_rows=False):
    """Prefill ids in segments [(s,e)], vLLM-style tables. Returns last-token hidden per segment (host)
    or, with all_rows, the hidden states of every new row (host) for the logits test."""
    outs = []
    for s, e in segments:
        rows = sim.step(rid, s, e - s)
        tabs = tables_for(rows)
        if all_rows:
            row_tables = {g: tabs[i][0] for i, (g, _) in enumerate(vllm_layer_groups(CFG))}
            hs = []
            for a, s0, ee, Sp in pm.plan_row(s, e):
                cid = torch.zeros(Sp, dtype=torch.int64)
                cid[: ee - a] = ids[a:ee]
                x = pm.forward_chunk(cid, cache, row_tables, a, s0)
                hs.append(to_host(x, mesh)[0, 0, s0 - a : ee - a])
                ttnn.deallocate(x)
            outs.append(torch.cat(hs))
        else:
            o = pm.prefill_forward(ids[None], [s], [e], tabs, cache)
            outs.append(to_host(o, mesh)[:1])
            ttnn.deallocate(o)
    return outs


def run_logits(args):
    from accuracy import compare_logits, format_report

    names = args.text.split(",")
    mesh = open_mesh()
    try:
        pm = P.PrefillModel(mesh, **pm_kwargs(args))
        from vllm_tables import VllmBlockSim

        lm = torch.cat([P.W.lm_head(CFG, 0), P.W.lm_head(CFG, 1)], 1)
        for name in names:
            g = load_gold(name, ["ids", "logits"])
            ids = g["ids"]
            S = len(ids)
            cache = allocate(mesh, 512)
            sim = VllmBlockSim(512)
            t = time.time()
            (h,) = run_prompt(pm, mesh, ids, cache, sim, "r", [(0, S)], all_rows=True)
            print(f"{name}: S={S} prefill+readback {time.time()-t:.1f}s", flush=True)
            lg = torch.cat([P.host_logits(h[j : j + 256], CFG, lm) for j in range(0, S, 256)])
            rep = compare_logits(lg, g["logits"][:S], role=g["role"])
            print(f"== {name} ({args.fid})\n" + format_report(rep), flush=True)
            torch.save({"kl": rep["_kl_rows"], "top1": lg.argmax(-1)}, f"{OUT}/logits_{name}_{args.fid}.pt")
            cache.deallocate()
    finally:
        ttnn.close_mesh_device(mesh)


# --------------------------------------------------------------------------------------------- chunked == one-shot
def run_chunked(args):
    lm = torch.cat([P.W.lm_head(CFG, 0), P.W.lm_head(CFG, 1)], 1)
    S = args.len or 3000
    ids = selfref_text(S)
    mesh = open_mesh()
    try:
        pm = P.PrefillModel(mesh, **pm_kwargs(args))
        from vllm_tables import VllmBlockSim

        cache = allocate(mesh, 1024)
        sim = VllmBlockSim(1024)
        # reference: one call (internally chunked by pm.chunk)
        cases = {
            "oneshot": [(0, S)],
            # unaligned cuts, the second resumes with a prefix > window, the third with a prefix > window + chunk
            "split3": [(0, 1100), (1100, 2601), (2601, S)],
            "aligned": [(0, 2048), (2048, S)],
            "tiny": [(0, S - 3), (S - 3, S - 1), (S - 1, S)],
        }
        last = {}
        for k, segs in cases.items():
            t = time.time()
            outs = run_prompt(pm, mesh, ids, cache, sim, k, segs)
            sim.free(k)
            last[k] = outs
            print(f"{k}: segments {segs} {time.time()-t:.1f}s", flush=True)
        # compare the last token logits of every segment end with the one-shot run of the prefix
        ref_full = {}
        for k, segs in cases.items():
            for (s, e), h in zip(segs, last[k]):
                if e not in ref_full:
                    o = run_prompt(pm, mesh, ids, cache, sim, f"ref{e}", [(0, e)])
                    sim.free(f"ref{e}")
                    ref_full[e] = o[0]
                a = P.host_logits(h, CFG, lm)
                b = P.host_logits(ref_full[e], CFG, lm)
                lp, lq = torch.log_softmax(b, -1), torch.log_softmax(a, -1)
                kl = (lp.exp() * (lp - lq)).sum().item()
                print(
                    f"{k} end={e}: KL(oneshot||chunked) {kl:.3e} top1 {a.argmax().item()} vs {b.argmax().item()} "
                    f"hidden maxdiff {(h - ref_full[e]).abs().max().item():.3e}",
                    flush=True,
                )
        cache.deallocate()
    finally:
        ttnn.close_mesh_device(mesh)


# --------------------------------------------------------------------------------------------- timing
def aiclk():
    import subprocess

    try:
        d = json.loads(subprocess.run(["tt-smi", "-s"], capture_output=True, text=True, timeout=60).stdout)
        return [x.get("telemetry", {}).get("aiclk") for x in d["device_info"]]
    except Exception as e:  # noqa
        return str(e)[:100]


def run_timing(args):
    import threading

    sys.path.insert(0, os.path.join(MODEL, "scripts"))
    import roofline

    lens = [int(x) for x in args.lens.split(",")]
    step = args.step
    mesh = open_mesh()
    try:
        pm = P.PrefillModel(mesh, **pm_kwargs(args))
        from vllm_tables import VllmBlockSim

        L = max(lens)
        nb = (L + args.suffix) // 256 + 5 * ((1024 + step) // 64 + 2) + 64
        cache = allocate(mesh, nb)
        print(f"cache blocks {nb} = {cache.bytes_per_device()/2**30:.2f} GiB/device, scheduler step {step}", flush=True)

        def one(L, ids, timer_on):
            sim = VllmBlockSim(nb)
            pm.timer = P.Timer(mesh, timer_on)
            clk = {}
            th = threading.Thread(target=lambda: (time.sleep(min(2.0, 0.3 + L / 1e5)), clk.setdefault("c", aiclk())))
            ttnn.synchronize_device(mesh)
            t = time.perf_counter()
            th.start()
            for s in range(0, L, step):
                e = min(L, s + step)
                rows = sim.step("r", s, e - s)
                tabs = tables_for(rows, width=max(4096, L // 64 + 1))
                o = pm.prefill_forward(ids[None], [s], [e], tabs, cache)
                ttnn.deallocate(o)
            ttnn.synchronize_device(mesh)
            dt = time.perf_counter() - t
            th.join()
            if args.suffix:  # a short continuation at start=L on the cached prefix (served agent turn)
                ids2 = torch.cat([ids, torch.randint(100, 200000, (args.suffix,))])
                for rep2 in range(2):
                    rows = sim.step("r", L + rep2 * args.suffix, args.suffix) if rep2 == 0 else rows
                    tabs = tables_for(rows, width=max(4096, (L + args.suffix) // 64 + 1))
                    ttnn.synchronize_device(mesh)
                    t2 = time.perf_counter()
                    o = pm.prefill_forward(ids2[None], [L], [L + args.suffix], tabs, cache)
                    ttnn.synchronize_device(mesh)
                    d2 = time.perf_counter() - t2
                    ttnn.deallocate(o)
                print(f"   suffix {args.suffix} tokens at start {L}: {d2:.3f}s", flush=True)
            return dt, clk.get("c")

        for L in lens:
            ids = torch.randint(100, 200000, (L,))
            reps = ["warm", "run"] if L <= 32768 else ["run"]
            if args.parts and L <= args.parts_max:
                reps.append("parts")
            for rep in reps:
                dt, clk = one(L, ids, rep == "parts")
                fl16 = roofline.fpu_floor_s(L, 16)
                fl32 = roofline.fpu_floor_s(L, 32)
                print(
                    f"L={L} {rep}: {dt:.3f}s {L/dt:.0f} tok/s | FPU floor HiFi2 {fl32:.3f}s (util {fl32/dt:.3f}) "
                    f"LoFi {fl16:.3f}s (util {fl16/dt:.3f}) aiclk {clk}",
                    flush=True,
                )
                if rep == "parts":
                    tot = sum(pm.timer.t.values())
                    for k2, v in sorted(pm.timer.t.items(), key=lambda kv: -kv[1]):
                        print(f"   {k2:22s} {v:8.3f}s {100*v/tot:5.1f}%  n={pm.timer.n[k2]}", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


def run_prof(args):
    """A short chunk as served (warmup, captured trace, replay): wall time per replay; under the device profiler one
    eager chunk (op names, device durations) then one replay (timeline)."""
    S = args.len or 256
    mesh = open_mesh()
    try:
        pm = P.PrefillModel(mesh, **pm_kwargs(args))
        cache = allocate(mesh, 64)
        tables = {g: torch.zeros(pm.max_pos // P.SLIDING_BLOCK, dtype=torch.int32) for g in range(6)}
        pm.warmup(cache, max_chunk=S)
        prof = os.environ.get("PF_PROF") == "1"
        ids = torch.randint(100, 200000, (S,))
        A = args.start  # chunk start (eager profile only): attention then reads A + S positions of (garbage) cache
        if prof:  # layer by layer, reading the profiler after each (cores keep ~125 zones per RISC)
            x = pm._res(pm.embed(ids))
            for i in pm.layers:
                xn = pm.forward_chunk(ids, cache, tables, A, A, x=x, layers=[i], e=A + S)
                ttnn.deallocate(x)
                x = xn
                ttnn.synchronize_device(mesh)
                ttnn.ReadDeviceProfiler(mesh)
            ttnn.deallocate(x)
            print("PROF eager chunk done", flush=True)
            if A:
                return
        n = pm.capture_traces(cache, sizes=(S,), offsets=(0,))
        tid = pm.traces[pm.trace_key(S, 0, 0)]
        print(f"captured {n}", flush=True)
        reps = 1 if prof else 10
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        t = time.perf_counter()
        for _ in range(reps):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        dt = (time.perf_counter() - t) / reps
        print(f"S={S} traced chunk: {dt*1e3:.2f} ms/replay ({reps} replays)", flush=True)
        if prof:
            ttnn.ReadDeviceProfiler(mesh)
    finally:
        ttnn.close_mesh_device(mesh)


def run_build(args):
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    mesh = open_mesh()
    try:
        t = time.time()
        P.PrefillModel(mesh, layers=layers, load_embedding=args.embed)
        print(f"built in {time.time()-t:.0f}s", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--layers", default="0,5")
    ap.add_argument("--text", default="")
    ap.add_argument("--selfref", type=int, default=1400)
    ap.add_argument("--modes", default="one,split")
    ap.add_argument("--split", type=int, default=1100)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--fid", default="hifi2")
    ap.add_argument("--wdtype", default="bfp8")
    ap.add_argument("--kvdtypes", default="bfp8")
    ap.add_argument("--sdpa-acc", default="")
    ap.add_argument("--res-fp32", action="store_true")
    ap.add_argument("--sdpa-chunks", default="")
    ap.add_argument("--len", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--lens", default="128,4096,32768")
    ap.add_argument("--parts", action="store_true")
    ap.add_argument("--rows", action="store_true")
    ap.add_argument("--parts-max", type=int, default=32768)
    ap.add_argument("--step", type=int, default=8192)
    ap.add_argument("--suffix", type=int, default=0)
    ap.add_argument("--embed", action="store_true")
    a = ap.parse_args()
    {
        "layers": run_layers,
        "logits": run_logits,
        "chunked": run_chunked,
        "timing": run_timing,
        "chain": run_chain,
        "build": run_build,
        "prof": run_prof,
    }[a.what](a)
