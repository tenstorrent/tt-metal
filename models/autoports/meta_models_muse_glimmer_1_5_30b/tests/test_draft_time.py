"""Time of the drafter program from a trace, and where it goes. args: configurations (tests/test_draft.py), case [weights: rest,feed-forward,head,fidelity; several sets
divided by /] [NAME=value constructor options of Draft, comma separated]"""
import sys, time
import torch, ttnn
from safetensors.torch import load_file
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_draft import REF, Rig, check, golden, rows_of, verdict
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import draft as DR
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

GHZ = 1.35


def marks(dr, chip=0):
    w = dr.words()[chip][:, 1184:1376].reshape(len(dr.cores), 3, 64); at = lambda c: w[dr.cores.index(c)]
    st = torch.stack([at(c) for c in dr.st]); t0 = int(st[:, 1, 0].min()); us = lambda x: (((x - t0) & 0xFFFFFFFF).double() / (GHZ * 1000))
    say = lambda name, x: print(f"OUT     {name:<28} first {float(us(x).min()):8.1f}  last {float(us(x).max()):8.1f} us", flush=True)
    B, A, l = "B" in dr.stages, "A" in dr.stages, dr.layers
    say("K, V of layer 0 read", torch.stack([at(c)[0, 0] for c in dr.sd if at(c)[0, 0]])); say("K, V of layer 4 read", torch.stack([at(c)[0, 4] for c in dr.sd if at(c)[0, 4]]))
    if A:
        for i, n in ((1, "taps on the strips"), (2, "fc reduced"), (3, "context handed over")): say(n, st[:, 1, i])
        say("K, V of layer 0 complete", torch.stack([at(c)[1, 0] for c in dr.sd if at(c)[1, 0]]))
    if B:
        for k in range(l):
            if k in (0, l - 1):
                for i, n in enumerate(("x out", "hc out", "q, k, v out", "attention in", "y out", "F out", "down reduced")): say(f"layer {k} {n}", st[:, 1, 4 + 8 * k + i])
                for i, n in enumerate(("q in", "q out", "parts in", "attention out")): say(f"layer {k} prep: {n}", torch.stack([at(c)[1, 5 * k + i] for c in DR.PREP]))
                say(f"layer {k} SDPA done", torch.stack([at(c)[1, 1 + k] for c in dr.sd if at(c)[1, 1 + k]]))
            else: say(f"layer {k} x out", st[:, 1, 4 + 8 * k])
        i = 2 * A + 1; print("OUT     collector, layers 0 and 1:", [(n, round(float(us(at(DR.D.HUBS[1])[1, i + j])), 1)) for j, n in enumerate(["x", "hc", "q", "att", "y", "gc", "F"] * 2)])
    if dr.head is not None:
        say("head: h out", st[:, 1, 44]); say("head: maxima out", st[:, 1, 45]); o = [at(c) for r, c in enumerate(dr.owners[: dr.rows]) if r]
        for i, n in enumerate(("best tiles", "own list out", "lists in", "selector's operands", "done")): say(f"owners: {n}", torch.stack([x[1, i] for x in o]))
        say("walk done", at(DR.WALK)[1, 0][None])
    n = dr._segments(0)[0]; s = torch.stack([at(c)[0, : n + 1] for c in dr.st]); names = ["C"] * A + [t + str(k) for k in range(l) for t in "AM"] + ["T", "H"]; seg = dr._segments(12); nb = [seg[2 + 3 * i] * seg[3 + 3 * i] for i in range(seg[0])]
    print("OUT     weight streams issued, last core, us:", [round(float(us(s[8:, i]).max()), 1) for i in range(len(nb) + 1)], flush=True)


if __name__ == "__main__":
    cfgs, case = sys.argv[1].split(","), sys.argv[2]; sets = [tuple(x.split(",")) for x in sys.argv[3].split("/")] if len(sys.argv) > 3 else [("bfp8",) * 3]
    kw = {k: int(v) if v.isdigit() else v for k, v in (x.split("=") for x in (sys.argv[4].split(",") if len(sys.argv) > 4 else []))}
    ck = L.Checkpoint(); mesh = open_mesh(); res = []
    try:
        g = golden(case); ctx = load_file(f"{REF}tt_goldens/ctx_agent_requests.safetensors"); feats = load_file(f"{REF}fp32/agent_requests.safetensors")["feats"].float()
        for dt, c in ((d, c) for d in sets for c in cfgs):
            if c == cfgs[0]: rig = Rig(mesh, ck, dtypes=dt, rows=rows_of(case))
            dr = rig.draft(c, **kw); rig.load(g, ctx, feats, "A" not in c); dr.set_starts(rig.starts); dr.run(); ttnn.synchronize_device(mesh)
            t = ttnn.begin_trace_capture(mesh, cq_id=0); dr.run(); ttnn.end_trace_capture(mesh, t, cq_id=0)
            for n in (100, 100):
                t0 = time.perf_counter()
                for _ in range(n): ttnn.execute_trace(mesh, t, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh); ms = (time.perf_counter() - t0) / n * 1e3
            print(f"OUT {case} {c} {dt} {kw}: {ms:.3f} ms per launch, ring {dr.ring >> 10} KB of {dr.room >> 10}", flush=True); marks(dr)
            rig.load(g, ctx, feats, "A" not in c); ttnn.execute_trace(mesh, t, cq_id=0, blocking=True); res.append(check(rig, dr, c, g, ctx)); ttnn.release_trace(mesh, t)
    finally:
        close_mesh(mesh)
    print("OUT done"); sys.exit(verdict(res, 0.5))  # one case: the drafts after a first different one differ too (good builds 8-15 of 15)
