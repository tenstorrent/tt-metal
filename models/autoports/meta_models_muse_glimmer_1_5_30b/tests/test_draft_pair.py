"""The Drafters of 16 and of 8 rows beside each other, as two lanes hold them: one Shared, one cache, their four programs (A + B, B) in any
order. Exit code 1 unless every case is right (tests/test_draft.py, verdict), a program gives the same drafts and residual bit for bit
whatever ran before it, and rows one Drafter stored serve the other. Then ms per launch of each program from traces. args: [weights]"""
import random, sys, time
import torch, ttnn
from safetensors.torch import load_file
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_draft import REF, Rig, check, golden, rows_of, verdict
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import draft as DR
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

FULL, BLOCK = "AB5H", "B5H"
ORDER = [("c8.0", FULL), ("a16", FULL), ("d4.23", BLOCK), ("b16", BLOCK), ("d4.01", FULL), ("c8.1", FULL), ("c8", FULL), ("d4", BLOCK), ("e8.0", FULL), ("e8", FULL),
         ("e8.1", BLOCK), ("b16", FULL), ("c8.0", FULL), ("c8.0", FULL), ("d4", FULL), ("d4.23", BLOCK), ("a16", FULL), ("d4.01", FULL)]  # fmt: skip


def main(mesh, dt):
    ck = L.Checkpoint(); ctx = load_file(f"{REF}tt_goldens/ctx_agent_requests.safetensors"); feats = load_file(f"{REF}fp32/agent_requests.safetensors")["feats"].float()
    free = lambda: ttnn.get_memory_view(mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    a = Rig(mesh, ck, dtypes=dt); b = Rig(mesh, ck, dtypes=dt, rows=8, beside=a); rig = {16: a, 8: b}; f0 = free()
    shared = DR.Shared(mesh); lane = {R: DR.Drafter(mesh, r.w, shared=shared, **r.common()) for R, r in rig.items()}
    print(f"OUT persistent L1 per core of the two Drafters: {f0 - free()} B", flush=True)
    prog = {(R, c): p for R, x in lane.items() for c, p in ((FULL, x.full), (BLOCK, x.block))}
    res, seen, bad = [], {}, []

    def state(R, dr):
        rec = ttnn.to_torch(ttnn.get_device_tensors(dr.record)[0]).reshape(-1)[48 : 48 + R].tolist()
        return rec, dr.peek(rig[R].st, 464, 8 * R * 128)

    def once(case, cfg, launch=None, name=None, **kw):
        R = rows_of(case); r, dr, g = rig[R], prog[R, cfg], golden(case)
        r.load(g, ctx, feats, "A" not in cfg, **kw); lane[R].set_starts(r.starts); (launch or dr.run)(); ttnn.synchronize_device(mesh)
        print(f"OUT {name or case} {cfg}", flush=True); res.append(check(r, dr, cfg, g, ctx)); now = state(R, dr); old = seen.setdefault((case, cfg), now)
        if now[0] != old[0] or not torch.equal(now[1], old[1]):
            bad.append(f"{name or case} {cfg}"); print("OUT   DIFFERS from the first launch of this case", flush=True)

    for case, cfg in ORDER:
        once(case, cfg)
    print(f"OUT weight rings, KB: {({k: p.ring >> 10 for k, p in prog.items()})}", flush=True)

    # rows stored by one Drafter, used by the other: `check` compares the cache's rows with fp32 too ("A")
    for case, parts in (("c8", ("c8.0", "c8.1")), ("d4", ("d4.01", "d4.23"))):
        g = golden(case); a.load(g, ctx, feats, False); shared.set_starts(a.starts); lane[16].run(); ttnn.synchronize_device(mesh); blocks = [w[2] for w in a.where]; k = len(blocks) // 2
        for i, part in enumerate(parts):
            h = golden(part); b.load(h, ctx, feats, True, blocks_of=blocks[i * k : (i + 1) * k]); shared.set_starts(b.starts); lane[8].run_block(); ttnn.synchronize_device(mesh)
            print(f"OUT {part}: 8 rows' block on rows stored by 16", flush=True); res.append(check(b, lane[8].block, FULL, h, ctx))
    g = golden("b16"); b.load({k: g[k] for k in ("groups", "ids")}, ctx, feats, False); shared.set_starts(b.starts); lane[8].run(); ttnn.synchronize_device(mesh); blocks = [w[2] for w in b.where]
    a.load(g, ctx, feats, True, blocks_of=blocks); shared.set_starts(a.starts); lane[16].run_block(); ttnn.synchronize_device(mesh)
    print("OUT b16: 16 rows' block on rows stored by 8", flush=True); res.append(check(a, lane[16].block, FULL, g, ctx))

    trace = {}
    for k, p in prog.items():
        trace[k] = ttnn.begin_trace_capture(mesh, cq_id=0); p.run(); ttnn.end_trace_capture(mesh, trace[k], cq_id=0)
    go = lambda k: ttnn.execute_trace(mesh, trace[k], cq_id=0, blocking=False)
    for k in trace:
        for _ in range(2):
            t0 = time.perf_counter()
            for _ in range(100): go(k)
            ttnn.synchronize_device(mesh); ms = (time.perf_counter() - t0) * 10
        print(f"OUT {k[0]} rows {k[1]}: {ms:.3f} ms per launch", flush=True)
    rnd = random.Random(0); keys = list(trace)
    for _ in range(1000): go(rnd.choice(keys))
    ttnn.synchronize_device(mesh); print("OUT 1000 launches in random order", flush=True)
    for case, cfg in ORDER[:12]:
        for _ in range(rnd.randrange(4)): go(rnd.choice(keys))
        ttnn.synchronize_device(mesh); once(case, cfg, launch=lambda: go((rows_of(case), cfg)), name=f"{case} (trace)")
    for t in trace.values(): ttnn.release_trace(mesh, t)
    print(f"OUT {len(bad)} launches differ from the first one of their case: {bad}")
    return verdict(res) or int(bool(bad))


if __name__ == "__main__":
    mesh = open_mesh(); rc = 1
    try:
        rc = main(mesh, tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("bfp8",) * 3)  # the weights for which verdict's share of equal drafts is meant
    finally:
        close_mesh(mesh)
    print("OUT done"); sys.exit(rc)
