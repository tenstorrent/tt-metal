"""The decode program with groups: rows that are consecutive tokens of one request must give the logits of one-row steps bit for
bit, and leave the same KV behind. Before every checked launch the same positions are written with wrong tokens (rejected drafts)."""
import json, os, sys, time
import numpy as np, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import generator as G
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

REF = os.path.expanduser("~/bringup-muse-opus56/work/ref/mid/")
N = 2420
# launches: groups of (first position, rows); tile and block boundaries, the start and the edge of the sliding window
CASES = [[(5, 16)], [(100, 16)], [(120, 16)], [(127, 16)], [(250, 8), (1000, 8)], [(380, 4), (508, 4), (639, 4), (1270, 4)], [(1530, 5), (1660, 3)],
         [(2040, 16)], [(2100, 7), (2174, 9)], [(2303, 16)], [(2400, 16)]]  # fmt: skip

if __name__ == "__main__":
    t = max(json.load(open(REF + "../texts_mid.json")), key=lambda t: len(t["ids"])); ids = np.array(t["ids"][:N + 1])
    want = sorted({p for c in CASES for a, n in c for p in range(a, a + n + 1)})
    mesh = open_mesh(); ok = True
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20)
        kv = [G.KV.allocate(mesh, 256) for _ in range(G.L.LAYERS)]
        kw = dict(**g.w, kv=kv, max_blocks=8192)
        v = G.Lane(mesh, 16, None, groups=True, **kw); one = G.Lane(mesh, 1, v.sampler, **kw)
        for l in (v, one):
            l.warmup()
        for l in (v, one):
            l.capture()
        nb = N // 128 + 1; table = np.zeros((16, 8192), np.int32); table[:, :nb] = 1 + np.random.default_rng(0).permutation(200)[:nb]
        one.set_table(table); v.set_table(table)

        def logits(lane, tok, pos, leaders=None):
            lane.load(tok, pos, leaders); o = lane.step(False); ttnn.event_synchronize(o.event)
            return lane.dec.host_logits(o.host, [i for i, p in enumerate(pos) if p >= 0]).numpy().copy()

        ref = {}
        for p in range(N):
            if p in want:
                ref[p] = logits(one, [ids[p]], [p])[0]
            else:
                one.load([ids[p]], [p]); o = one.step(True)
                if p % 64 == 0:
                    ttnn.event_synchronize(o.event)
        print("OUT reference done", len(ref), "positions; top-1 on the text", np.mean([ref[p].argmax() == ids[p + 1] for p in ref]), flush=True)
        for case in CASES:
            pos, lead = np.full(16, -1), list(range(16)); r = 0
            for a, n in case:
                for i in range(n):
                    pos[r + i], lead[r + i] = a + i, r
                r += n
            tok = np.where(pos >= 0, ids[np.maximum(pos, 0)], 0)
            bad = np.where(pos >= 0, (tok * 7 + 11) % 200000, 0)
            wrong = logits(v, bad, pos, lead); x = logits(v, tok, pos, lead)
            same = [bool(np.array_equal(x[i], ref[p])) for i, p in enumerate(pos) if p >= 0]
            differs = [bool(np.array_equal(wrong[i], ref[p])) for i, p in enumerate(pos) if p >= 0]
            after = [bool(np.array_equal(logits(one, [ids[a + n]], [a + n])[0], ref[a + n])) for a, n in case if a + n < N]
            err = max(np.abs(x[i] - ref[p]).max() for i, p in enumerate(pos) if p >= 0); good = all(same) and all(after) and not any(differs); ok &= good
            print(f"OUT {case}: {'ok' if good else 'WRONG'}; equal rows {sum(same)}/{len(same)}, max difference {err:.2e}, next token from the stored KV equal {after}", flush=True)
        v.load(tok, pos, lead); t0 = time.time(); hs = [v.step(True) for _ in range(60)]; ttnn.event_synchronize(hs[-1].event)
        print(f"OUT 16 rows of one request with the sampler: {(time.time() - t0) / 60 * 1e3:.2f} ms/step", flush=True)
        for l in (v, one):
            l.release()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
