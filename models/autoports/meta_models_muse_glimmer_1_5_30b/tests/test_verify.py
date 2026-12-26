"""The decode program with groups: rows that are consecutive tokens of one request must give the logits of one-row steps bit for
bit, and leave the same KV behind. Before every checked launch the same positions are written with wrong tokens (rejected drafts).
LONG: the same at positions up to 1M, over tables that repeat the text's blocks, with the last blocks of every group its own.
A negative number of rows: the group has 16 or 8 rows, the ones behind are idle (fewer drafts).
Every group of a launch is a request of its own, with its own copy of the text's KV: groups of one launch never share blocks."""
import json, os, sys, time
import numpy as np, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import generator as G
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.sampling_ref import RowParams
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.spec import Accept, MASK_TOKEN
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

REF = os.path.expanduser("~/bringup-muse-opus56/work/ref/mid/")
N = 2420
# launches: groups of (first position, rows); tile and block boundaries, the start and the edge of the sliding window
CASES = [[(5, 16)], [(100, 16)], [(120, 16)], [(127, 16)], [(250, 8), (1000, 8)], [(380, 4), (508, 4), (639, 4), (1270, 4)], [(1530, 5), (1660, 3)],
         [(2040, 16)], [(2100, 7), (2174, 9)], [(2303, 16)], [(2400, 16)],
         [(5, 2), (127, 2), (255, 2), (1023, 2), (1500, 2), (2047, 2), (2175, 2), (2300, 2)], [(31, 2), (62, 2), (95, 2), (126, 2), (2046, 2)]]  # fmt: skip
LONG = [[(8180, 16)], [(8192, 16)], [(8310, 16)], [(20000, -11)], [(32760, 16)], [(40000, 8), (8185, 8)], [(70000, -5), (3000, 8)], [(131060, 16)], [(131072 + 57, 16)],
        [(300000, 4), (300095, 4), (12345, 4), (77, 4)], [(1048560 - 9, 16)],
        [(8191, 2), (8255, 2), (12287, 2), (32767, 2), (40000, 2), (65535, 2), (131071, 2), (200, 2)], [(300031, 2), (90, 2), (8190, 2), (262143, 2), (524287, 2), (9999, -1), (77, 2), (1048573, 2)]]  # fmt: skip
SHORT_IDLE = [[(20, -6)], [(60, -3), (1000, 8)], [(2040, -13)]]

if __name__ == "__main__":
    t = max(json.load(open(REF + "../texts_mid.json")), key=lambda t: len(t["ids"])); ids = np.array(t["ids"][:N + 1])
    want = sorted({p for c in CASES for a, n in c for p in range(a, a + n + 1)})
    mesh = open_mesh(); ok = True
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20)
        kv = [G.KV.allocate(mesh, 256) for _ in range(G.L.LAYERS)]
        kw = dict(**g.w, kv=kv, max_blocks=8192)
        v = G.Lane(mesh, 16, None, groups=True, **kw); one = G.Lane(mesh, 1, v.sampler, **kw)
        acc = Accept(mesh, v.dec, v.sampler, G.SAMPLER_HUB)  # before the programs: they take the L1 that is left
        for l in (v, one):
            l.warmup()
        acc.run()  # its program, too, is built before the traces
        for l in (v, one):
            l.capture()
        nb = N // 128 + 1; blocks = 1 + np.random.default_rng(0).permutation(200)[:8 * nb].reshape(8, nb)  # a copy per group
        copies = np.zeros((16, 8192), np.int32); copies[:8, :nb] = blocks
        def tables(sizes):  # rows of group i use copy i
            t = np.zeros((16, 8192), np.int32); t[:, :nb] = blocks[0]; r = 0
            for i, n in enumerate(sizes):
                t[r : r + n, :nb] = blocks[i]; r += n
            v.set_table(t)
        def use(i):
            t = np.zeros((16, 8192), np.int32); t[:, :nb] = blocks[i]; one.set_table(t)

        def logits(lane, tok, pos, leaders=None):
            lane.load(tok, pos, leaders); o = lane.step(False); ttnn.event_synchronize(o.event)
            return lane.dec.host_logits(o.host, [i for i, p in enumerate(pos) if p >= 0]).numpy().copy()

        ref = {}
        use(0); v.set_table(copies)
        for p in range(N):  # eight rows write the eight copies; the logits are the one-row lane's
            v.load([ids[p]] * 8 + [0] * 8, [p] * 8 + [-1] * 8, list(range(16))); o = v.step(True)
            if p in want:
                ref[p] = logits(one, [ids[p]], [p])[0]
            elif p % 64 == 0:
                ttnn.event_synchronize(o.event)
        print("OUT reference done", len(ref), "positions; top-1 on the text", np.mean([ref[p].argmax() == ids[p + 1] for p in ref]), flush=True)
        for case in CASES:
            pos, lead = np.full(16, -1), list(range(16)); r = 0
            for a, n in case:
                for i in range(n):
                    pos[r + i], lead[r + i] = a + i, r
                r += n
            tok = np.where(pos >= 0, ids[np.maximum(pos, 0)], 0); tables([n for a, n in case])
            bad = np.where(pos >= 0, (tok * 7 + 11) % 200000, 0)
            wrong = logits(v, bad, pos, lead); x = logits(v, tok, pos, lead)
            same = [bool(np.array_equal(x[i], ref[p])) for i, p in enumerate(pos) if p >= 0]
            differs = [bool(np.array_equal(wrong[i], ref[p])) for i, p in enumerate(pos) if p >= 0]
            after = []
            for i, (a, n) in enumerate(case):
                use(i); after.append(bool(np.array_equal(logits(one, [ids[a + n]], [a + n])[0], ref[a + n])))
            err = max(np.abs(x[i] - ref[p]).max() for i, p in enumerate(pos) if p >= 0); good = all(same) and all(after) and not any(differs); ok &= good
            print(f"OUT {case}: {'ok' if good else 'WRONG'}; equal rows {sum(same)}/{len(same)}, max difference {err:.2e}, next token from the stored KV equal {after}", flush=True)
        rng = np.random.default_rng(1); pool = blocks.reshape(-1); text = lambda p: ids[np.asarray(p) % N]  # noqa: E731
        for case in LONG + SHORT_IDLE:
            size = 16 // len(case); pos, lead = np.full(16, -1), np.arange(16) // size * size; t = np.zeros((16, 8192), np.int32); own = 201
            for i, (a, n) in enumerate(case):
                n = abs(n); last = (a + n) // 128; t[size * i : size * (i + 1), : last + 1] = rng.choice(pool, last + 1)
                for j in range(a // 128, last + 1):
                    t[size * i : size * (i + 1), j] = own; own += 1
                pos[size * i : size * i + n] = a + np.arange(n)
            live = [i for i, p in enumerate(pos) if p >= 0]; tok = np.where(pos >= 0, text(np.maximum(pos, 0)), 0); want = {}
            def alone(i, p):
                q = np.zeros((16, 8192), np.int32); q[0] = t[size * i]; one.set_table(q); return logits(one, [text(p)], [p])[0]
            for r in live:
                want[r] = alone(r // size, int(pos[r]))
            after = [(i, a + abs(n)) for i, (a, n) in enumerate(case)]; then = [alone(i, p) for i, p in after]
            v.set_table(t); wrong = logits(v, np.where(pos >= 0, (tok * 7 + 11) % 200000, 0), pos, list(lead)); x = logits(v, tok, pos, list(lead))
            same = [bool(np.array_equal(x[r], want[r])) for r in live]; differs = any(np.array_equal(wrong[r], want[r]) for r in live)
            kept = [bool(np.array_equal(alone(i, p), y)) for (i, p), y in zip(after, then)]; good = all(same) and all(kept) and not differs; ok &= good
            err = max(np.abs(x[r] - want[r]).max() for r in live)
            print(f"OUT long {case}: {'ok' if good else 'WRONG'}; equal rows {sum(same)}/{len(same)}, max difference {err:.2e}, next token from the stored KV equal {kept}", flush=True)
        for a in (4000, 32700, 131000, 1048000):
            for size in (16, 8, 4, 2):
                t = np.zeros((16, 8192), np.int32); t[:] = rng.choice(pool, 8192); pos = a + np.arange(16) % size; v.set_table(t)
                v.load(text(pos), pos, list(np.arange(16) // size * size)); v.step(True); hs = []; t0 = time.time(); hs = [v.step(True) for _ in range(40)]
                ttnn.event_synchronize(hs[-1].event); print(f"OUT time context {a}, {16 // size} requests of {size} rows: {(time.time() - t0) / 40 * 1e3:.2f} ms/step", flush=True)
        pos, lead = np.arange(2400, 2416), [0] * 16; tok = ids[pos]
        tables([16]); v.load(tok, pos, lead); t0 = time.time(); hs = [v.step(True) for _ in range(60)]; ttnn.event_synchronize(hs[-1].event)
        print(f"OUT 16 rows of one request with the sampler: {(time.time() - t0) / 60 * 1e3:.2f} ms/step", flush=True)
        # draws and acceptance: drafts = the plain continuation with one wrong token
        for name, par in {"greedy": (0.0, 1, 1.0, 0), "seeded": (1.0, 64, 0.95, (1 << 40) + 7)}.items():
            start = {0: 700, 1: 1400}; text = {}
            for q, p0 in start.items():
                use(q); one.sampler.set_params([RowParams.make(*par)]); one.load([ids[p0]], [p0]); hs = [one.step(True) for _ in range(20)]
                for h in hs:
                    ttnn.event_synchronize(h.event)
                text[q] = [int(ids[p0])] + [int(ttnn.to_torch(ttnn.get_device_tensors(h.host)[0]).reshape(-1)[0]) for h in hs]
            for sizes, wrong_at in (((16,), (16,)), ((16,), (1,)), ((16,), (6,)), ((8, 8), (3, 8)), ((4, 4), (2, 4)), ((2, 2), (1, 2))):
                tables(sizes); tok, pos, lead, r, want = np.zeros(16, np.int64), np.full(16, -1), list(range(16)), 0, []
                for q, (n, bad) in enumerate(zip(sizes, wrong_at)):
                    for i in range(n):
                        tok[r + i], pos[r + i], lead[r + i] = text[q][i] if i != bad else (text[q][i] + 1) % 200000, start[q] + i, r
                    m = min(n, bad); want.append((r, n, m, text[q][m], start[q] + m)); r += n
                v.sampler.set_params([RowParams.make(*par)] * 16); v.load(tok, pos, lead); v.queue(True); rec = acc.run()
                w = ttnn.to_torch(ttnn.get_device_tensors(rec.cpu())[0]).reshape(-1).to(torch.int64).numpy().astype(np.int32); good = True
                for q, (r0, n, m, anchor, nxt) in enumerate(want):
                    good &= w[16 + r0] == m and w[48 + r0] == anchor and list(w[32 + r0 : 32 + r0 + n]) == list(range(nxt, nxt + n))
                    good &= list(w[r0 : r0 + m]) == text[q][1 : m + 1] and all(w[48 + r0 + 1 : 48 + r0 + n] == MASK_TOKEN)
                good &= all(w[32 + r :48] == -1); ok &= bool(good)
                print(f"OUT accept {name} {sizes} wrong at {wrong_at}: {'ok' if good else 'WRONG'}; committed {[int(w[16 + x[0]]) for x in want]}", flush=True)
        for l in (v, one):
            l.release()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
