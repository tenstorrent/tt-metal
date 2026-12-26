"""Plain decode at deep positions. Contexts repeat a pool of blocks; every row has its own last block. Checks: each lane gives the same
logits twice, and the 16-row and the 4-row lane give those of the one-row lane, bit for bit."""
import sys
import numpy as np, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import generator as G
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

if __name__ == "__main__":
    mesh = open_mesh(); ok = True
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20)
        kv = [G.KV.allocate(mesh, 256) for _ in range(G.L.LAYERS)]; kw = dict(**g.w, kv=kv, max_blocks=8192)
        lanes = {16: G.Lane(mesh, 16, None, **kw)}
        for n in (4, 1):
            lanes[n] = G.Lane(mesh, n, lanes[16].sampler, **kw)
        for f in ("warmup", "capture"):
            for l in lanes.values():
                getattr(l, f)()
        rng = np.random.default_rng(3); ids = rng.integers(1000, 190000, 4096)

        def run(n, rows, pos, tok, table):
            t = np.zeros((16, 8192), np.int32); t[: len(rows)] = table[rows]; lanes[n].set_table(t)
            p = [int(pos[r]) for r in rows] + [-1] * (n - len(rows)); k = [int(tok[r]) for r in rows] + [0] * (n - len(rows))
            lanes[n].load(k, p); o = lanes[n].step(False); ttnn.event_synchronize(o.event)
            return lanes[n].dec.host_logits(o.host, range(len(rows))).numpy().copy()[: len(rows)]

        fill = np.arange(1, 1 + 128).reshape(16, 8)
        for p in range(1024):  # the pool: 128 blocks with K, V of random tokens
            t = np.zeros((16, 8192), np.int32); t[:, :8] = fill
            if p == 0:
                lanes[16].set_table(t)
            lanes[16].load(ids[(p + 131 * np.arange(16)) % 4096], [p] * 16); o = lanes[16].step(False)
            if p % 32 == 0:
                ttnn.event_synchronize(o.event)
        ttnn.event_synchronize(o.event)
        for name, pos in {"16 x 4K": 4200, "16 x 32K": 32800, "16 x 131K": 131000, "16 x 300K": 300000, "16 x 700K": 700000, "16 x 1M": 1048570, "mixed": None}.items():
            p = np.full(16, pos) - 3 * np.arange(16) if pos else np.array([131000, 90000, 700000, 5000, 200, 131071, 65000, 31000, 1000000, 8191, 8192, 520000, 99000, 40000, 128, 131000])
            table = rng.choice(np.arange(1, 129), (16, 8192)); table[np.arange(16), p // 128] = 140 + np.arange(16); tok = ids[rng.integers(0, 4096, 16)]
            rows = list(range(16)); a = run(16, rows, p, tok, table); b = run(16, rows, p, tok, table)
            four = np.concatenate([run(4, rows[i : i + 4], p, tok, table) for i in range(0, 16, 4)]); one = np.concatenate([run(1, [r], p, tok, table) for r in rows]); again = np.concatenate([run(1, [r], p, tok, table) for r in rows])
            eq = lambda x, y: sum(np.array_equal(u, v) for u, v in zip(x, y))  # noqa: E731
            n = (eq(a, b), eq(one, again), eq(a, one), eq(four, one)); good = n == (16,) * 4; ok &= good
            print(f"OUT deep {name}: {'ok' if good else 'WRONG'}; rows equal: 16-row lane twice {n[0]}, one-row lane twice {n[1]}, 16-row and one-row {n[2]}, 4-row and one-row {n[3]}", flush=True)
        for l in lanes.values():
            l.release()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
