# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""own_131k_b's reply by the one-user program behind two states of the first 128,000 tokens: fp32's rows (goldens, rows_128000) put into the boards' formats and
memory, and the boards' own prefill. The same forced tokens, the same weights. What the older rows' errors cost and what decode's arithmetic costs (rules: DESIGN.md, "Older rows or arithmetic").

  python tests/test_rows.py [N]      (tools/djob.sh)  N steps (default: all 3071) behind each; logits and the boards' state to <work>/long/own_131k_b_rows
  python tests/test_rows.py score    no boards

Loader's proof: slot 1 is read back and has to hold fp32's rows in bf16 / bfp8, bit for bit. Then both states are compared layer by layer: a row that were turned by another
angle, or stood at another position, would be as far off as a random one."""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ref"))  # make_goldens imports its neighbours by name
NAME, P, G = "own_131k_b", 128000, "/home/ttuser/bringup-hy41-opus56/work/goldens/own_131k_b"
OUT = "/home/ttuser/bringup-hy41-opus56/work/long/own_131k_b_rows"


def fp32_rows():
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import HyRef
    from models.autoports.tencent_hy4_1_flash.ref.make_goldens import Rows

    r = Rows(f"{G}/rows_{P}", P, HyRef().c)
    all_ = np.arange(P // 4)
    return {l: (r.lat(l, all_).reshape(P, 576).numpy(), r.keys(l).numpy()) if r.c.dsa[l] else (r.ring(l).numpy(), None) for l in range(r.c.L)}


def boards(steps):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
    from models.autoports.tencent_hy4_1_flash.tests.test_long import V, Reader
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import PAD_ID, Sampling
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import bf16, key_pages

    torch.set_num_threads(4)
    ids, nb, bad, t0 = np.asarray(Golden(NAME).tokens).astype(np.int32), P // 256, 0, time.time()
    steps = min(steps, len(ids) - 1 - P)
    more = -(-steps // 256)
    rows = fp32_rows()
    print(f"fp32's rows read, {time.time() - t0:.0f} s", flush=True)
    os.environ["HY41_POOL_TOKENS"] = str((1 + 2 * (nb + more) + 7) // 8 * 8 * 256)
    os.environ.setdefault("HY41_SIXTEEN", "0")
    os.environ["HY41_SPEC"] = "0"
    os.makedirs(OUT, exist_ok=True)
    rel = lambda a, b: float(np.median(np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)))
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 18, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        u, d, r = b.u, b.u.d, Reader(b)
        r.t0 = t0 = time.time()
        tables = {1: np.arange(1, 1 + nb + more), 0: np.arange(1 + nb + more, 1 + 2 * (nb + more))}
        for s, t in tables.items():
            b.write_pages(s, 0, t)
        for l, (x, k) in rows.items():  # first, since it writes the whole pool and all rings
            if k is None:
                d.fill_ring(l, 1, P - len(x), x[:, :512], x[:, 512:], send=l == d.swa[-1])
            else:
                d.fill_pool(l, 1, x[:, :512], x[:, 512:], k, [], send=l == d.dsa[-1])
        ttnn.synchronize_device(m)
        d.pool_h = d.ring_h = None
        print(f"RES slot 1 has fp32's rows, {time.time() - t0:.0f} s", flush=True)
        hist = np.r_[[PAD_ID, PAD_ID], ids].astype(np.int32)
        for at in range(0, P, 2048):
            e = min(P, at + 2048)
            b.prefill(0, hist[at : e + 2], at, e, "none", None)
        ttnn.synchronize_device(m)
        print(f"RES slot 0 has the boards' own, {time.time() - t0:.0f} s", flush=True)
        rings = {s: r.ring(s, P, 512) for s in tables}
        for s in tables:
            os.makedirs(f"{OUT}/state_{s}", exist_ok=True)
            r.pools(f"{OUT}/state_{s}", tables[s][:nb], {})
        for l, (x, k) in rows.items():
            if k is None:
                got = {s: rings[s][d.swa.index(l)] for s in tables}
                f = lambda a: (a.astype(np.uint32) << 16).view(np.float32)
                h = f(bf16(x[:, 512:]))
                want = np.concatenate([f(bf16(x[:, :512])), h, f(bf16(x[:, 512:] - h))], 1)
                same = np.array_equal(got[1], want)
                join = lambda a: np.concatenate([a[:, :512], a[:, 512:576] + a[:, 576:]], 1)
                line = f"rows {rel(join(got[0]), x):.1e}"
            else:
                lat = {s: np.load(f"{OUT}/state_{s}/lat_{l:02d}.npy", mmap_mode="r").reshape(-1, 576) for s in tables}
                key = {s: np.load(f"{OUT}/state_{s}/key_{l:02d}.npy") for s in tables}
                pg = np.concatenate([key_pages(k.reshape(nb, 16, 4, 128)[:, :, c]).reshape(nb, 4, 544) for c in range(4)]).reshape(4, nb, 4, 544)
                v = pg[..., 32:].reshape(4, nb, 4, 2, 16, 16)
                q = np.exp2(pg[..., :32].reshape(4, nb, 4, 2, 16, 1).astype(np.float32) - 127) * ((v & 127) / np.float32(64)) * np.where(v >> 7, np.float32(-1), np.float32(1))
                q = q.transpose(1, 4, 0, 2, 3, 5).reshape(-1, 128)
                same = np.array_equal(lat[1], bf16(x)) and np.array_equal(key[1], q)
                f = (np.asarray(lat[0][::7]).astype(np.uint32) << 16).view(np.float32)
                line = f"latents {rel(f[:, :512], x[::7, :512]):.1e}, rotated {rel(f[:, 512:], x[::7, 512:]):.1e}, group keys {rel(key[0], k):.1e}"
            bad += not same
            print(f"RES layer {l:2d} {'window' if k is None else 'sparse'}: slot 1 {'holds the rows it was given' if same else 'WRONG'}; the boards' own against fp32, median: {line}", flush=True)
        np.savez(f"{OUT}/rings.npz", **{f"ring_{s}": x for s, x in rings.items()})
        for s, name in ((1, "fp32"), (0, "boards")):
            x = np.lib.format.open_memmap(f"{OUT}/dev_{name}.npy", "w+", np.float32, (steps, V))
            t1 = time.time()
            for i in range(steps):
                u.force(hist[P + i : P + i + 3], P + i, s, Sampling(0.9, 1000 + P))
                feed = u.step()
                ttnn.synchronize_device(m)
                x[i] = d.read_logits()
                u.token(feed)
            x.flush()
            ok = bool(np.isfinite(x).all())
            bad += not ok
            print(f"RES behind the rows of {name}: {steps} steps, {time.time() - t1:.0f} s; finite {ok}", flush=True)
        json.dump(dict(P=P, n=steps), open(f"{OUT}/meta.json", "w"))
        bad += bool(d.stuck_report())
        b.close()
    print("RES", "FAIL" if bad else "PASS", f"{time.time() - t0:.0f} s", flush=True)
    sys.exit(bool(bad))


def score():
    import torch
    from models.autoports.tencent_hy4_1_flash.ref.on_state import interval, kl_top

    torch.set_num_threads(4)
    n = json.load(open(f"{OUT}/meta.json"))["n"]
    at = np.searchsorted(np.load(f"{G}/logit_positions.npy"), np.arange(P, P + n))
    full, old = np.load(f"{G}/logits.npy", mmap_mode="r")[at], np.load("/home/ttuser/bringup-hy41-opus56/work/long/own_131k_b/dev_127744.npy", mmap_mode="r")[1 : n + 1]
    x = dict(fp32=np.load(f"{OUT}/dev_fp32.npy", mmap_mode="r"), boards=np.load(f"{OUT}/dev_boards.npy", mmap_mode="r"), before=old, formats=np.load(f"{G}/formats_all.npy", mmap_mode="r")[:n])
    k, t = {}, {}
    for v in x:
        k[v], t[v] = kl_top(full, x[v])
        print(f"RES fp32 || {v:8s} KL {k[v].mean():.5f} +- {interval(k[v]):.5f}, misses {int((t[v] == 0).sum())} of {n}", flush=True)
    for a, b in (("boards", "fp32"), ("fp32", "formats"), ("boards", "before"), ("boards", "formats")):
        e = k[a] - k[b]
        print(f"RES {a} - {b}: KL {e.mean():+.5f} +- {interval(e):.5f}; misses only {a} {int(((t[a] == 0) & (t[b] == 1)).sum())}, only {b} {int(((t[b] == 0) & (t[a] == 1)).sum())}; between the two {kl_top(x[a], x[b])[0].mean():.5f}", flush=True)
    np.savez(f"{OUT}/scores.npz", **{f"kl_{v}": k[v] for v in k}, **{f"top_{v}": t[v] for v in t})


if __name__ == "__main__":
    score() if sys.argv[1:] == ["score"] else boards(int(sys.argv[1]) if len(sys.argv) > 1 else 1 << 20)
