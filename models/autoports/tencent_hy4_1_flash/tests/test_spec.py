"""The verify pass (tt/spec): consecutive positions of one user as rows of one pass, against the same tokens one by one.

  python tests/test_spec.py 0-4 [text] [long] [time] [items] [ram]     these layers between embedding and LM head

Slots: 0 one row per pass; 1 passes of changing sizes; 2 passes whose last rows hold wrong tokens, which the next pass writes again; 3 the
one-user program. 1 and 2 must equal 0 bit for bit; the one-user program computes in another order, so there the distributions are
compared. long: the same around position 2048 and later, where the sparse layers choose. time: ms per pass by rows. items: us per item."""
import sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_model import scored
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import HEAD, M
from models.autoports.tencent_hy4_1_flash.tt.decode16.program import M as D16
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.spec.program import Verify
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

ok = True
SIZES = (4, 8, 3, 1, 5, 2, 7, 6, 16)


def check(name, good, note=""):
    global ok
    ok &= bool(good)
    print(f"RES {name}: {'ok' if good else 'WRONG'} {note}", flush=True)


def stuck(v, what):
    k = v.d.stuck(v.d.read())
    for x in k[:12]:
        print("RES   gave up", x)
    check(f"{what}: no wait gave up", not k)
    return bool(k)


def close(name, a, b):
    """logits [positions, vocab] of two programs: KL and top-1"""
    kl, top1 = metrics.compare(b, a)
    d = np.abs(a - b).max(1) / np.abs(b).max(1)
    print(f"RES {name}: KL mean {np.mean(kl):.2e} max {np.max(kl):.2e}, top-1 {100 * np.mean(top1):.1f} %, largest difference of a logit, median {np.median(d):.1e}", flush=True)
    check(name, np.isfinite(a).all() and np.mean(kl) < 0.02)


def main(layers, text, a):
    ck, g = Checkpoint(), Golden(text)
    tok = np.r_[120002, 120002, np.asarray(g.tokens)].astype(int)  # tok[p + 2]: the token of position p
    tab = E.Tables() if "ram" in a else E.Tables(ram=False, populate=False, keep_warm=0)
    span = (2040, 2150) if "long" in a else (0, 80)
    blocks, rng = 12, np.random.default_rng(0)
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        t0 = time.time()
        one = OneUser(m, Weights(m, ck), tab, layers, slots=4, bail=300_000_000, pool_blocks=4 * blocks + 1, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        v = Verify(one, bail=300_000_000)
        for s in range(4):
            one.d.write_table(s, 0, 1 + rng.permutation(blocks) + s * blocks)
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)

        def go(p, n, slot, toks=None):
            v.block(tok[p : p + n + 2] if toks is None else toks, p, slot)
            return v.step()

        def rows(n):
            ttnn.synchronize_device(m)
            return v.read_logits()[:n].copy()

        # the way to the first position: 16 rows per pass
        for s in (0, 1, 2):
            for p in range(0, span[0], 8 if s == 1 else 16):
                go(p, min(8 if s == 1 else 16, span[0] - p), s)
                if p == 0 and s == 0:
                    if stuck(v, "first pass"):
                        return
                    v.capture()
        n = span[1] - span[0]
        ref = []
        for i in range(n):
            go(span[0] + i, 1, 0)
            if i == 0 and stuck(v, "one row"):
                return
            if v.trace is None:
                v.capture()
            ref.append(rows(1)[0])
        ref = np.stack(ref)
        for s, name in ((1, "passes of several rows"), (2, "passes with wrong tokens at their end")):
            i = k = 0
            same, worst, seen = np.zeros(n, bool), np.zeros(n), []
            while i < n:
                r = min(SIZES[k % len(SIZES)], n - i)
                p, t = span[0] + i, tok[span[0] + i :][: r + 2].copy()
                good = r if s == 1 else 1 + k % r
                t[2 + good :] = rng.integers(1000, 100000, r - good)
                go(p, r, s, t)
                x = rows(good)
                d = np.abs(x - ref[i : i + good]).max(1)
                same[i : i + good], worst[i : i + good] = d == 0, d / np.abs(ref[i : i + good]).max(1)
                seen += [(i + j, r, j) for j in range(good) if d[j]]
                i, k = i + good, k + 1
            check(f"{name}: logits bit for bit those of one row per pass", same.all(), f"{same.sum()} of {n}" + ("" if same.all() else f"; largest difference {worst.max():.1e}, (position - first, rows, row) {seen[:12]}"))
        if stuck(v, "passes"):
            return
        if "one" in a or len(layers) == 42:
            got = []
            for p in range(span[1]):
                one.force(tok[p : p + 3], p, 3)
                one.step()
                if p == 0:
                    ttnn.synchronize_device(m)
                    one.capture()
                if p >= span[0]:
                    ttnn.synchronize_device(m)
                    got.append(one.d.read_logits())
            close("against the one-user program", ref, np.stack(got))
            if len(layers) == 42:
                pos, at = scored(g, span[1])
                q = pos >= span[0]
                if q.any():
                    gold = np.asarray(g.logits()[at[q]])
                    for name, x in (("verify pass", ref), ("one-user program", np.stack(got))):
                        kl, top1 = metrics.compare(gold, x[pos[q] - span[0]])
                        print(f"RES {name} against the reference: {q.sum()} positions, KL mean {np.mean(kl):.4f}, top-1 {100 * np.mean(top1):.1f} %")
        if "time" in a:
            end = span[1]
            for r in (1, 2, 4, 8, 16):
                v.block(tok[end : end + r + 2], end, 0)
                v.step()
                ttnn.synchronize_device(m)
                t0 = time.perf_counter()
                for _ in range(40):  # every row goes on by its own token: the passes of a text written by the model
                    v.step()
                ttnn.synchronize_device(m)
                t1 = time.perf_counter()
                w = int(v.d.read()[0, v.d.ix[v.d.r.hub], D16.UNI // 4 + 32])
                t2 = time.perf_counter()
                k = 24
                for i in range(k):
                    go(end + (i * r) % 64, r, 0)
                ttnn.synchronize_device(m)
                print(f"RES {r:2d} rows from position {end}: {(t1 - t0) / 40 * 1e3:.3f} ms per pass going on by itself, {(time.perf_counter() - t2) / k * 1e3:.3f} forced; experts of the last layer {w}", flush=True)
            if stuck(v, "times"):
                return
        if "items" in a:
            for r in (1, 4, 8):
                items(v, tok, span[1], r)
        one.close()


def items(v, tok, pos, r):
    """us per item on chip 0, from the hub's stamps; a core keeps the last four items, so the program runs up to different items"""
    d, it = v.d, v.d.items
    end = np.zeros(len(it))
    for k in sorted({*range(4, len(it), 3), len(it)}):
        d.arena.now = None  # all counts from zero
        v.block(tok[pos : pos + r + 2], pos, 0)
        d.run(k)
        mem = d.read()[0, d.ix[d.r.hub]]
        done = [int(mem[(D16.STAMPS + (i % 4) * 64) // 4 + (0 if it[i][0] == HEAD else 7)]) for i in range(k - 4, k)]
        for i in range(1, 4):
            end[k - 4 + i] = (done[i] - done[i - 1] & 0xFFFFFFFF) / 1350
    names = ("SWA", "DSA", "MOE", "DENSE", "START", "ENG", "HEAD")
    print(f"RES {r} rows, us per item: " + ", ".join(f"{names[k]} {l} {e:.0f}" for (k, l), e in zip(it, end) if e), flush=True)
    d.arena.now = None


if __name__ == "__main__":
    lo, hi = (int(x) for x in sys.argv[1].split("-"))
    text = next((x for x in sys.argv[2:] if x in ("reason", "code", "agentic", "mixed4k", "long32k")), "mixed4k" if "long" in sys.argv else "reason")
    main(list(range(lo, hi + 1)), text, sys.argv[2:])
    print("RES", "PASS" if ok else "FAIL")
    sys.exit(not ok)
