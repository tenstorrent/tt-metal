"""The whole one-user decode step against the fp32 goldens: the text's tokens are forced one after the other (this also fills
all state), logits compared at the scored positions, then a free run for the time per step.

  python tests/test_model.py reason,code [first tokens]   KL, top-1 on the assistant's tokens; ms per step; breakdown: us per item
  python tests/test_model.py long32k contexts          then the time per step at every context of the run spec
  python tests/test_model.py reason 8 layers 0-3 disk  only these layers between embedding and LM head: does a step end, no comparison; careful: one step at a time"""
import sys, time
from pathlib import Path
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import HEAD, M
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

WORK = Path("/home/ttuser/bringup-hy41-opus56/work")  # absolute: a frozen copy runs from work/snap/cur


def scored(g, n):
    """-> positions with reference logits on the assistant's tokens, and their rows in g.logits()"""
    at = np.asarray(g.logit_positions())
    rows = np.flatnonzero((at < n) & metrics.target_mask(g.model_mask, np.arange(len(g.tokens)))[at])
    return at[rows], rows


def score(g, pos, rows, got):
    kl, top1 = metrics.compare(np.asarray(g.logits()[rows]), got)
    for name, s in metrics.buckets(kl, top1, pos, [0, 512, 1024, 2048, 4096, 8192, 16384, 32768]):
        if s.get("n", 1):
            print("RES", name, s, flush=True)


def contexts(u, n):
    """time per step at longer contexts: the page table repeats the blocks of this text, so every key is read and scored"""
    full = np.arange(1, n // 256 + 1)
    for ctx in (4096, 32768, 131072, 1048576):
        if ctx > 32 * n:
            continue
        u.d.write_table(0, 0, np.resize(full, 4096))
        u.force([11, 12, 13], ctx - 256)
        u.step()
        for _ in range(20):
            u.step()
        ttnn.synchronize_device(u.m)
        t0 = time.perf_counter()
        for _ in range(200):
            u.step()
        ttnn.synchronize_device(u.m)
        print(f"RES context {ctx}: {(time.perf_counter() - t0) / 200 * 1e3:.3f} ms per step", flush=True)
        if u.d.stuck_report():
            break
    u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks))


def breakdown(u, last3, pos):
    """us per item of one step on chip 0, from the root core's stamps; a core keeps the last four items, so prefixes are run. They end with a layer: tt/decode/program.py no_cut()"""
    d, items = u.d, u.d.items
    end = np.zeros(len(items))
    for k in [i + 1 for i in range(2, len(items)) if i + 1 == len(items) or items[i + 1][1] != items[i][1]]:
        u.d.arena.now = None  # the image again: all counts from zero
        u.force(last3, pos)
        d.run(k)
        mem = ttnn.to_torch(ttnn.get_device_tensors(d.l1)[0]).numpy().reshape(110, -1)[d.ix[d.r.root]].astype(np.int64).astype(np.uint32)
        print(f"breakdown: {k} of {len(items)} items", flush=True)
        at = lambda i, j: int(mem[(M.STAMPS + (i % 4) * 64) // 4 + j])
        done = [at(i, 0 if items[i][0] == HEAD else 7) for i in range(max(0, k - 4), k)]
        for i in range(1, len(done)):
            end[max(0, k - 4) + i] = (done[i] - done[i - 1] & 0xFFFFFFFF) / 1350
    names = ("SWA", "DSA", "MOE", "DENSE", "START", "ENG", "HEAD")
    for kind in range(7):
        v = [(l, e) for (k, l), e in zip(items, end) if k == kind and e]
        if v:
            t = [e for _, e in v]
            print(f"RES   {names[kind]:6s} {len(t):2d} items, sum {sum(t):7.1f} us, mean {np.mean(t):6.1f}, {min(t):.1f} to {max(t):.1f}; by layer " + " ".join(f"{l}:{e:.0f}" for l, e in v), flush=True)


def main(texts, limit):
    ck, bad = Checkpoint(), False
    t0 = time.time()
    tab = E.Tables() if "disk" not in sys.argv else E.Tables(ram=False, populate=False, keep_warm=0)  # as served: tables in RAM
    print(f"RES lookup tables after {time.time() - t0:.1f} s", flush=True)
    with mesh("FABRIC_1D_RING", trace=100_000_000) as m:
        t0 = time.time()
        part = sys.argv[sys.argv.index("layers") + 1].split("-") if "layers" in sys.argv else (0, 41)
        u = OneUser(m, Weights(m, ck), tab, range(int(part[0]), int(part[1]) + 1), bail=300_000_000, pool_blocks=256, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks))
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)
        for text in texts:
            g = Golden(text)
            n = min(limit, len(g.tokens))
            pos, rows = scored(g, n)
            keep = np.isin(np.arange(n), pos)
            print(f"RES {text}: {n} positions, {keep.sum()} scored", flush=True)
            hist, first = [120002, 120002] + g.tokens[:n].tolist(), 0
            if u.trace is None:  # untraced, each looked at before the next; careful: also the first two traced ones
                for first in range(4 if "careful" in sys.argv else 1):
                    if first == 2:
                        u.capture()
                    u.force(hist[first : first + 3], first)
                    u.step()
                    if u.d.stuck_report():
                        sys.exit(f"step {first} got stuck")
                    print(f"RES step {first} ended", flush=True)
                    if keep[first]:
                        sys.exit("the first positions are not to be scored")
                first += 1
                if u.trace is None:
                    u.capture()
            t0, got, k = time.time(), np.zeros((int(keep.sum()), 120832), np.float32), 0
            for i in range(first, n):
                u.force(hist[i : i + 3], i)
                u.step()
                if keep[i]:
                    got[k] = u.d.read_logits()
                    k += 1
                if i % 4096 == 4095:
                    print(f"RES position {i + 1}, {time.time() - t0:.1f} s", flush=True)
            ttnn.synchronize_device(m)
            print(f"RES forced {n} positions in {time.time() - t0:.1f} s", flush=True)
            steps = 200
            t0 = time.perf_counter()
            for _ in range(steps):
                f = u.step()
            ttnn.synchronize_device(m)
            print(f"RES free run from position {n}: {(time.perf_counter() - t0) / steps * 1e3:.3f} ms per step")
            print("RES its last tokens", [u.token(f - i) for i in range(12)][::-1])
            stuck = u.d.stuck_report()
            bad |= stuck
            if k and part == (0, 41):
                if text.startswith("own_"):  # the served model's own replies: kept for the check of the sampler (ref/sampled.py)
                    np.savez(WORK / "own" / f"device_{text}.npz", pos=pos, logits=got)
                score(g, pos, rows, got)
            if stuck:
                break
            if "breakdown" in sys.argv:
                breakdown(u, hist[-3:], n - 1)
            if "contexts" in sys.argv:
                contexts(u, n)
        u.close()
    print("RES", "FAIL" if bad else "done")


if __name__ == "__main__":
    main(sys.argv[1].split(","), next((int(a) for a in sys.argv[2:] if a.isdigit()), 1 << 20))
