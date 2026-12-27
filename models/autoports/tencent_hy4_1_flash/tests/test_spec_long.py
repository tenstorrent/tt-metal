"""The verify pass on a long agent text of the model's own (own_swe32k, 36,864 tokens) against fp32 and against the one-user step, position by position.

  python tests/test_spec_long.py [name] [edge]     (tools/djob.sh, HY41_SPEC=3)

1. all tokens in passes of 4 and 5 rows in turns, from position 0
2. the first `edge` tokens (16,384) by prefill in calls of 2048, as the server gives them, in another slot; passes from there on. This is the state that speculation meets in the server
Scored are the positions whose next token the model wrote. One user: <work>/own/device_<name>.npz (tests/test_model.py: decode from position 0; for both runs).
Bounds, for each run: KL against fp32 at most 0.020, top-1 at least 95.0, KL at most 0.0005 above the one-user step's at the same positions.
Per position to <work>/spec/long_<name>_<run>.npz: pos; res [n, 5] = KL fp32 || pass, top-1 agrees, KL fp32 || one user, top-1 agrees, KL one user || pass; p [n], the pass's
probability of fp32's first choice. HY41_ONE and HY41_SPEC_OUT: other places for the one-user logits and for these files (tests/spec_sure.py places)"""
import os, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.on_state import interval
from models.autoports.tencent_hy4_1_flash.tests.spec_sure import places
from models.autoports.tencent_hy4_1_flash.tests.test_spec_part import PAD_ID, SNAP
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend

WORK, EDGES = "/home/ttuser/bringup-hy41-opus56/work", (0, 2048, 8192, 16384, 24576, 30720, 1 << 30)


def member(path, name):
    """an array of an uncompressed .npz, mapped: these files are as large as the free memory"""
    with zipfile.ZipFile(path) as z:
        i = z.getinfo(name + ".npy")
        assert i.compress_type == zipfile.ZIP_STORED
    with open(path, "rb") as f:
        f.seek(i.header_offset + 26)
        a, b = np.frombuffer(f.read(4), np.uint16)
        f.seek(i.header_offset + 30 + int(a) + int(b))
        v = np.lib.format.read_magic(f)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        assert not fortran
        return np.memmap(path, dtype, "r", f.tell(), shape)


def score(ref, one, x):
    r, o, y = (torch.from_numpy(np.array(a, np.float32)).double().log_softmax(-1) for a in (ref, one, x))
    kl = lambda p, q: float((p.exp() * (p - q)).sum())
    return kl(r, y), float(r.argmax() == y.argmax()), kl(r, o), float(r.argmax() == o.argmax()), kl(o, y), float(y[r.argmax()].exp())


def passes(v, tok, first, n, slot, want, take):
    """tokens first .. n-1 of a text (tok: two pads in front) in passes of 4 and 5; take(position, logits) for the positions of want"""
    p, k, t0, said = first, 0, time.time(), first
    while p < n:
        q = min((4, 5)[k % 2], n - p)
        v.block(tok[p : p + q + 2], p, slot)
        v.step()
        if any(p + i in want for i in range(q)):
            ttnn.synchronize_device(v.m)
            z = v.read_logits()
            for i in range(q):
                if p + i in want:
                    take(p + i, z[i].copy())
        if v.trace is None:
            ttnn.synchronize_device(v.m)
            v.capture()
        p, k = p + q, k + 1
        if p - said >= 2048:
            said = p
            print(f"position {p}, {time.time() - t0:.0f} s", flush=True)
    ttnn.synchronize_device(v.m)
    print(f"RES {k} passes for {n - first} tokens, {time.time() - t0:.1f} s with the logits read", flush=True)


def report(run, pos, r, bounds=(0.020, 95.0, 0.0005)):
    n = len(pos)
    assert np.isfinite(r).all(), f"run {run}: {int((~np.isfinite(r)).any(1).sum())} positions without a result"
    for a, b in ((0, 1 << 30), *zip(EDGES, EDGES[1:])):
        q = (pos >= a) & (pos < b)
        if not q.any():
            continue
        x = r[q]
        count = lambda k: "/".join(str(int((k > t).sum())) for t in (0.3, 1, 3))
        d = x[:, 0] - x[:, 2]
        print(f"RES run {run}, {'all' if b - a == 1 << 30 else f'{a}-{min(b, int(pos.max()) + 1)}'}: {q.sum()} positions; pass KL {x[:, 0].mean():.5f}, 95% {np.percentile(x[:, 0], 95):.4f}, max {x[:, 0].max():.3f}, above 0.3/1/3 {count(x[:, 0])}, top-1 {100 * x[:, 1].mean():.2f}"
              f" | one user {x[:, 2].mean():.5f}, max {x[:, 2].max():.3f}, {count(x[:, 2])}, {100 * x[:, 3].mean():.2f} | pass - one user {d.mean():+.5f} (+- {interval(d):.5f}), top-1 right alone: pass {int((x[:, 1] > x[:, 3]).sum())}, one user {int((x[:, 1] < x[:, 3]).sum())}"
              f" | one user || pass {x[:, 4].mean():.5f}, max {x[:, 4].max():.3f}, {count(x[:, 4])}", flush=True)  # fmt: skip
    kl, top, d = r[:, 0].mean(), 100 * r[:, 1].mean(), (r[:, 0] - r[:, 2]).mean()
    good = kl <= bounds[0], top >= bounds[1], d <= bounds[2]
    for g, what in zip(good, (f"KL {kl:.5f} at most {bounds[0]}", f"top-1 {top:.2f} at least {bounds[1]}", f"KL above the one-user step's {d:+.5f} at most {bounds[2]}")):
        print(f"RES run {run}: {what} {'ok' if g else 'WRONG'}", flush=True)
    for i in np.argsort(-r[:, 0])[:6]:
        print(f"RES run {run}, largest: position {pos[i]}: pass {r[i, 0]:.3f}, one user {r[i, 2]:.3f}, one user || pass {r[i, 4]:.3f}", flush=True)
    return n > 0 and all(good)


def main(name="own_swe32k", edge=16384):
    torch.set_num_threads(1)
    g, f = Golden(name), str(places()[0] / f"device_{name}.npz")
    ids = [int(t) for t in np.asarray(g.tokens)]
    n, tok, pos, one, ref = len(ids), [PAD_ID, PAD_ID] + ids, np.array(member(f, "pos")), member(f, "logits"), g.logits()
    row = {int(p): i for i, p in enumerate(g.logit_positions())}
    os.environ.setdefault("HY41_PREFILL", "128,512,2048")
    os.environ["HY41_POOL_TOKENS"] = str(1 << 18)
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 18, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        c, good = -(-(n + 16) // 256), []
        for run, first in ((1, 0), (2, edge)):
            slot = run - 1
            b.write_pages(slot, 0, np.arange(1 + slot * c, 1 + (slot + 1) * c)), b.write_pages(slot, c, np.zeros(1, np.int64))
            for at in range(0, first, 2048):
                e = min(first, at + 2048)
                b.prefill(slot, np.asarray(tok[at : e + 2]), at, e, "none", None)
            keep = np.flatnonzero(pos >= first)
            at, res, room = {int(p): i for i, p in enumerate(pos[keep])}, np.full((len(keep), 6), np.nan), threading.Semaphore(64)

            def work(p, x):
                try:
                    i = at[p]
                    res[i] = score(ref[row[p]], one[keep[i]], x)
                finally:
                    room.release()

            with ThreadPoolExecutor(4) as pool:
                jobs = []

                def take(p, x):
                    room.acquire()  # at most 64 logits wait
                    jobs.append(pool.submit(work, p, x))

                passes(b.verify, tok, first, n, slot, at, take)
                for j in jobs:
                    j.result()
            np.savez(places()[1] / f"long_{name}_{run}.npz", pos=pos[keep], res=res[:, :5], p=res[:, 5])
            good.append(report(run, pos[keep], res))
        d = b.verify.d
        print("RES waits that gave up:", d.stuck(d.read())[:4] if b.arena.now == "verify" else "-", flush=True)
        print(f"RES {'PASS' if all(good) else 'FAIL'} the pass on {name}: from position 0 {'ok' if good[0] else 'WRONG'}, behind a prefill of {edge} {'ok' if good[1] else 'WRONG'}", flush=True)
        b.close()
    sys.exit(not all(good))


if __name__ == "__main__":
    main(*sys.argv[1:2], *(int(x) for x in sys.argv[2:3]))
