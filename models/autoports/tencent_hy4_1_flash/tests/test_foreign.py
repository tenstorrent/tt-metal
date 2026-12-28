# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Were the words in a foreign script that the served model wrote in an eval drawn as often as the boards' own probabilities say? The replies once more through the 16-user
program, token by token as served (prompt through prefill in calls of 2048, the reply forced), with all logits at every EVERY-th step and wherever a foreign token came next.

  python tests/test_foreign.py RESULTS_DIR OUT.npz SECONDS [EVERY]      (tools/djob.sh); RESULTS_DIR: an eval's folder with proxy.jsonl.gz

Rules, fixed before the first run (2026-12-28). p at temperature 0.9 over the whole vocabulary. "Fresh": the token before is not foreign itself.
1. A fault of the sampler: more than 3 fresh foreign tokens drawn where all foreign tokens together had less than 1e-7 (expected: at most 0.2 in 2 million tokens).
2. A fault of the sampler: at the EVERY-th steps, drawn tokens with p below 1e-4, 1e-5, 1e-6 more than 3 standard errors (sqrt of the expected count) + 1 away from the sum of those p.
3. Fresh foreign tokens of all replies against EVERY times the sum of their p at the EVERY-th steps: reported with its standard error, blocks of one reply; above 3 of them a fault."""
import gzip, json, sys, time

import numpy as np

T, CUTS = 0.9, np.array([1e-4, 1e-5, 1e-6])


def replies(d):
    out, seen = [], {}
    for l in gzip.open(d + "/proxy.jsonl.gz", "rt"):
        r = json.loads(l)
        i = r["prompt_ids"]  # what it shares with an earlier request, and the rest
        seen[r["uid"]] = a = (seen[i["base"]][: i["shared"]] if i["base"] else []) + i["new"]
        assert not r["error"] and len(a) == r["reply"]["usage"]["prompt_tokens"], r["item"]
        out.append((r["item"], np.asarray(a, np.int32), np.asarray(r["reply"]["token_ids"], np.int32)))
    return sorted(out, key=lambda r: -len(r[2]))


def judge(z):
    """z: item, k (index in the reply of the token drawn there), mass, p, grid, low (expected by CUTS) per row; per reply: names, n, fresh"""
    every, good = int(z["every"]), True
    ev, grid = ~z["grid"] | z["event"], z["grid"]
    m = z["mass"][z["event"]]
    print(f"RES {len(z['names'])} replies, {z['n'].sum()} tokens, {z['fresh'].sum()} fresh foreign tokens, {len(m)} of them looked at; all logits at {grid.sum()} regular places")
    print("RES mass of all foreign tokens where one was drawn: " + ", ".join(f"below {c:.0e}: {(m < c).sum()}" for c in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1)) + f"; median {np.median(m):.2e}")
    ok = (m < 1e-7).sum() <= 3
    good &= ok
    print(f"RES 1. drawn below 1e-7: {(m < 1e-7).sum()} (at most 3) {'ok' if ok else 'WRONG'}")
    for i, c in enumerate(CUTS):
        s, w = (z["p"][grid] < c).sum(), z["low"][grid, i].sum()
        ok = abs(s - w) <= 3 * w**0.5 + 1
        good &= ok
        print(f"RES 2. p below {c:.0e}: drawn {s}, expected {w:.1f} {'ok' if ok else 'WRONG'}")
    d = np.array([f - every * z["mass"][grid & z["free"] & (z["item"] == i)].sum() for i, f in enumerate(z["fresh"])])
    se = d.std(ddof=1) * len(d) ** 0.5
    ok = d.sum() <= 3 * se
    good &= ok
    print(f"RES 3. fresh foreign tokens {z['fresh'].sum()}, expected {z['fresh'].sum() - d.sum():.1f}, difference {d.sum():+.1f} +-{se:.1f} {'ok' if ok else 'WRONG'}")
    first = z["first"]
    print(f"RES of the expected ones, up to the first foreign token of a reply {every * z['mass'][grid & (z['k'] <= first[z['item']])].sum():.1f} (drawn {(first < 1 << 30).sum()}), behind it {every * z['mass'][grid & z['free'] & (z['k'] > first[z['item']])].sum():.1f} (drawn {z['fresh'].sum() - (first < 1 << 30).sum()})")
    return good


def main(d, to, seconds, every):
    import torch, ttnn
    from transformers import AutoTokenizer
    from models.autoports.tencent_hy4_1_flash.ref.foreign_script import F
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
    from models.autoports.tencent_hy4_1_flash.tests.test_ends import read, reload
    from models.autoports.tencent_hy4_1_flash.tests.test_step16 import stuck
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import DecodeStep

    torch.set_num_threads(4)
    tok, todo = AutoTokenizer.from_pretrained(SNAP), replies(d)
    vocab = 120832
    alien = np.zeros(vocab, bool)
    alien[[i for i in range(vocab) if F.search(tok.decode([i]))]] = True
    aid = torch.from_numpy(np.flatnonzero(alien))
    names, n = [r[0] for r in todo], np.array([len(r[2]) for r in todo])
    fresh = [alien[r[2]] & ~np.r_[False, alien[r[2]][:-1]] for r in todo]
    first = np.array([np.flatnonzero(f)[0] if f.any() else 1 << 30 for f in fresh])
    blocks = max(len(r[1]) + len(r[2]) for r in todo) // 256 + 2
    rows, done, t0 = [], [], time.time()

    def save():
        k = list(zip(*rows))
        z = dict(zip(("item", "k", "mass", "p", "grid", "event", "free"), map(np.array, k[:7])), low=np.stack(k[7]), names=np.array(names), n=n, fresh=np.array([f.sum() for f in fresh]), first=first, every=every, done=np.array(done))
        np.savez(to, **z)
        return z

    print(f"RES {len(todo)} replies, {n.sum()} tokens, longest {n.max()}, {blocks} pages a row", flush=True)
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 18, 16)
        assert 16 * blocks + 1 <= plan.pool_tokens // plan.kv_block
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        for s in range(16):
            b.write_pages(s, 0, np.r_[1 + s * blocks + np.arange(blocks), 0])
        print("RES loaded", flush=True)
        t0, wait, now, step = time.time(), list(range(len(todo))), [None] * 16, 0
        while True:
            for s in range(16):
                if now[s] is None and wait and time.time() - t0 < seconds:
                    i = wait.pop(0)
                    _, a, r = todo[i]
                    h = np.r_[[120002, 120002], a, r].astype(np.int32)
                    b.release(s)
                    read(b, s, h, 0, len(a) - 1)
                    now[s] = [i, len(a) - 1, h, len(a)]
            if not any(now) or time.time() - t0 > seconds + 300:
                break
            grid = step % every == every // 2
            ev = [x is not None and bool(fresh[x[0]][x[1] + 1 - x[3]]) for x in now]
            x = b.decode(DecodeStep(16, "logits" if grid or any(ev) else "token", reload([(s, x[1], x[2]) if x else None for s, x in enumerate(now)])))
            if grid or any(ev):
                l = torch.from_numpy(np.asarray(x["out"], np.float32).copy()) / T
                p = l.softmax(-1)
                mass = p[:, aid].double().sum(-1).numpy()
                low = np.stack([torch.where(p < float(c), p, 0).double().sum(-1).numpy() for c in CUTS], 1)
                for s, y in enumerate(now):
                    if y and (grid or ev[s]):
                        k = y[1] + 1 - y[3]
                        t = int(todo[y[0]][2][k])
                        assert np.isfinite(mass[s]), (names[y[0]], k)
                        rows.append((y[0], k, mass[s], float(p[s, t]), grid, ev[s], k == 0 or not alien[todo[y[0]][2][k - 1]], low[s]))
            for s, y in enumerate(now):
                if y:
                    y[1] += 1
                    if y[1] + 1 - y[3] == len(todo[y[0]][2]):
                        done.append(y[0])
                        now[s] = None
            step += 1
            if step % 1000 == 0:
                print(f"{step} steps, {time.time() - t0:.0f} s, {len(done)} replies done, {len(wait)} not begun", flush=True)
                if step % 10000 == 0:
                    save()
        z = save()
        gave_up = stuck(b.sixteen.d, "16 users") if b.arena.now == "sixteen" else False
        b.close()
    left = sorted(set(range(len(todo))) - set(done))
    print(f"RES {step} steps in {time.time() - t0:.0f} s; replies not finished: {[names[i] for i in left]}; waits given up: {bool(gave_up)}", flush=True)
    good = judge(z) and not left and not gave_up
    print("RES", "PASS" if good else "FAIL", flush=True)
    sys.exit(not good)


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        sys.exit(not judge(dict(np.load(sys.argv[2]))))
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 20)
