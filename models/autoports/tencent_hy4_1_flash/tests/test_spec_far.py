# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Do the rows of a pass have the same bits, however many run together, at every length? Logits of forced tokens.

  HY41_SPEC=3 HY41_BAIL=300000000 tools/djob.sh -n spec_far -- python -u tests/test_spec_far.py [repeated] [text] [rounds]

At each length P the same 64 tokens go through: single rows (twice), 4 rows at a time, 2 and then 4 at a time (groups of 4 are completed within a pass, for the rows behind),
4 rows of which the last three are wrong drafts (row 0 counts), and the one-user program (another program: near, not equal). Every run starts from the same state. Where bits
differ, the groups that the layers 25, 29, .. 41 chose are compared, too.
  repeated: the page table repeats the 32 blocks of a prompt of 8192 tokens, as in test_spec_end: every group's score occurs once per copy
  text:     the 1,048,576 tokens of real text of test_long.py, read once
  forks:    the tokens that the one-user program wrote behind each fork of test_long.py's 1M text go through passes of 4 rows; their logits to W/long/long1m/pass_P.npy, for
            its `score`: the pass against fp32 on model-written tokens
  most=P:   with text: no length beyond P
  rounds:   with text: 200 tokens by rounds at 0.9 against single rows, at each length"""
import json, os, sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, DecodeStep, Reload, Sampling

LONG = "/home/ttuser/bringup-hy41-opus56/work/own/long1m.npz"
N, BASE = 64, 8192
NU = int(os.environ.get("HY41_SPEC_UNITS", 72))  # units of 8 groups that a batch of 4 rows may have before it runs in parts (s_d_map.h)
FAR = [8192, 16384, 32768, 65280, 65536, 130816, 131072, 262144 - 256, 262144, 524288 - 256, 524288, (1 << 20) - 512]
TEXT = [8192, 32768, 65280, 65536, 131072, 262144, 524288, 1047808]


def main(what):
    most = next((int(w[5:]) for w in what if w.startswith("most=")), 1 << 20)
    share = np.zeros(2, np.int64)  # of the passes of 4 rows, layers 25 to 41, chips: in parts, all
    os.environ.setdefault("HY41_SPEC", "3")
    os.environ.setdefault("HY41_SIXTEEN", "0")
    os.environ["HY41_POOL_TOKENS"] = str((1 << 20) + 8192 if {"text", "forks"} & set(what) else 1 << 20)
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 20, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        t0, v, u, bad = time.time(), b.verify, b.u, []

        def lists():
            a = [ttnn.to_torch(t).numpy().reshape(-1, 8, v.d.lists.shape[-1])[:4, :5] for t in ttnn.get_device_tensors(v.d.lists)]
            return np.stack(a).astype(np.int64)  # chip, row, layer, words

        def passes(seq, P, slot, sizes, wrong=False, count=N):
            """logits and lists of every position; sizes: rows of the passes, the last one goes on"""
            b.snapshot_load(1, slot, P)
            x, l, i, sizes = [], [], 0, list(sizes)
            while i < count:
                n = min(sizes[0], count - i)
                sizes = sizes[1:] or sizes
                t = [int(q) for q in seq[i : i + n + 2]]
                if wrong:
                    t = t[:3] + [(q * 7 + 11) % 100000 for q in t[3:]]
                v.block(t, P + i, slot, GREEDY)
                v.tokens(v.step())
                if v.trace is None:
                    v.capture()
                ttnn.synchronize_device(m)
                k = 1 if wrong else n
                if n == 4:
                    units = (lists()[:, :, :, 0] + 7 >> 3).sum(1)
                    share[:] += (units > NU).sum(), units.size
                x.append(v.read_logits()[:k].copy())
                l.append(lists()[:, :k].copy())
                i += k
            return np.concatenate(x), np.concatenate(l, 1)

        def ordinary(seq, P, slot):
            b.snapshot_load(1, slot, P)
            x = []
            for i in range(N):
                u.force([int(q) for q in seq[i : i + 3]], P + i, slot, GREEDY)
                u.step()
                ttnn.synchronize_device(m)
                x.append(u.d.read_logits().reshape(-1)[:120832].copy())
            return np.stack(x)

        def compare(name, P, seq, slot):
            """slot's state behind P is in snapshot 1"""
            one, l1 = passes(seq, P, slot, [1])
            runs = {"single rows again": passes(seq, P, slot, [1]), "4 rows": passes(seq, P, slot, [4]), "2, then 4 rows": passes(seq, P, slot, [2, 4]), "row 0 before 3 wrong drafts": passes(seq, P, slot, [4], True)}
            for what_, (x, l) in runs.items():
                d = (x.view(np.uint32) != one.view(np.uint32)).any(1)
                text = f"{int(d.sum())} of {N} positions differ"
                if d.any():
                    at = np.flatnonzero(d)
                    kl, top = metrics.compare(one[at], x[at])
                    text += f", first {at[:6].tolist()}, KL mean {np.mean(kl):.2e} max {np.max(kl):.2e}, top-1 {100 * np.mean(top):.1f}"
                    i, seen = int(at[0]), []
                    for k in range(5):
                        for c in range(4):
                            p, q = l1[c, i, k], l[c, i, k]
                            p, q = p[4 : 4 + p[0]], q[4 : 4 + q[0]]
                            if len(p) != len(q) or (p != q).any():
                                sp, sq = np.sort(p), np.sort(q)
                                seen.append(f"layer {25 + 4 * k} chip {c}: {len(p)} and {len(q)} groups, {'the same ones in another order' if len(p) == len(q) and (sp == sq).all() else f'only in one: {np.setdiff1d(sp, sq)[:5].tolist()} / {np.setdiff1d(sq, sp)[:5].tolist()}, distinct {len(set(p.tolist()))} / {len(set(q.tolist()))}'}")
                    text += f"; position {i}: " + ("lists equal" if not seen else "; ".join(seen[:4]))
                    bad.append((name, P, what_))
                print(f"RES {'WRONG' if d.any() else 'ok   '} {name} {P}: {what_}: {text}", flush=True)
            o = ordinary(seq, P, slot)
            for n_, x in (("single rows", one), ("4 rows", runs["4 rows"][0])):
                kl, top = metrics.compare(o, x)
                print(f"RES       {name} {P}: one-user program || {n_}: KL {np.mean(kl):.5f} max {np.max(kl):.3f}, top-1 {100 * np.mean(top):.1f} [{time.time() - t0:.0f} s]", flush=True)

        def rounds(name, P, seq, slot, n=200):
            hot = Sampling(0.9, 1000 + P)
            b.snapshot_load(1, slot, P)
            v.block([int(q) for q in seq[:3]], P, slot, hot)
            want = [int(v.tokens(v.step())[0]) for _ in range(n)]
            b.snapshot_load(1, slot, P)
            c0, step, got = b.spec.counts(), Reload(np.array([slot], np.int32), np.array([P], np.int32), np.array([seq[:3]], np.int32), [hot]), []
            for _ in range(n):
                got.append(int(b.read_end(b.read_begin(b.decode(DecodeStep(1, "token", step)))[0])[0]))
                step = None
            b.spec.stop()
            ttnn.synchronize_device(m)
            c, d = b.spec.counts(), [i for i in range(n) if want[i] != got[i]]
            r, g = (c[k] - c0[k] for k in ("spec_rounds_read", "spec_tokens_read"))
            print(f"RES {'WRONG' if d else 'ok   '} {name} {P}: {n} tokens by rounds against single rows: {len(d)} differ, first {d[:5]}; {g / max(1, r):.2f} tokens a round", flush=True)
            bad.extend([(name, P, "rounds")] if d else [])

        b.spec.stop()
        if "repeated" in what:
            ids = np.r_[[PAD_ID, PAD_ID], np.asarray(Golden("own_swe32k").tokens[: BASE + N + 8])].astype(np.int32)
            base = np.arange(1, 1 + BASE // 256)
            b.write_pages(0, 0, np.r_[base, 0])
            for at in range(0, BASE, 2048):
                b.prefill(0, ids[at : at + 2050], at, at + 2048, "none", None)
            b.snapshot_save(0, BASE, 1)
            for i, P in enumerate(FAR):
                b.write_pages(1, 0, np.r_[np.resize(base, P // 256), 100 + 2 * i, 101 + 2 * i, 0][:4096])
                compare("repeated", P, ids[BASE:], 1)
        if "text" in what:
            z = np.load(LONG)
            ids, table = np.r_[[PAD_ID, PAD_ID], z["body"]].astype(np.int32), np.arange(1, 4097)
            b.write_pages(2, 0, table)
            at = 0
            for i, P in enumerate(p for p in TEXT if p <= most):
                while at < P:
                    e = min(P, at + 2048)
                    b.prefill(2, ids[at : e + 2], at, e, "none", None)
                    at = e
                b.snapshot_save(2, P, 1)
                b.write_pages(3, 0, np.r_[table[: P // 256], 4097 + 2 * i, 4098 + 2 * i, 0][:4096])
                print(f"RES {P} tokens of text read [{time.time() - t0:.0f} s]", flush=True)
                before = share.copy()
                compare("text", P, ids[P:], 3)
                print(f"RES       text {P}: {share[0] - before[0]} of {share[1] - before[1]} batches in parts", flush=True)
                if "rounds" in what:
                    rounds("text", P, ids[P:], 3)
        if "forks" in what:
            d = "/home/ttuser/bringup-hy41-opus56/work/long/long1m"
            ids, table, at = np.r_[[PAD_ID, PAD_ID], np.load(LONG)["body"]].astype(np.int32), np.arange(1, 4097), 0
            b.write_pages(2, 0, table)
            for i, f in enumerate(json.load(open(f"{d}/meta.json"))["forks"]):
                P, first, n = f["P"], f["first"], f["n"]
                while at < P:
                    e = min(P, at + 2048)
                    b.prefill(2, ids[at : e + 2], at, e, "none", None)
                    at = e
                b.snapshot_save(2, P, 1)
                b.write_pages(3, 0, np.r_[table[: P // 256], 4097 + 3 * i + np.arange(3), 0][:4096])
                seq, before = np.load(f"{d}/fork_{P}.npz")["ids"], share.copy()
                x, _ = passes(seq, P, 3, [4], count=first + n)
                np.save(f"{d}/pass_{P}.npy", x[first:])
                kl, top = metrics.compare(np.load(f"{d}/dev_{P}.npy", mmap_mode="r")[: n - 1], x[first : first + n - 1])
                print(f"RES fork {P}: {n - 1} model-written positions, one-user program || pass of 4 rows: KL {np.mean(kl):.5f} max {np.max(kl):.3f}, top-1 {100 * np.mean(top):.2f}; {share[0] - before[0]} of {share[1] - before[1]} batches in parts [{time.time() - t0:.0f} s]", flush=True)
        print(f"RES batches in parts (more than {NU} units on the chip): {share[0]} of {share[1]}", flush=True)
        stuck = v.d.stuck(v.d.read())
        print("RES waits that gave up:", stuck[:4], flush=True)
        b.close()
    print("RES", f"FAIL {bad}" if bad else "PASS")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(sys.argv[1:] or ["repeated"])
