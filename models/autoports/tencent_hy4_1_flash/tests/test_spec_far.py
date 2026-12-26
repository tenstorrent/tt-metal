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
  edge:     from 1792 tokens of text on, 300 positions in passes of 4 rows that lie over 2048 in all three ways: rows that attend to all groups and rows that choose
  ties:     the page table repeats 16 blocks up to 255 times: more equal scores at the cut than candidates are kept (CAP), so the choice goes on by group number
  pages:    the same text, 700 tokens by rounds while the slot's table gets a block only when the step that writes its first position is submitted, as under vLLM: the
            rounds stop ahead of every edge and go on behind it
  times=N:  edge (and its rounds) N times in one process
  exact:    with text: in the last sparse layer the 511 best groups, chosen on the host from the scores that the device computed (lower group first among equals), against the
            device's lists: every row of the 64 positions in passes of 4 rows, and every 8th position of the one-user program. Always on with save and against
  rows:     with text and save=F: what the window layers keep of the 64 positions (a direct function of each layer's input), pass and one-user program, to F_rows_P.npz
  most=P:   with text: no length beyond P
  save=F, against=F: logits of the single rows and lists of the first five sparse layers to a file, or compared with those of another run. HY41_SPEC_UNITS must not change
            the bits. HY41_SPEC_YLO does, and the comparison of the bits then fails: a group is listed as certain or as a candidate, certain ones first, so another window means
            another order of the list and of the sums. What it must not change is checked beside it: the groups of the first sparse layer (its input is the same) and that the
            last one's are the exact choice
  rounds:   with text: 200 tokens by rounds at 0.9 against single rows, at each length"""
import faulthandler, json, os, sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tests.test_long import Reader
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.spec.program import SB
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, DecodeStep, Reload, Sampling

LONG = "/home/ttuser/bringup-hy41-opus56/work/own/long1m.npz"
N, BASE = 64, 8192
NU = int(os.environ.get("HY41_SPEC_UNITS", 72))  # units of 8 groups that a batch of 4 rows may have before it runs in parts (s_d_map.h)
FAR = [8192, 16384, 32768, 65280, 65536, 130816, 131072, 262144 - 256, 262144, 524288 - 256, 524288, (1 << 20) - 512]
TEXT = [8192, 32768, 65280, 65536, 131072, 262144, 524288, 1047808]


def main(what):
    most = next((int(w[5:]) for w in what if w.startswith("most=")), 1 << 20)
    times = next((int(w[6:]) for w in what if w.startswith("times=")), 1)
    save, against = (next((w.split("=", 1)[1] for w in what if w.startswith(k)), None) for k in ("save=", "against="))
    known, kept = dict(np.load(against)) if against else {}, {}
    looked = np.zeros(3, np.int64)  # further parts, cuts outside the first window of scores, all cuts
    share = np.zeros(2, np.int64)  # of the passes of 4 rows, layers 25 to 41, chips: in parts, all
    if save or against:  # their lists are those of the first five sparse layers
        assert "rounds" not in what, "the drafter needs the lists that save and against replace"
        os.environ["HY41_SPEC_FIRST"], what = "1", [*what, "exact"]
    os.environ.setdefault("HY41_SPEC", "3")
    os.environ.setdefault("HY41_SIXTEEN", "0")
    os.environ["HY41_POOL_TOKENS"] = str((1 << 20) + 8192 if {"text", "forks", "edge", "pages"} & set(what) else 1 << 20)
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 20, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        t0, v, u, bad = time.time(), b.verify, b.u, []
        print(f"RES warm at {time.strftime('%H:%M:%S', time.gmtime())}", flush=True)

        def lists():
            a = [ttnn.to_torch(t).numpy().reshape(-1, 8, v.d.lists.shape[-1])[:4, :5] for t in ttnn.get_device_tensors(v.d.lists)]
            return np.stack(a).astype(np.int64)  # chip, row, layer, words

        def passes(seq, P, slot, sizes, wrong=False, count=N):
            """logits and lists of every position; sizes: rows of the passes, the last one goes on"""
            b.snapshot_load(1, slot, P)
            x, l, i, sizes, took = [], [], 0, list(sizes), []
            while i < count:
                n = min(sizes[0], count - i)
                sizes = sizes[1:] or sizes
                t = [int(q) for q in seq[i : i + n + 2]]
                if wrong:
                    t = t[:3] + [(q * 7 + 11) % 100000 for q in t[3:]]
                t1, first = time.time(), v.trace is None
                faulthandler.dump_traceback_later(60)  # nothing moves: where the host waits; the queue's watchdog ends the job
                v.block(t, P + i, slot, GREEDY)
                v.tokens(v.step())
                if first:
                    v.capture()
                ttnn.synchronize_device(m)
                faulthandler.cancel_dump_traceback_later()
                took.append(time.time() - t1)
                if took[-1] > 0.15 and not first:  # a wait that gives up takes HY41_BAIL cycles, 0.2 s
                    k = v.d.stuck(v.d.read())
                    print(f"RES slow pass: {n} rows from {P + i}, {1000 * took[-1]:.0f} ms, {len(k)} waits gave up", *k[:40], sep="\nRES   ", flush=True)
                    if k:
                        sys.exit("RES FAIL waits gave up")
                k = 1 if wrong else n
                if n == 4:
                    units = (lists()[:, :, :, 0] + 7 >> 3).sum(1)
                    share[:] += (units > NU).sum(), units.size
                x.append(v.read_logits()[:k].copy())
                l.append(lists()[:, :k].copy())
                i += k
            print(f"RES       {len(took)} passes of {n} rows from {P}: median {1000 * np.median(took):.1f} ms, longest {1000 * max(took):.0f} ms [{time.time() - t0:.0f} s]", flush=True)
            return np.concatenate(x), np.concatenate(l, 1)

        def look(name, P):
            """the device's own counts since the image was loaded: before another program takes its place"""
            mem = v.d.read()
            p, c = int(v.d.parts(mem).sum()), v.d.cuts(mem)
            looked[:] += p, c[0], c[1]
            print(f"RES       {name} {P}: {c[0]} of {c[1]} cuts outside the first window of scores; further parts on the device {p}", flush=True)

        def best(sc, own, slot, l):
            """sc: chip, core, words of scores; l: the device's list by chip, pool numbers. -> groups of the exact choice that the list lacks, their scores' distance from the cut, the cut"""
            ids, val, pool, K = [], [], [], 24
            for c in range(4):
                n = own + 3 - c >> 2
                for me in range(K):
                    nb = n + 15 >> 4
                    k = (-(-(nb - me) // K) if nb > me else 0) + 3 >> 2
                    i, w = np.divmod(np.arange(64 * k), 64)
                    g = (me + ((i << 2) + ((w & 1) << 1) + (w >> 5)) * K << 4) + (w & 14) + (w >> 4 & 1)
                    ok = g < n
                    ids.append(4 * g[ok] + c), val.append(sc[c, me, : 64 * k][ok]), pool.append(b.u.d.table[slot][g[ok] >> 4].astype(np.int64) * 16 + (g[ok] & 15))  # the table has 16 bits, 4096 * 16 does not fit
            ids, val, pool = (np.concatenate(q).astype(np.int64) for q in (ids, val, pool))
            assert len(ids) == own and (np.sort(ids) == np.arange(own)).all()
            order = np.lexsort((ids, -val))
            top, cut, f = order[:511], val[order[510]], lambda q: np.asarray(q, np.uint32).view(np.float32).astype(np.float64)
            miss, away = 0, 0.0
            for c in range(4):
                want, got = np.unique(pool[top[ids[top] % 4 == c]], return_counts=True), np.unique(l[c], return_counts=True)
                want, got = dict(zip(*want)), dict(zip(*got))
                lack = [q for q in want for _ in range(want[q] - min(want[q], got.get(q, 0)))]
                miss += len(lack)
                here = {int(q): v for q, v in zip(pool[ids % 4 == c], val[ids % 4 == c])}
                away = max([away] + [abs(float(f([here[int(q)]])[0] - f([cut])[0])) for q in lack])
                miss += max(0, sum(got.values()) - sum(want.values()))
            return miss, away, float(f([cut])[0]) - 96, int((val == cut).sum())

        def words(own):
            """of scores that a core has at most"""
            return 64 * (((own + 3 >> 2) + 24 * 64 - 1) // (24 * 64))  # it takes every 24th of the chip's blocks of 16 groups, 4 blocks at a time

        def exact(name, P, seq, slot):
            d, res = v.d, {"pass": [], "one-user program": []}
            b.snapshot_load(1, slot, P)
            for i in range(0, N, 4):
                v.block([int(q) for q in seq[i : i + 6]], P + i, slot, GREEDY)
                v.tokens(v.step())
                ttnn.synchronize_device(m)
                mem = d.read()
                base, K = SB.DBLK // 4, [d.ix[c] for c in d.r.d]
                for r in range(4):
                    own = P + i + r >> 2
                    h = mem[:, K[0], base + (SB.fb(r) + SB.FHDR) // 4 :][:, : 4 + 512].astype(np.int64)
                    at = int(b.u.d.table[slot][own >> 6]) * 16 + (own >> 2 & 15)  # the row's own group, the last one of its chip's list
                    l = [h[c, 4 : 4 + h[c, 0] - (c == own % 4)] for c in range(4)]
                    assert h[own % 4, 3 + h[own % 4, 0]] == at
                    res["pass"].append((mem[:, K, base + (SB.SCO + r * SB.SCO1) // 4 :][:, :, : words(own)].copy(), own, l))
            b.snapshot_load(1, slot, P)
            d, K = u.d, [u.d.ix[c] for c in u.d.r.d]
            for i in range(N):
                u.force([int(q) for q in seq[i : i + 3]], P + i, slot, GREEDY)
                u.step()
                if i % 8 == 0:
                    ttnn.synchronize_device(m)
                    mem, own = d.read(), P + i >> 2
                    h, l = (mem[:, K[0], (SB.DBLK + q) // 4 :][:, :512].astype(np.int64) for q in (SB.HDR2, SB.LST))
                    res["one-user program"].append((mem[:, K, (SB.DBLK + SB.SCORES) // 4 :][:, :, : words(own)].copy(), own, [l[c, : h[c, 0] - (c == own % 4)].copy() for c in range(4)]))
            if save:  # before anything is judged
                raw = {f"{who}_{i}_{k}": v for who, r in res.items() for i, (sc, own, l) in enumerate(r) for k, v in dict(scores=sc, own=own, **{f"list{c}": l[c] for c in range(4)}).items()}
                np.savez(f"{save[:-4]}_scores_{P}.npz", table=b.u.d.table[slot], **raw)
            judge(name, P, slot, res)

        def judge(name, P, slot, res):
            for who, r in res.items():
                r = [best(sc, own, slot, l) for sc, own, l in r]
                miss, away, cut, same = (np.array(q) for q in zip(*r))
                print(f"RES {'WRONG' if miss.any() else 'ok   '} {name} {P}: {who}, last sparse layer: {int((miss > 0).sum())} of {len(r)} lists are not the 511 best of the device's scores, {int(miss.sum())} groups, at most {away.max():.4f} from the cut; cut at {cut.min():.2f} to {cut.max():.2f} (first window -16 to 16), up to {same.max()} groups with its score [{time.time() - t0:.0f} s]", flush=True)
                bad.extend([(name, P, who, "exact choice")] if miss.any() else [])

        def ordinary(seq, P, slot, count=N):
            b.snapshot_load(1, slot, P)
            x = []
            for i in range(count):
                u.force([int(q) for q in seq[i : i + 3]], P + i, slot, GREEDY)
                u.step()
                ttnn.synchronize_device(m)
                x.append(u.d.read_logits().reshape(-1)[:120832].copy())
            return np.stack(x)

        def compare(name, P, seq, slot, plans=None, N=N):
            """slot's state behind P is in snapshot 1"""
            plans = plans or {"4 rows": [4], "2, then 4 rows": [2, 4]}
            one, l1 = passes(seq, P, slot, [1], count=N)
            runs = {"single rows again": passes(seq, P, slot, [1], count=N)} | {k: passes(seq, P, slot, s, count=N) for k, s in plans.items()}
            runs["row 0 before 3 wrong drafts"] = passes(seq, P, slot, [4], wrong=True, count=N)
            look(name, P)
            kept["first"] = np.ones(1)  # the lists are those of the first sparse layers
            kept[f"{name}_{P}"], kept[f"{name}_{P}_lists"] = one, l1
            if against:
                d = (known[f"{name}_{P}"].view(np.uint32) != one.view(np.uint32)).any(1)
                print(f"RES {'WRONG' if d.any() else 'ok   '} {name} {P}: single rows against the other run's: {int(d.sum())} of {N} positions differ", flush=True)
                bad.extend([(name, P, "against")] if d.any() else [])
                if (old := known.get(f"{name}_{P}_lists")) is not None:
                    a, c = ([[t[4 : 4 + t[0]] for t in x.reshape(-1, x.shape[-1])] for x in (old, l1)])
                    sets = np.array([len(p) != len(q) or (np.sort(p) != np.sort(q)).any() for p, q in zip(a, c)])
                    order = np.array([len(p) != len(q) or (p != q).any() for p, q in zip(a, c)])
                    at = [tuple(int(v) for v in np.unravel_index(i, l1.shape[:3])) for i in np.flatnonzero(sets)[:4]]
                    print(f"RES {'WRONG' if sets.any() else 'ok   '} {name} {P}: lists against the other run's: {int(sets.sum())} of {len(sets)} hold other groups, (chip, position, layer of 5) {at}; {int((order & ~sets).sum())} the same groups in another order", flush=True)
                    far_ = np.array([len(np.setdiff1d(p, q)) for p, q in zip(a, c)]).reshape(l1.shape[:3]).sum(0)
                    print(f"RES       {name} {P}: by layer, positions of {N} with other groups {(far_ > 0).sum(0).tolist()}, groups of 512 mean {far_.mean(0).round(1).tolist()}, most {far_.max(0).tolist()}; lists of the first of them: {int((order & ~sets).reshape(l1.shape[:3])[:, :, 0].sum())} in another order", flush=True)
                    bad.extend([(name, P, "against, groups")] if sets.any() else [])
                same = "first" in known and old is not None and not sets.reshape(l1.shape[:3])[:, :, 0].any()
                print(f"RES {'ok   ' if same else 'WRONG'} {name} {P}: the same groups in the first sparse layer as in the other run{'' if 'first' in known else ', whose file has no lists of it'}", flush=True)
                bad.extend([] if same else [(name, P, "groups of the first sparse layer")])
            far = np.arange(N) + P >> 2 > 511  # these choose 511 groups, and have their own one
            for what_, l in {"single rows": l1, **{k: v[1] for k, v in runs.items()}}.items():
                n = l[..., 0][:, far].sum(0)  # over the chips
                if (n != 512).any():
                    print(f"RES WRONG {name} {P}: {what_}: {sorted(set(n.ravel().tolist()))[:6]} groups instead of 512", flush=True)
                    bad.append((name, P, what_, "groups"))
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
            o = kept[f"{name}_{P}_one"] = ordinary(seq, P, slot, N)
            for n_, x in (("single rows", one), (next(iter(plans)), runs[next(iter(plans))][0])):
                kl, top = metrics.compare(o, x)
                print(f"RES       {name} {P}: one-user program || {n_}: KL {np.mean(kl):.5f} max {np.max(kl):.3f}, top-1 {100 * np.mean(top):.1f} [{time.time() - t0:.0f} s]", flush=True)

        def rounds(name, P, seq, slot, n=200, grow=None):
            """grow: blocks for the slot's table behind P, one at a time"""
            hot = Sampling(0.9, 1000 + P)
            b.snapshot_load(1, slot, P)
            v.block([int(q) for q in seq[:3]], P, slot, hot)
            want = [int(v.tokens(v.step())[0]) for _ in range(n)]
            b.snapshot_load(1, slot, P)
            c0, step, got = b.spec.counts(), Reload(np.array([slot], np.int32), np.array([P], np.int32), np.array([seq[:3]], np.int32), [hot]), []
            if grow:
                b.write_pages(slot, P // 256, [0])
            for i in range(n):
                if grow and (P + i) % 256 == 0:
                    b.write_pages(slot, (P + i) // 256, [grow[(P + i) // 256 - P // 256], 0])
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
        if "ties" in what:
            ids, base, B = np.r_[[PAD_ID, PAD_ID], np.asarray(Golden("own_swe32k").tokens[: BASE + N + 8])].astype(np.int32), np.arange(1, 17), 4096
            b.write_pages(0, 0, np.r_[base, 0])
            for at in range(0, B, 2048):
                b.prefill(0, ids[at : at + 2050], at, at + 2048, "none", None)
            b.snapshot_save(0, B, 1)
            for i, P in enumerate([160 * B, 256 * B - 512]):
                b.write_pages(1, 0, np.r_[np.resize(base, P // 256), 100 + 2 * i, 101 + 2 * i, 0][:4096])
                compare("ties", P, ids[B:], 1)
        if "edge" in what:
            ids, P = np.r_[[PAD_ID, PAD_ID], np.load(LONG)["body"][:4096]].astype(np.int32), 1792
            for turn in range(times):
                b.write_pages(0, 0, np.r_[np.arange(1, 11), 0])
                print(f"RES edge: starts, {turn + 1} of {times} [{time.time() - t0:.0f} s]", flush=True)
                faulthandler.dump_traceback_later(60)
                b.prefill(0, ids[: P + 2], 0, P, "none", None)
                ttnn.synchronize_device(m)
                faulthandler.cancel_dump_traceback_later()
                print(f"RES edge: {P} tokens read [{time.time() - t0:.0f} s]", flush=True)
                b.snapshot_save(0, P, 1)
                b.write_pages(1, 0, np.r_[np.arange(1, 8), 20, 21, 22, 0])
                compare("edge", P, ids[P:], 1, {f"{k}, then 4 rows": [k, 4] for k in (1, 2, 3)}, 300)
                if "rounds" in what:
                    rounds("edge", P, ids[P:], 1, 400)
        if "pages" in what:
            ids, P = np.r_[[PAD_ID, PAD_ID], np.load(LONG)["body"][:4096]].astype(np.int32), 1792
            b.write_pages(0, 0, np.r_[np.arange(1, 8), 0])
            b.prefill(0, ids[: P + 2], 0, P, "none", None)
            b.snapshot_save(0, P, 1)
            b.write_pages(1, 0, np.r_[np.arange(1, 8), 20, 21, 22, 0])
            rounds("pages", P, ids[P:], 1, 700, [20, 21, 22])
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
                if save:
                    np.savez(save, **kept)
                if "rows" in what:
                    ring = Reader(b)
                    passes(ids[P:], P, 3, [4])
                    mine = ring.ring(3, P + N, N)
                    ordinary(ids[P:], P, 3)
                    np.savez(f"{save[:-4]}_rows_{P}.npz", layers=np.array(u.d.swa), before=ring.ring(2, P, 8), **{"pass": mine, "one": ring.ring(3, P + N, N)})
                    print(f"RES       text {P}: rows of the window layers saved [{time.time() - t0:.0f} s]", flush=True)
                if "exact" in what:
                    exact("text", P, ids[P:], 3)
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
                look("fork", P)
                np.save(f"{d}/pass_{P}.npy", x[first:])
                kl, top = metrics.compare(np.load(f"{d}/dev_{P}.npy", mmap_mode="r")[: n - 1], x[first : first + n - 1])
                print(f"RES fork {P}: {n - 1} model-written positions, one-user program || pass of 4 rows: KL {np.mean(kl):.5f} max {np.max(kl):.3f}, top-1 {100 * np.mean(top):.2f}; {share[0] - before[0]} of {share[1] - before[1]} batches in parts [{time.time() - t0:.0f} s]", flush=True)
        print(f"RES batches in parts (more than {NU} units on the chip): {share[0]} of {share[1]}", flush=True)
        ttnn.synchronize_device(m)
        mem = v.d.read()
        print(f"RES the device's counts, all sparse layers: {looked[0]} further parts, {looked[1]} of {looked[2]} cuts outside the first window of scores", flush=True)
        if not looked[2] and {"text", "repeated", "ties", "edge", "forks"} & set(what):
            bad.append("no cut was looked at")
        # a job with a long case must have had batches in parts. edge alone cannot: 4 rows at position 2100 have at most 4 x 17 = 68 units of 8 groups on a chip, 72 fit
        if not share[0] and ({"text", "repeated", "ties", "forks"} & set(what) or NU < 68):
            bad.append("no batch ran in parts: not tested")
        if save:
            np.savez(save, **kept)
        stuck = v.d.stuck(mem)
        print("RES waits that gave up:", stuck[:4], flush=True)
        b.close()
    print("RES", f"FAIL {bad}" if bad else "PASS")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(sys.argv[1:] or ["repeated"])
