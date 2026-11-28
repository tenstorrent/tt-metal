#!/usr/bin/env python3
"""t874: fit per-step, per-member, per-tile and per-table times of the sparse ring compute kernel to #840's
per-core profile, simulate each head's K/V chain (cores in lock step behind a 4-entry K/V buffer, fed by the
chain's first core), set predicted end times beside the measured ones, then size on the Sol masks:
  B  a step-aware balance cost (the fitted time of a unit) through the same planner, and its bounds
  C  member tables built outside the compute cores (table terms set to 0), and what a core builds
All times are profiled ms (the profiler adds 2.3% to a call).

  fit874.py <percore.json> <profiled mask.npz> <out.json> <mask.npz> [...]
"""
import json
import sys
import time

import numpy as np

import replay874 as R
from check874 import measured

CASE = "9600/sparse:sol:s5l24"
FETCH = 2.94 / 582  # ms a piece, DRAM fetch on the chain's first core (reader slot 23)
MC = np.array([0.83, 1.44, 2.08, 1.28, 0.85, 1.43, 1.44, 0.71, 1.31, 2.09, 1.41, 0.83, 1.46, 1.57]) / 582  # multicast
DEV = lambda chip: chip % 4 if chip < 16 else 7 - chip % 4
REG = ("one", "groups", "members", "tiles", "pool_steps", "pool_members", "units", "calls", "pops")
TAB = ("calls", "scan", "members", "tiles")


def feats(c, names):
    t = dict(c["tot"], one=1, units=sum(c["units"]))
    return [t[n] for n in names]


def slot(r, k, i=0):
    return r["slots"].get(str(k), [0, 0])[i]


def fit(meas, rep):
    X, XT, y, yt, info = [], [], [], [], []
    for chip, m in sorted(meas.items()):
        for i, r in enumerate(m["rows"]):
            c = rep["dev"][DEV(chip)][i]
            X.append(feats(c, REG))
            XT.append(feats(c, TAB))
            yt.append(slot(r, 32))
            y.append(r["start"] + r["life"] - r["s"][0] - slot(r, 20) - slot(r, 27) - slot(r, 17) - slot(r, 32))
            info.append((c["chain"], slot(r, 17) / max(slot(r, 17, 1), 1), slot(r, 16), r["s"][0], rep["kinds"][DEV(chip)]))
    X, XT, y, yt = (np.array(a, float) for a in (X, XT, y, yt))
    chain = np.array([a[0] for a in info])
    pop = np.array([a[1] for a in info])
    eps = float(min(np.median(pop[chain]), np.median(pop[~chain])))
    b, bt = np.linalg.lstsq(X, y, rcond=None)[0], np.linalg.lstsq(XT, yt, rcond=None)[0]
    r2 = lambda A, v, c: 1 - ((A @ c - v) ** 2).sum() / ((v - v.mean()) ** 2).sum()
    s0 = np.array([a[3] for a in info])
    planned = np.array([a[4] == "planned" for a in info])
    out = dict(beta=dict(zip(REG, b)), tab=dict(zip(TAB, bt)), pop=eps, r2=r2(X, y, b), r2_tab=r2(XT, yt, bt),
               rms=float(np.sqrt(((X @ b - y) ** 2).mean())), rms_tab=float(np.sqrt(((XT @ bt - yt) ** 2).mean())),
               pop_ms=[float(np.median(pop[chain])), float(np.median(pop[~chain]))], plan_wait=float(np.mean([a[2] for a in info])),
               t0=dict(planned=float(s0[planned].mean()), static=float(s0[~planned].mean()) if (~planned).any() else float(s0.mean())),
               work_mean=float(y.mean()), tab_mean=float(yt.mean()))  # fmt: skip
    return out


def chains(dev):
    """-> [(head, [core index..])] of a device's one-head cores, in core order (the first one feeds the chain)."""
    out = {}
    for i in range(R.CORES):
        if R.SPLIT.one_head(i):
            out.setdefault(R.SPLIT.start(i) // R.NB, []).append(i)
    return sorted(out.items())


def call_work(cores, p, f, tables=1.0):
    b, tb = f["beta"], f["tab"]
    up = np.array([c["units"][p] for c in cores], float)
    g, m, t = (np.stack([c["per_pass"][p][k] for c in cores], 1).astype(float) for k in range(3))
    n = cores[0]["per_pass"][p][3].astype(float)[:, None]
    w = b["groups"] * g + b["members"] * m + b["tiles"] * t + b["calls"] + (b["pops"] + f["pop"]) * n
    w = w + tables * (tb["calls"] + tb["scan"] * up[None] * n + tb["members"] * m + tb["tiles"] * t)
    pool = b["pool_steps"] * np.ceil(up / R.POOL_GROUP) + b["pool_members"] * up + b["pops"] + f["pop"]
    end = b["one"] / R.PASSES + b["units"] * up
    return w, n[:, 0].astype(int), pool, end


def sim_chain(cores, head, f, t0, tables=1.0, level=False):
    """Lock-step chain: -> end time of each core, its wait, and sum over calls of (max, mean) work."""
    k = len(cores)
    t, popped, d_prev, wait, smax, smean = np.full(k, t0), [], t0, np.zeros(k), 0.0, 0.0
    for p in range(R.PASSES):
        w, n, pool, end = call_work(cores, p, f, tables)
        seq = [(pool, 1)] * R.POOL_CHUNKS + [(w[j], n[j]) for j in range(len(n))]
        for wj, nj in seq:
            if level:
                wj = np.full(k, wj.mean())
            for _ in range(nj):
                own = popped[-R.PAGES][0] if len(popped) >= R.PAGES else t0
                oth = popped[-R.PAGES][1:].max() if len(popped) >= R.PAGES and k > 1 else t0
                d_prev = max(max(d_prev, own) + FETCH, oth) + MC[head]
                popped.append(None)  # filled below (a pair's first piece is popped with its second)
            start = np.maximum(t, d_prev)
            wait += start - t
            t = start + wj
            for i in range(nj):
                popped[-1 - i] = t
            smax += wj.max()
            smean += wj.mean()
        t = t + (end.mean() if level else end)
    return t, wait, smax, smean


def predict(rep, f, tables=1.0, level=False):
    """-> per device: chain ends [14], two-head core ends, and the within-chain sums."""
    out = []
    for s in range(R.S):
        cores, t0 = rep["dev"][s], f["t0"]["planned" if rep["kinds"][s] == "planned" else "static"]
        ends, waits, lock = [], [], []
        for head, idx in chains(s):
            t, w, smax, smean = sim_chain([cores[i] for i in idx], head, f, t0, tables, level)
            ends.append(float(t.max()))
            waits.append(float(w.mean()))
            lock.append((smax, smean, max(sum(call_work([cores[i] for i in idx], p, f, tables)[0].sum(0) for p in range(R.PASSES)))))  # fmt: skip
        two = []
        for i, c in enumerate(cores):
            if not c["chain"]:
                tb = sum(f["tab"][n] * v for n, v in zip(TAB, feats(c, TAB)))
                two.append(t0 + sum(f["beta"][n] * v for n, v in zip(REG, feats(c, REG))) + f["pop"] * c["tot"]["pops"] + tables * tb)  # fmt: skip
        out.append(dict(ends=ends, waits=waits, lock=lock, two=two, last=max(ends + two), mean_chain=float(np.mean(ends))))
    return out


def summary(pred):
    last = np.array([d["last"] for d in pred])
    w = np.array([len(c) for _, c in chains(0)], float)
    core_mean = np.array([(np.dot(d["ends"], w) + sum(d["two"])) / R.CORES for d in pred])
    crit = int(last.argmax())
    lk = np.array(pred[crit]["lock"])
    return dict(call=float(last.max()), last_minus_mean_core=float((last - core_mean).mean()), slow_chip_minus_mean=float(last.max() - last.mean()),
                chains_level=float(max(d["mean_chain"] for d in pred)), lock_max_minus_mean=float((lk[:, 0] - lk[:, 1]).mean()),
                lock_max_minus_core_max=float((lk[:, 0] - lk[:, 2]).mean()), two_head_last=float(max(max(d["two"]) for d in pred)))  # fmt: skip


def step_cost(t5, f):
    """The fitted time of a unit in a one-head core, in units of 1/8 of the old cost's block (integer)."""
    b, tb = f["beta"], f["tab"]
    P = R.piece_sums(t5)
    pairs = np.zeros(P.shape[:-1] + (R.NPIECE + 1,), P.dtype)
    pairs[..., : R.NPIECE] = P
    mc = (pairs[..., : R.NPIECE].reshape(P.shape[:-1] + (R.NPIECE // 2, 2)).sum(-1) > 0).sum((-1, -2))  # member calls
    tiles = t5.astype(np.int32).sum((-1, -2))
    blocks = (t5 > 0).sum((-1, -2))
    pieces = 2 * sum(R.LIVE)
    ms = (b["members"] + tb["members"]) * mc + (b["tiles"] + tb["tiles"] + b["groups"] / R.QK_TILES) * tiles + b["units"] + tb["scan"] * pieces + b["pool_members"] * 2 * R.POOL_CHUNKS  # fmt: skip
    per_block = float(np.polyfit(blocks.ravel(), ms.ravel(), 1)[0])
    return np.minimum(np.maximum(np.rint(ms / per_block * 8), 1), 65535).astype(np.int64), per_block


def redeal(t5, base, f, mode):
    """The base plan's tables with each chain's units dealt again among its cores and passes (unit counts kept):
    "stride": in Q block order, one a (core, pass) in turn; "lock": heaviest first to the (core, pass) that adds
    least to the sum over calls of the chain's largest per-call work (what a chain in lock step pays)."""
    P5, b, tb = R.piece_sums(t5), f["beta"], f["tab"]
    tables = [[list(t) for t in dev] for dev in base["tables"]]
    for s in range(R.S):
        calls, _ = R.pair_calls([(r, list(range(R.LIVE[r]))) for r in R.ring_order(s, R.RING)], R.POOL_CHUNKS % R.PAGES)
        for head, idx in chains(s):
            units = [e for i in idx for e in tables[s][i]]
            src = [(base["partners"][s][e[0] % R.NB] if e[1] else (s, e[0] % R.NB)) for e in units]
            W = R.widths(np.stack([P5[d, head, bb] for d, bb in src]), calls).astype(float)
            V = (b["members"] + tb["members"]) * (W > 0) + (b["tiles"] + tb["tiles"]) * W
            slots = [(i, p) for i in idx for p in range(R.PASSES)]
            room = {(i, p): (len(tables[s][i]) // 2 if p == 0 else len(tables[s][i]) - len(tables[s][i]) // 2) for i, p in slots}
            got = {sl: [] for sl in slots}
            if mode == "stride":
                k = 0
                for u in sorted(range(len(units)), key=lambda q: units[q][0]):
                    while len(got[slots[k % len(slots)]]) >= room[slots[k % len(slots)]]:
                        k += 1
                    got[slots[k % len(slots)]].append(u)
                    k += 1
            else:
                load = {sl: np.zeros(W.shape[1]) for sl in slots}
                peak = [np.zeros(W.shape[1]) for _ in range(R.PASSES)]
                for u in np.argsort(-V.sum(1), kind="stable"):
                    best = None
                    for sl in slots:
                        if len(got[sl]) < room[sl]:
                            key = (float(np.maximum(peak[sl[1]], load[sl] + V[u]).sum() - peak[sl[1]].sum()), float(load[sl].sum()))
                            if best is None or key < best[0]:
                                best = (key, sl)
                    sl = best[1]
                    got[sl].append(u)
                    load[sl] += V[u]
                    peak[sl[1]] = np.maximum(peak[sl[1]], load[sl])
            for i in idx:
                tables[s][i] = [units[u] for p in range(R.PASSES) for u in sorted(got[(i, p)], key=lambda q: units[q][0])]
    out = R.replay(t5, tables=tables, partners=base["partners"])
    out["kinds"] = base["kinds"]
    return out


if __name__ == "__main__":
    meas = measured(sys.argv[1], CASE)
    t = time.time()
    t5 = R.load_mask(sys.argv[2])
    rep = R.replay(t5)
    print("replay %.1f s" % (time.time() - t))
    f = fit(meas, rep)
    print("fit", json.dumps(f, default=float))
    pred = predict(rep, f)
    # predicted against measured: chain ends, a chip's last core, the spreads
    pe, me, pl, ml, mm = [], [], [], [], []
    for chip, m in sorted(meas.items()):
        end = np.array([r["start"] + r["life"] for r in m["rows"]])
        d = pred[DEV(chip)]
        for (head, idx), e in zip(chains(0), d["ends"]):
            pe.append(e)
            me.append(end[idx].max())
        pl.append(d["last"])
        ml.append(end.max())
        mm.append(end.mean())
    pe, me, pl, ml, mm = (np.array(a) for a in (pe, me, pl, ml, mm))
    val = dict(chain_r=float(np.corrcoef(pe, me)[0, 1]), chain_rms=float(np.sqrt(((pe - me) ** 2).mean())), chain_bias=float((pe - me).mean()),
               chain_sd_meas=float(me.std()), chain_sd_pred=float(pe.std()), last_pred=float(pl.max()), last_meas=float(ml.max()),
               chip_last_r=float(np.corrcoef(pl, ml)[0, 1]), meas_last_minus_mean=float((ml - mm).mean()), meas_slow_minus_mean=float(ml.max() - ml.mean()),
               pred=summary(pred), wait_pred=float(np.mean([np.mean(d["waits"]) for d in pred])))  # fmt: skip
    print("validate", json.dumps(val))
    out = dict(fit=f, validate=val, masks={})
    for path in sys.argv[4:]:
        t5 = R.load_mask(path)
        base = R.replay(t5)
        cost, per_block = step_cost(t5, f)
        new = R.replay(t5, cost=cost)
        nosw = R.replay(t5, swap=False)
        cores = [c for d in base["dev"] for c in d]
        lock, stride = (summary(predict(redeal(t5, base, f, mode), f)) for mode in ("lock", "stride"))
        keep, MC = MC, np.full(R.H, MC.min())
        mc_min = summary(predict(base, f))
        MC = keep
        row = dict(
            kept=float((t5 > 0).mean()), kinds=base["kinds"], kinds_new=new["kinds"], swaps=sum(p is not None for d in base["partners"] for p in d) // 2,
            swaps_new=sum(p is not None for d in new["partners"] for p in d) // 2, per_block_ms=per_block,
            base=summary(predict(base, f)), step_cost=summary(predict(new, f)), level=summary(predict(base, f, level=True)),
            lock_deal=lock, stride_deal=stride, mc_min=mc_min, no_swap=summary(predict(nosw, f)), no_tables=summary(predict(base, f, tables=0.0)), third_tables=summary(predict(base, f, tables=1 / 3)),
            builds=float(np.mean([c["tot"]["calls"] for c in cores])), empty=float(np.mean([sum(int((pp[1] == 0).sum()) for pp in c["per_pass"]) for c in cores if c["chain"]])),
            members=float(np.mean([c["tot"]["members"] for c in cores])), scan=float(np.mean([c["tot"]["scan"] for c in cores])),
            table_ms=float(np.mean([sum(f["tab"][n] * v for n, v in zip(TAB, feats(c, TAB))) for c in cores])))  # fmt: skip
        out["masks"][path.split("/")[-1]] = row
        print(path.split("/")[-1], json.dumps(row))
        json.dump(out, open(sys.argv[3], "w"), indent=1, default=float)
    names = ("step_cost", "lock_deal", "stride_deal", "level", "no_tables", "third_tables", "mc_min", "no_swap")
    rows = list(out["masks"].values())
    out["mean"] = dict(call=float(np.mean([r["base"]["call"] for r in rows])), chains_level=float(np.mean([r["base"]["call"] - r["base"]["chains_level"] for r in rows])),
                       devices_level=float(np.mean([r["base"]["slow_chip_minus_mean"] for r in rows])), last_minus_mean_core=float(np.mean([r["base"]["last_minus_mean_core"] for r in rows])))  # fmt: skip
    for n in names:
        sv = [r["base"]["call"] - r[n]["call"] for r in rows]
        out["mean"][n] = dict(mean=float(np.mean(sv)), min=float(np.min(sv)), max=float(np.max(sv)))
    layers = {}
    for path in sys.argv[4:]:
        layers.setdefault(path.split("layer")[-1], []).append(path)
    out["same_mask_across_steps"] = {k: float((np.load(v[0])["mask"] != np.load(v[1])["mask"]).mean()) for k, v in layers.items() if len(v) == 2}
    json.dump(out, open(sys.argv[3], "w"), indent=1, default=float)
    print("mean", json.dumps(out["mean"]))
    print("differing mask bits between the two steps, by layer", json.dumps(out["same_mask_across_steps"]))
    print("FIT874 DONE")
