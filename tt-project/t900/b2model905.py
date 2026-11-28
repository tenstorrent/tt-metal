#!/usr/bin/env python3
"""t905 step 2: B2 deals a planner could compute, run through task 874's time model (fit874.py, replay874.py).

Task 874's "lock" deal used the fitted time of every unit in every K/V call (about 160 values a unit). A planner on the
balance core gets a few integers a unit. Here each chain's units (unit counts per core and pass kept, as in 874) are
dealt again from kept-block counts per K region:
  lock      874's deal, as the reference (fitted ms per call)
  g<N>      the same greedy on N regions of kept-block counts: heaviest unit first to the (core, pass) that adds
            least to the sum over regions of the chain's largest load
  home<N>   no greedy: units sorted by (region holding most of their kept blocks, cost), dealt one a slot in turn
Regions: the 8 source shards in the device's ring order, grouped or cut in equal parts.
`iters` counts the greedy's inner-loop passes a device (units x open slots x regions): its cost on the balance core.

  b2model905.py <fit874.json> <out.json> <mask.npz> [...]
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t874")
import fit874 as F  # noqa: E402
import replay874 as R  # noqa: E402

REGIONS = {"g2": (4, 1), "g4": (2, 1), "g8": (1, 1), "g16": (1, 2), "g24": (1, 3), "home8": (1, 1), "home24": (1, 3)}


def region_costs(B, order, group, cut):
    """B [units, shard, K block] kept -> [units, regions]: ring positions in groups of `group`, each cut in `cut` parts."""
    x = B[:, order, :].reshape(B.shape[0], R.S // group, group, cut, R.NB // cut)
    return x.sum((2, 4)).reshape(B.shape[0], -1).astype(np.int64)


def greedy(V, slots, room):
    got, load = {sl: [] for sl in slots}, {sl: np.zeros(V.shape[1], V.dtype) for sl in slots}
    peak, iters = [np.zeros(V.shape[1], V.dtype) for _ in range(R.PASSES)], 0
    for u in np.argsort(-V.sum(1), kind="stable"):
        best = None
        for sl in slots:
            if len(got[sl]) < room[sl]:
                iters += V.shape[1]
                key = (float(np.maximum(peak[sl[1]], load[sl] + V[u]).sum() - peak[sl[1]].sum()), float(load[sl].sum()))
                if best is None or key < best[0]:
                    best = (key, sl)
        sl = best[1]
        got[sl].append(u)
        load[sl] += V[u]
        peak[sl[1]] = np.maximum(peak[sl[1]], load[sl])
    return got, iters


def by_home(V, slots, room):
    got, k = {sl: [] for sl in slots}, 0
    for u in sorted(range(V.shape[0]), key=lambda q: (int(V[q].argmax()), -int(V[q].sum()))):
        while len(got[slots[k % len(slots)]]) >= room[slots[k % len(slots)]]:
            k += 1
        got[slots[k % len(slots)]].append(u)
        k += 1
    return got, 0


def redeal(t5, base, f, mode):
    P5, b, tb = R.piece_sums(t5), f["beta"], f["tab"]
    tables, iters = [[list(t) for t in dev] for dev in base["tables"]], 0
    for s in range(R.S):
        order = R.ring_order(s, R.RING)
        calls, _ = R.pair_calls([(r, list(range(R.LIVE[r]))) for r in order], R.POOL_CHUNKS % R.PAGES)
        for head, idx in F.chains(s):
            units = [e for i in idx for e in tables[s][i]]
            src = [(base["partners"][s][e[0] % R.NB] if e[1] else (s, e[0] % R.NB)) for e in units]
            if mode == "lock":
                W = R.widths(np.stack([P5[d, head, bb] for d, bb in src]), calls).astype(float)
                V = (b["members"] + tb["members"]) * (W > 0) + (b["tiles"] + tb["tiles"]) * W
            else:
                V = region_costs(np.stack([t5[d, head, bb] > 0 for d, bb in src]), order, *REGIONS[mode])
            slots = [(i, p) for i in idx for p in range(R.PASSES)]
            room = {(i, p): (len(tables[s][i]) // 2 if p == 0 else len(tables[s][i]) - len(tables[s][i]) // 2) for i, p in slots}
            got, n = (by_home if mode.startswith("home") else greedy)(V, slots, room)
            iters += n
            for i in idx:
                tables[s][i] = [units[u] for p in range(R.PASSES) for u in sorted(got[(i, p)], key=lambda q: units[q][0])]
    out = R.replay(t5, tables=tables, partners=base["partners"])
    out["kinds"] = base["kinds"]
    return out, iters / R.S


if __name__ == "__main__":
    f = json.load(open(sys.argv[1]))["fit"]
    modes = ["lock"] + list(REGIONS)
    res = {}
    for path in sys.argv[3:]:
        t5 = R.load_mask(path)
        base = R.replay(t5)
        call = F.summary(F.predict(base, f))["call"]
        own = float(np.mean([(t5[s, :, :, s] > 0).sum() / max((t5[s] > 0).sum(), 1) for s in range(R.S)]))
        row = dict(base=call, own_shard_share=own, kinds=base["kinds"])
        for m in modes:
            new, iters = redeal(t5, base, f, m)
            row[m] = dict(saving=call - F.summary(F.predict(new, f))["call"], iters=iters)
        res[path.split("/")[-1]] = row
        print(path.split("/")[-1], "base %.2f own %.2f" % (call, own), " ".join("%s %+.2f" % (m, row[m]["saving"]) for m in modes), flush=True)
        json.dump(res, open(sys.argv[2], "w"), indent=1)
    print("iters a device:", " ".join("%s %.0f" % (m, np.mean([r[m]["iters"] for r in res.values()])) for m in modes))
    print("mean saving:", " ".join("%s %+.2f" % (m, np.mean([r[m]["saving"] for r in res.values()])) for m in modes))
    print("median saving:", " ".join("%s %+.2f" % (m, np.median([r[m]["saving"] for r in res.values()])) for m in modes))
    print("B2MODEL905 DONE")
