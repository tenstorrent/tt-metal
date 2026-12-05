#!/usr/bin/env python3
"""Task 1360: tables, per-arm verdicts, ranks and the better-than-8+3 lines from ROWS.jsonl, by RULE-SEEDS.txt.

  table1360.py ROWS.jsonl [section ...]     sections: A start picture, S streams, X scenes, M Mystic, L LightX2V, B better
"""
import collections
import json
import sys

SRC = ["1360", "1317", "1324", "1315", "1328", "1334", "1352", "1280", "1236", "1320", "1321", "1205"]  # this task's own job first: its 8+3 reference is of the same job
SUF = {"": 0, "-w": 1, "-c1": 2, "-c2": 9}
WINS = ("text", "leaves")


def load(path):
    out = []
    for line in open(path):
        r = json.loads(line)
        if "windows" in r:
            r["size"] = "%dx%d" % (r["w"], r["h"])
            out.append(r)
    return out


def pick(rows, **want):
    """One row per (arm, seed): the preferred source first (the tree of task 1324's clips, plain clip before warm-up)."""
    got = {}
    for r in rows:
        if any((r[k] not in v if isinstance(v, (tuple, list, set)) else r[k] != v) for k, v in want.items()):
            continue
        if r["suf"] == "-c2":
            continue
        k = (r["arm"], r["seed"])
        rank = (SRC.index(r["src"]), SUF[r["suf"]], r["label"])
        if k not in got or rank < got[k][0]:
            got[k] = (rank, r)
    return {k: v[1] for k, v in got.items()}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def verdict(rs):
    """The rule's GENERAL line on the R values of the counted (still) seeds of one arm."""
    n, k = len(rs), sum(r >= 1.3 for r in rs)
    if n < 5:
        return "%d/%d (under 5 seeds: no verdict)" % (k, n)
    if k == n:
        return "%d/%d on every seed" % (k, n)
    if k >= 0.8 * n:
        return "%d/%d general" % (k, n)
    if n - k > n / 2:
        return "%d/%d not general" % (k, n)
    return "%d/%d mixed" % (k, n)


def table(title, sel, win="text", seeds=None, key="windows"):
    arms = sorted({a for a, _ in sel})
    print("\n== %s | window: %s" % (title, win))
    print("%-10s %-22s %6s %6s %6s %5s %6s %6s  %s" % ("arm", "pulse on seeds", "L", "plain", "P", "R", "F", "detail",
                                                    "per seed P/R (src; ~ not still, left out)"))
    out = {}
    for a in arms:
        cells, cnt = [], []
        for (aa, s), r in sorted(sel.items()):
            if aa != a or (seeds and s not in seeds):
                continue
            m = r[key][win] if key == "windows" else r.get("pick")
            if m is None:
                cells.append("s%d:no still window" % s)
                continue
            mark = "" if m["still"] else "~"
            cells.append("s%d:%s%.3f/%.2f(%s%s)" % (s, mark, m["P"], m["R"], r["src"], r["suf"]))
            if m["still"]:
                cnt.append((s, m))
        if not cnt:
            print("%-10s %-22s %s" % (a, "no counted seed", " ".join(cells)))
            continue
        ms = [m for _, m in cnt]
        out[a] = {s: m for s, m in cnt}
        print("%-10s %-22s %6.3f %6.3f %6.3f %5.2f %6.3f %6.2f  %s" % (
            a, verdict([m["R"] for m in ms]), mean(m["L"] for m in ms), mean(m["plain"] for m in ms),
            mean(m["P"] for m in ms), mean(m["R"] for m in ms), mean(m["F"] for m in ms), mean(m["detail"] for m in ms),
            " ".join(cells)))
    return out


def better(name, arm, ref, text, leaves):
    """The rule's four lines for one arm against the reference, on the counted seeds both have."""
    sh = sorted(set(text.get(arm, {})) & set(text.get(ref, {})) & set(leaves.get(arm, {})) & set(leaves.get(ref, {})))
    if not sh:
        print("  %-9s vs %-6s %s: no shared counted seed" % (arm, ref, name))
        return None
    f = lambda t, a, k: mean(t[a][s][k] for s in sh)
    p, p0, pl, pl0 = f(text, arm, "P"), f(text, ref, "P"), f(text, arm, "plain"), f(text, ref, "plain")
    ft, ft0, fl, fl0 = f(text, arm, "F"), f(text, ref, "F"), f(leaves, arm, "F"), f(leaves, ref, "F")
    d, d0 = f(text, arm, "detail"), f(text, ref, "detail")
    by = sum(text[arm][s]["P"] <= 0.9 * text[ref][s]["P"] for s in sh)
    l1, l2, l3, l4 = p <= 0.9 * p0, pl <= 0.9 * pl0, ft <= 1.03 * ft0 and fl <= 1.03 * fl0, by >= 2 / 3 * len(sh)
    ok = l1 and l2 and l3 and l4
    soft = d < 0.9 * d0
    word = ("better" + (" but softer (a proposal, no pass)" if soft else "")) if ok else "not better"
    if len(sh) < 3:
        word = ("a lead on %d seed(s)" % len(sh) if ok else "no lead on %d seed(s)" % len(sh)) + (", softer" if soft and ok else "")
    print("  %-9s vs %-6s %-9s seeds %s: P %.3f/%.3f (%s) plain %.3f/%.3f (%s) F text %.3f/%.3f leaves %.3f/%.3f (%s) "
          "by seed %d/%d (%s) detail %.2f/%.2f -> %s" % (
              arm, ref, name, ",".join(map(str, sh)), p, p0, "ok" if l1 else "miss", pl, pl0, "ok" if l2 else "miss",
              ft, ft0, fl, fl0, "ok" if l3 else "miss", by, len(sh), "ok" if l4 else "miss", d, d0, word))
    return ok and len(sh) >= 3 and not soft


def main():
    rows = load(sys.argv[1])
    want = set(sys.argv[2:]) or set("ASXMLBT")
    full = dict(model="erosmax", size="1344x768")
    if "A" in want:
        for ex in ("kept1324", "kept1324s"):
            for w in WINS:
                table("A start picture ex4s, ErosMax, 1344x768, export %s" % ex, pick(rows, scene="ex4", job="s", export=ex, **full), w)
        for ex in ("lossless", "e1324", "e1324s", "esrv", "esrvs"):
            for w in WINS:
                table("A start picture ex4s, ErosMax, 1344x768, export %s" % ex, pick(rows, scene="ex4", job="s", export=ex, **full), w)
        for size in ("896x512", "1120x640"):
            for ex in ("kept1324", "kept1324s"):
                table("A beside: start picture ex4s, ErosMax, %s (windows scaled), export %s" % (size, ex),
                      pick(rows, scene="ex4", job="s", export=ex, model="erosmax", size=size), "text")
    if "S" in want:
        for ex in ("kept1324", "kept1324s", "lossless", "e1324", "e1324s", "esrv", "esrvs"):
            for w in WINS:
                table("S stream ex4fl, ErosMax, 1344x768, export %s" % ex, pick(rows, scene="ex4", job="fl", export=ex, **full), w)
        table("S beside: stream ex4fl, ErosMax with the tree's own matmuls, lossless",
              pick(rows, scene="ex4", job="fl", export="lossless", model="erosmax-treemm"), "text")
    if "X" in want:
        for sc, job in (("ex1", "s"), ("ex2", "s"), ("ex2", "fl")):
            for ex in ("lossless", "esrv"):
                sel = pick(rows, scene=sc, job=job, export=ex, **full)
                if sel:
                    table("X scene %s%s, ErosMax, 1344x768, export %s, the rule's picked window" % (sc, job, ex), sel, "pick", key="pick")
                    for (a, s), r in sorted(sel.items()):
                        p = r.get("pick")
                        print("   %s s%d window %s detail0 %.2f still %.3f/%.3f" % (
                            a, s, p and p["win"], p["detail0"] if p else 0, p["c133"] if p else 0, p["c242"] if p else 0))
    if "M" in want:
        for job in ("s", "fl"):
            for w in WINS:
                table("M beside: Mystic ex4%s, lossless" % job, pick(rows, scene="ex4", job=job, export="lossless", model="mystic"), w)
    if "L" in want:
        for ex in ("lossless", "esrv"):
            for w in WINS:
                table("L beside: LightX2V ex4s, export %s" % ex, pick(rows, scene="ex4", job="s", export=ex, model="lightx2v"), w)
    if "T" in want:
        print("\n== T streams: the rule's four lines against two passes 8+3 (f8-2p), and beside against the served stream step (sv, f4-eu)")
        for ex in ("lossless", "esrv", "esrvs", "kept1324", "kept1324s"):
            sel = pick(rows, scene="ex4", job="fl", export=ex, **full)
            t = quiet(sel, "text"); lv = quiet(sel, "leaves")
            for ref in ("f8-2p", "sv", "f4-eu"):
                for arm in sorted(t):
                    if arm != ref and ref in t and arm not in ("sv", "f4-eu"):
                        better(ex, arm, ref, t, lv)
    if "B" in want:
        print("\n== B better than two passes 8+3 (reference f8-2p = the served LCM step; f8-2e = the same under Euler)")
        for ex in ("lossless", "e1324", "e1324s", "esrv", "esrvs"):
            sel = pick(rows, scene="ex4", job="s", export=ex, **full)
            t = quiet(sel, "text"); lv = quiet(sel, "leaves")
            for ref in ("f8-2p", "f8-2e"):
                for arm in sorted(t):
                    if arm != ref and ref in t:
                        better(ex, arm, ref, t, lv)
        # the 10-seed kept mp4s of one pass 8 against the 8+3 clips exported here with task 1324's own line
        for kept, mine in (("kept1324", "e1324"), ("kept1324s", "e1324s")):
            a = pick(rows, scene="ex4", job="s", export=kept, **full)
            b = {k: v for k, v in pick(rows, scene="ex4", job="s", export=mine, **full).items() if k[0] in ("f8-2p", "f8-2e")}
            a.update(b)
            t = quiet(a, "text"); lv = quiet(a, "leaves")
            for arm in sorted(t):
                if arm not in ("f8-2p", "f8-2e") and "f8-2p" in t:
                    better(kept + "~" + mine, arm, "f8-2p", t, lv)


def quiet(sel, win):
    out = collections.defaultdict(dict)
    for (a, s), r in sel.items():
        if r["windows"][win]["still"]:
            out[a][s] = r["windows"][win]
    return out


if __name__ == "__main__":
    main()
