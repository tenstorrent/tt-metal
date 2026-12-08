#!/usr/bin/env python3
"""l3rule1442.py (task 1442): RULE.txt's own rows R1, R3, R4 and R5 for arm L3 (v1n + LightX2V, 3 forwards) against S,
with arm L (4 forwards) beside it. Reads the per-clip files of first.py, perframe.py (fur box), bgkept.py and crisp.py v2
band c that l3rule1442.sh made for L3 and post1442.sh made for S and L; the tests are table1442.py's."""
import json
import os
import re

R = "/home/smarton/fasth3/private/eros-adapters"
R22 = "/home/smarton/fasth3/private/fast-vs-full"   # task 1422's results (arm S): read only
ARMS = {"S": ("srv", 4), "L": ("L", 4), "L3": ("L3", 3)}
ARM = os.environ.get("ARM3", "L3")   # Ls3: L3 with the attention matmul at hifi2, L3 and L beside it
if ARM != "L3":
    ARMS[ARM] = (ARM, 3)
SEEDS = (44, 42, 43)


def name(arm, seed):
    return f"{ARMS[arm][0]}-ex4fl-10-f{ARMS[arm][1]}-eu-s{seed}"


def path(sub, n, ext):
    for res in (R, R22):
        p = f"{res}/{sub}/{n}-raw.{ext}"
        if os.path.exists(p):
            return p
    return None


def crisp_all():
    out = {}
    for res in (R22, R):
        p = f"{res}/crisp.jsonl"
        if os.path.exists(p):
            for line in open(p):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "label" in r:
                    out[r["label"]] = r
    return out


def crisp_row(rec, win):   # table1442.py's crisp_row: band c at frames 8, 24, 120
    d = rec.get("win", {}).get(win)
    if not d:
        return {}
    v = [float(x) if x is not None else float("nan") for x in d["c"]]
    return {f"f{i}": (v[i] if i < len(v) and v[i] == v[i] else None) for i in (8, 24, 120)}


def clip(arm, seed, crisp):
    n, c = name(arm, seed), {}
    p = path("pf-fur", n, "txt")
    if p:
        row = {}
        for line in open(p):
            k, _, v = line.strip().partition(":")
            if k.strip() in ("frame", "detail", "luma"):
                row[k.strip()] = v.split()
        if len(row) == 3:
            fr = [int(x) for x in row["frame"]]
            for f in (0, 8, 24, 120):
                if f in fr:
                    c[f"luma{f}"] = float(row["luma"][fr.index(f)])
                    if f:
                        c[f"det{f}"] = float(row["detail"][fr.index(f)])
    p = path("first", n, "txt")
    if p:
        m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", open(p).read())
        if m:
            c["sign_fl"], c["leaves_fl"] = float(m.group(1)), float(m.group(2))
    p = path("bgkept", n, "json")
    if p:
        try:
            c["kept_min"] = json.load(open(p)).get("kept_min")
        except ValueError:
            pass
    rec = crisp.get(n)
    if rec:
        for w in ("eyes", "quill"):
            for k, v in crisp_row(rec, w).items():
                c[f"{w}_{k}"] = v
    return c


def main():
    crisp = crisp_all()
    C = {a: [clip(a, s, crisp) for s in SEEDS] for a in ARMS}

    def mean(a, k):
        v = [c.get(k) for c in C[a]]
        return None if any(x is None for x in v) else sum(v) / len(v)

    def each(a, k):
        return "/".join("-" if c.get(k) is None else f"{c[k]:.2f}" for c in C[a])

    rows = [("R1", "sign-text flicker", "sign_fl", lambda a, s: a <= 0.70 * s, "needs at least 30 % under S"),
            ("R1", "leaves flicker", "leaves_fl", lambda a, s: a <= 0.70 * s, "needs at least 30 % under S")]
    for w, lab in (("eyes", "eyes"), ("quill", "quills")):
        for f in (8, 24, 120):
            rows.append(("R3", f"{lab} band c f{f}", f"{w}_f{f}", lambda a, s: a >= 0.97 * s, "not more than 3 % under S"))
    for f in (8, 24, 120):
        rows.append(("R3", f"fur detail f{f} (rewards grain)", f"det{f}", lambda a, s: a >= 0.97 * s, "not more than 3 % under S"))
    for f in (0, 8, 24, 120):
        rows.append(("R4", f"luma against the start picture f{f}", f"luma{f}", lambda a, s: abs(a) <= abs(s) + 1.0,
                     "not more than 1 grey level further off than S"))
    rows.append(("R5", "kept_min", "kept_min", lambda a, s: a >= s - 0.05, "not more than 0.05 under S (repaint: by eye)"))
    if ARM == "L3":
        print("arm L3 (v1n + LightX2V x1.0, 3 forwards, four speed defaults on), seeds 44, 42, 43, by RULE.txt's own measures;")
        print("arm L (4 forwards) beside it. R2, R6, R7 and R8 are not in this table (ROWS-L3.txt, the crops and the diff videos).")
    else:
        print(f"arm {ARM} (L3 with only MINIMAX_H3_SDPA_MM_FIDELITY=hifi2: v1n + LightX2V x1.0, 3 forwards), seeds 44, 42, 43, by RULE.txt's")
        print(f"own measures, each against S; arms L3 and L beside it. R2, R6, R7 and R8: ROWS-{ARM}.txt, the crops and the diff videos.")
    for arm in (("L3", "L") if ARM == "L3" else (ARM, "L3", "L")):
        miss = []
        for rule, lab, k, test, what in rows:
            a, s = mean(arm, k), mean("S", k)
            ok = None if a is None or s is None else test(a, s)
            mark = "holds" if ok else "MISS" if ok is False else "not read"
            if ok is not True:
                miss.append(rule + ("" if ok is False else "?"))
            fa = "-" if a is None else f"{a:.2f}"
            fs = "-" if s is None else f"{s:.2f}"
            pct = "" if a is None or not s else f" [{100 * (a / s - 1):+.1f} %]"
            print(f"  {arm:<4}{rule:<3}{mark:<9}{lab}: {arm} {fa} ({each(arm, k)}) against S {fs} ({each('S', k)}){pct}; {what}")
        print(f"  {arm}: " + ("holds R1, R3, R4, R5 on these rows" if not miss else "misses or not read: " + ", ".join(sorted(set(miss)))))


if __name__ == "__main__":
    main()
