#!/usr/bin/env python3
"""table1448.py: the rows of post1448.sh as one table, per arm, with the rule's lines beside (RULE-headturn.txt).
Reads from the environment: OUT (clip records), R (this read's folder), REF (folder with S's and F's rows of the
same request, '-' for none), WINS ("name=x,y,w,h ..."), HEDGE (1: sign/leaves flicker, kept background and the
head-turn lines), FLABEL, PAT. Prints the table; run with python -I. Numbers only: crops are looked at first."""
import fnmatch
import glob
import json
import os
import re

OUT, R, REF = os.environ["OUT"], os.environ["R"], os.environ.get("REF", "-")
WINS = [w.split("=")[0] for w in os.environ.get("WINS", "fur=0").split()]
HEDGE = os.environ.get("HEDGE", "1") == "1"
PAT = os.environ.get("PAT", "srv-ex4fl-10-*")
ARMS = {"f4-eu": "S", "f3r1-2e": os.environ.get("FLABEL", "Fc"), "f3r2-2e": "A", "f4r1-2e": "B", "f3r1-al": "L",
        "f2r2-2e": "X", "f3-eu": "R", "f1r2-2e": "Y"}
WHAT = {"S": "one pass of 4 (as served before)", "F": "3 small + 1 refine (fast, served)", "Fc": "3+1 again (control)",
        "A": "3 small + 2 refines", "B": "4 small + 1 refine", "L": "3+1, refine denoise 0.2", "X": "2 small + 2 refines",
        "R": "one pass of 3 full forwards", "Y": "1 small + 2 refines"}
FR = (8, 24, 48, 120)


def arm_seed(n):
    m = re.search(r"-10-(.+)-s(\d+)$", n)
    return (ARMS.get(m.group(1), m.group(1)), m.group(2)) if m else (None, None)


def text(sub, n, ext="txt"):
    for d in (R, REF):
        p = os.path.join(d, sub, f"{n}-raw.{ext}")
        if d != "-" and os.path.exists(p) and os.path.getsize(p):
            return open(p).read()
    return None


def perframe(t):
    m = re.search(r"frames (\d+) still (\d+)% flicker ([\d.]+)", t or "")
    rows = {k: re.search(rf"^\s*{k}\s*:(.*)$", t or "", re.M) for k in ("frame", "detail", "luma")}
    if not m or not all(rows.values()):
        return None
    fr = [int(x) for x in rows["frame"].group(1).split()]
    return {"flicker": float(m.group(3)), "detail": dict(zip(fr, map(float, rows["detail"].group(1).split()))),
            "luma": dict(zip(fr, map(float, rows["luma"].group(1).split())))}


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def f(x, fmt="{:.3f}"):
    return "   -  " if x is None else fmt.format(x)


clips = {}  # arm -> seed -> record
dirs = [OUT] + ([os.path.join(os.path.dirname(os.path.dirname(OUT.rstrip("/"))).replace("t1448", "t1422"), "out", "srv")]
                if REF != "-" else [])
for d in dirs:
    for j in sorted(glob.glob(os.path.join(d, "*.json")), key=os.path.getmtime):
        n = os.path.basename(j)[:-5]
        if not fnmatch.fnmatch(n, PAT) or re.search(r"-c\d$", n):
            continue
        a, s = arm_seed(n)
        if a is None or (d != OUT and a not in ("S", "Fc", "F")):
            continue
        if os.environ.get("SEEDS") and s not in os.environ["SEEDS"].split(","):
            continue
        if d != OUT and a == "Fc":
            a = "F"
        rec = json.load(open(j))
        clips.setdefault(a, {})[s] = {"n": n, "render_s": rec.get("render_s"), "order": len(clips.get(a, {})),
                                      "noise": str(rec.get("noise_sha256"))[:80], "sig": rec.get("video_sigmas"),
                                      "rsig": rec.get("refine_video_sigmas")}
dip = {}
try:
    for ln in open(os.path.join(R, "dip.txt")):
        if ln.startswith("JSON "):
            dip = json.loads(ln[5:])
except OSError:
    pass
try:
    grain = json.load(open(os.path.join(R, "grain.json")))["arms"]
except (OSError, KeyError):
    grain = {}

rows = {}
for a, seeds in clips.items():
    r = {"n": len(seeds), "seeds": sorted(seeds)}
    warm = [c["render_s"] for c in seeds.values() if c["order"] > 0 and c["render_s"]]
    r["warm_s"], r["first_s"] = mean(warm), next((c["render_s"] for c in seeds.values() if c["order"] == 0), None)
    for w in WINS:
        pf = [perframe(text(f"pf-{w}", c["n"])) for c in seeds.values()]
        pf = [p for p in pf if p]
        r[f"{w}_flicker"] = mean([p["flicker"] for p in pf])
        for fr in FR:
            r[f"{w}_d{fr}"] = mean([p["detail"].get(fr) for p in pf])
            r[f"{w}_l{fr}"] = mean([p["luma"].get(fr) for p in pf])
    if HEDGE:
        st = [re.search(r"static text ([\d.]+) leaves ([\d.]+)", text("first", c["n"]) or "") for c in seeds.values()]
        r["sign"], r["leaves"] = mean([float(m.group(1)) for m in st if m]), mean([float(m.group(2)) for m in st if m])
        kept = []
        for c in seeds.values():
            try:
                kept.append(json.loads(text("bgkept", c["n"], "json"))["kept_min"])
            except (TypeError, ValueError, KeyError):
                pass
        r["kept_min"] = min(kept) if kept else None
        d = dip.get(a, {})
        r["dip"], r["dips"] = d.get("mean_move"), {s: v["move"] for s, v in d.items() if isinstance(v, dict)}
    g = grain.get(a, {}).get("mean", {})
    r["G"] = g.get("G_e_mov_vs_base")
    r["C"] = [g.get(f"C_sat{x}_vs_base") for x in (2, 4, 8, 24, 48, 120)]
    r["sat_pic"] = [g.get(f"sat{x}_pic") for x in (0, 8, 24, 120)]
    r["e_sd"] = g.get("e_sd_mov")
    rows[a] = r

order = [a for a in ("S", "F", "Fc", "X", "A", "B", "L", "R", "Y") if a in rows] + [a for a in rows if a not in WHAT]
S = rows.get("S", {})
print(f"rows of {R} ({PAT}); arms in the order S, F, then the new ones; '-' = not measured")
print("arm  what                                seeds  warm s  first s   T<=8.0")
for a in order:
    r = rows[a]
    t = "  hold" if r["warm_s"] and r["warm_s"] <= 8.0 else ("  MISS" if r["warm_s"] else "   -")
    print(f"{a:4} {WHAT.get(a, a):35} {','.join(r['seeds']):9} {f(r['warm_s'], '{:6.2f}')} {f(r['first_s'], '{:6.2f}')} {t}")
if HEDGE:
    print("\nhead-turn dip in the eye window (line H: no deeper than -14.4 %), per seed and mean")
    for a in order:
        r = rows[a]
        v = "hold" if r["dip"] is not None and r["dip"] >= -14.4 else ("MISS" if r["dip"] is not None else "-")
        print(f"{a:4} {f(r['dip'], '{:+6.1f}')} %  {v:5} " + " ".join(f"{s} {x:+.1f}" for s, x in sorted(r["dips"].items())))
    print("\nflicker fur (K <= 1.205), sign (<= 0.467), leaves (<= 0.399); kept background, lowest seed (B >= 0.73)")
    for a in order:
        r = rows[a]
        k = [r.get("fur_flicker"), r["sign"], r["leaves"]]
        ok = None if None in k else (k[0] <= 1.205 and k[1] <= 0.467 and k[2] <= 0.399)
        b = None if r["kept_min"] is None else r["kept_min"] >= 0.73
        print(f"{a:4} {f(k[0])} {f(k[1])} {f(k[2])}  K {'-' if ok is None else ('hold' if ok else 'MISS'):5} "
              f"kept {f(r['kept_min'])}  B {'-' if b is None else ('hold' if b else 'MISS')}")
for w in WINS:
    print(f"\n{w} window: detail against the start picture at frames 8/24/48/120 (the number rewards grain), then each "
          f"as a ratio to S (face lines F1/F2: >= 0.95 at each frame), luma less the picture's at the same frames")
    for a in order:
        r = rows[a]
        d = [r[f"{w}_d{x}"] for x in FR]
        q = [None if (x is None or not S.get(f"{w}_d{y}")) else x / S[f"{w}_d{y}"] for x, y in zip(d, FR)]
        v = "-" if None in q else ("hold" if min(q) >= 0.95 else "MISS")
        print(f"{a:4} " + " ".join(f(x, "{:5.2f}") for x in d) + "  /S " + " ".join(f(x) for x in q) + f"  {v:5} luma "
              + " ".join(f(r[f"{w}_l{x}"], "{:+5.1f}") for x in FR))
print("\ngrain on moving frames / S (G <= 1.10), its spread; saturation / S at frames 2,4,8,24,48,120 (C: 0.99-1.01); "
      "saturation / start picture at 0,8,24,120")
for a in order:
    r = rows[a]
    g = "-" if r["G"] is None else ("hold" if r["G"] <= 1.10 else "MISS")
    c = "-" if None in r["C"] else ("hold" if all(0.99 <= x <= 1.01 for x in r["C"]) else "MISS")
    print(f"{a:4} G {f(r['G'])} {g:5} sd {f(r['e_sd'])}  C " + " ".join(f(x) for x in r["C"]) + f" {c:5} pic "
          + " ".join(f(x) for x in r["sat_pic"]))
print("\nsame start noise per seed (first 80 characters of each clip's noise record), and the step grids")
for s in sorted({s for r in clips.values() for s in r}):
    kinds = {}
    for a in order:
        if s in clips[a]:
            kinds.setdefault(clips[a][s]["noise"], []).append(a)
    print(f"s{s}: " + "; ".join(f"{'/'.join(v)} {k[:34]}" for k, v in kinds.items()))
for a in order:
    c = next(iter(clips[a].values()))
    print(f"{a:4} sigmas {c['sig']} refine {c['rsig']}")
json.dump(rows, open(os.path.join(R, "rows.json"), "w"), indent=1)
