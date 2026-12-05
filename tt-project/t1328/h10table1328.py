#!/usr/bin/env python3
"""Task 1328 step B: the gate of rule line D7 on task 1324's 10 seeds -> <result>/TABLE-H10.txt and h10.json.

  h10table1328.py <result folder>      rows that are not made yet are marked pending and leave the gate open
"""
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regrid1328 as g  # noqa: E402

try:
    from table1328 import bg_text
except Exception:  # the background rows then stay pending
    bg_text = None

KEY = (8, 24, 120)
NAMES = {("fur", "raw"): ("fur.h10.f4-eu", "fur.h10.f3r1-2e"), ("fur", "sharp"): ("fur.h10s.S", "fur.h10s.E"),
         ("whole", "raw"): ("whole.h10r.S", "whole.h10r.E"), ("whole", "sharp"): ("whole.h10s.S", "whole.h10s.E")}
WIN = {"fur": "fur window", "whole": "whole frame"}


def load(p):
    if not p.exists() or not p.stat().st_size:
        return None
    d = {int(re.search(r"-s(\d+)", k).group(1)): v for k, v in g.perframe(str(p)).items()}
    return d if len(d) == 10 else None


def at(d, f):
    return d.get(f, d.get(str(f)))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def fmt(xs, spec=".2f"):
    return " / ".join(format(x, spec) for x in xs)


def main(R):
    R = Path(R)
    D = {k: [load(R / "tools" / f"perframe.{n}.txt") for n in v] for k, v in NAMES.items()}
    sha = hashlib.sha256(Path("/home/smarton/chat-run/perframe.py").read_bytes()).hexdigest()
    L = ["Task 1328 step B: the gate of rule line D7 (the coordinator's decision of 07:05 PST 12-05).",
         "3 small + 1 full Euler (cut) against one pass 4 Euler as served, task 1324's kept clips of blx04 job 738, seeds 42-51.",
         f"perframe.py sha256 {sha}; fur window BOX=100,330,320,240; MARGIN=16; raw = task 1324's measure export;",
         "sharpened = both sides encoded again with unsharp=5:5:0.5:5:5:0 in serving's stream encode (a second encode).",
         "Console's fur row 2.39 / 2.45 / 2.31; blur line 2.09 / 2.15 / 2.01 (raw). Head travel: worse on 6 seeds, better on 3,",
         "median +3.1 px (a miss at RULE-RATE's line). Pose jump: 0 of 10 by the coordinator's read, 4 of 10 by line D5 (e).",
         "Seconds: 7.10 s a clip against 9.97 s as served; target 8.0 s.", ""]
    V = {}
    have = lambda k: D[k][0] is not None and D[k][1] is not None  # noqa: E731
    for exp in ("raw", "sharp"):
        k = ("fur", exp)
        if not have(k):
            V[f"1 fur {exp}"] = None
            L.append(f"(1) fur detail, {exp}: pending")
            continue
        S, E = D[k]
        ms = [mean(at(S[s]["detail"], f) for s in S) for f in KEY]
        me = [mean(at(E[s]["detail"], f) for s in E) for f in KEY]
        ok = all(b - a >= -0.1 for a, b in zip(ms, me))
        V[f"1 fur {exp}"] = ok
        L.append(f"(1) fur detail at 8 / 24 / 120, {exp}, mean of 10: served {fmt(ms)}; cut {fmt(me)}; "
                 f"diff {fmt([b - a for a, b in zip(ms, me)], '+.2f')}  {'holds' if ok else 'FAIL'}")
        for s in sorted(S):
            L.append(f"      seed {s}: served {fmt([at(S[s]['detail'], f) for f in KEY])} flicker {S[s]['flicker']:.2f}"
                     f" | cut {fmt([at(E[s]['detail'], f) for f in KEY])} flicker {E[s]['flicker']:.2f}")
    for k in NAMES:
        key = f"2 flicker {k[0]} {k[1]}"
        if not have(k):
            V[key] = None
            L.append(f"(2) still-pixel flicker, {WIN[k[0]]}, {k[1]}: pending")
            continue
        S, E = D[k]
        a, b = mean(S[s]["flicker"] for s in S), mean(E[s]["flicker"] for s in E)
        ok = b < a * 1.03
        V[key] = ok
        up = sum(E[s]["flicker"] > S[s]["flicker"] for s in S)
        L.append(f"(2) still-pixel flicker, {WIN[k[0]]}, {k[1]}, mean of 10: served {a:.3f}; cut {b:.3f} "
                 f"({(b / a - 1) * 100:+.1f}%, higher on {up} seeds)  {'holds' if ok else 'FAIL'}")
    k = ("whole", "raw")
    if not have(k):
        V["3 brightness"] = None
        L.append("(3) brightness, whole frame, raw: pending")
    else:
        S, E = D[k]
        ms = [mean(at(S[s]["luma"], f) for s in S) for f in KEY]
        me = [mean(at(E[s]["luma"], f) for s in E) for f in KEY]
        ok = all(abs(b) - abs(a) <= 1.0 for a, b in zip(ms, me))
        V["3 brightness"] = ok
        far = [s for s in sorted(S) if any(abs(at(E[s]["luma"], f)) - abs(at(S[s]["luma"], f)) > 2.0 for f in KEY)]
        L.append(f"(3) luma offset at 8 / 24 / 120, whole frame, raw, mean of 10: served {fmt(ms, '+.2f')}; cut "
                 f"{fmt(me, '+.2f')}  {'holds' if ok else 'FAIL'}; seeds over by more than 2.0: {far or 'none'}")
    if have(("fur", "raw")):
        S, E = D[("fur", "raw")]
        L.append("      fur window, raw (no verdict): served "
                 + fmt([mean(at(S[s]["luma"], f) for s in S) for f in KEY], "+.2f") + "; cut "
                 + fmt([mean(at(E[s]["luma"], f) for s in E) for f in KEY], "+.2f"))
    for exp in ("raw", "sharp"):
        p = R / "bg" / f"rows-h10.{exp}.jsonl"
        rows = {}
        if p.exists():
            for x in p.read_text().splitlines():
                if x.strip():
                    r = json.loads(x)
                    rows[r["label"]] = r
        key = f"4 background {exp}"
        if len(rows) < 10 or bg_text is None:
            V[key] = None
            L.append(f"(4) background, {exp}: pending ({len(rows)} of 10 pairs)")
            continue
        vs = []
        for lab in sorted(rows):
            try:
                text, v = bg_text(rows[lab], lab)
            except Exception as e:
                text, v = f"{lab}: not read ({e})", None
            vs.append(v)
            L.append("      " + text)
        ok = "MISS" not in vs
        V[key] = ok
        L.append(f"(4) background, {exp}: {vs.count('MISS')} pairs swim, {vs.count('ok')} ok, "
                 f"{len(vs) - vs.count('MISS') - vs.count('ok')} without a verdict  {'holds' if ok else 'FAIL'}")
    vb = {}
    for p in sorted((R / "vb10").glob("*.log")):
        for x in p.read_text(errors="replace").splitlines():
            if x.startswith("VB "):
                try:
                    vb[p.stem] = json.loads(x[3:])
                except Exception:
                    pass
    dims = ("subject_consistency", "background_consistency", "imaging_quality")
    sv = [vb.get(f"S-s{s}.h10.sharp") for s in range(42, 52)]
    ev = [vb.get(f"E-s{s}.h10.sharp") for s in range(42, 52)]
    if None in sv or None in ev or any(d not in r for r in sv + ev for d in dims):
        V["5 VBench"] = None
        L.append(f"(5) VBench: pending ({len(vb)} of 20 rows)")
    else:
        a = [mean(r[d] for r in sv) for d in dims]
        b = [mean(r[d] for r in ev) for d in dims]
        ok = all(y >= x - 0.005 for x, y in zip(a, b))
        V["5 VBench"] = ok
        L.append(f"(5) VBench subject / background / imaging, sharpened, mean of 10: served {fmt(a, '.4f')}; cut "
                 f"{fmt(b, '.4f')}  {'holds' if ok else 'FAIL'}")
    vals = list(V.values())
    gate = ("FAIL: no hand-over, the rows go to the chat as a proposal" if False in vals
            else "OPEN: rows pending" if None in vals else "PASS: all five rows hold")
    L += ["", "GATE: " + gate, "failed cells: " + (", ".join(k for k, v in V.items() if v is False) or "none"),
          "pending cells: " + (", ".join(k for k, v in V.items() if v is None) or "none")]
    (R / "TABLE-H10.txt").write_text("\n".join(L) + "\n")
    (R / "h10.json").write_text(json.dumps({"gate": gate, "cells": V}, indent=1) + "\n")
    print("GATE:", gate)


if __name__ == "__main__":
    main(sys.argv[1])
