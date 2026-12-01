#!/usr/bin/env python3
"""Task 1073/1074: the marks table, by RULE.txt and AMENDMENTS.txt (CPU only; reads the looks and marks.jsonl).

  table1073.py     writes settings-marks/TABLE.txt and prints its head; re-run at any time: a row whose windows
                   or numbers are not there yet is printed "not read".
"""
import collections
import contextlib
import io
import json
import math
import os
import re
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate1073  # noqa: E402
from ref1073 import refs  # noqa: E402

M = "/home/smarton/fasth3/private/fine-noise/settings-marks"
L = M + "/looks"
SM = "/home/smarton/fasth3/private/fine-noise/size-matched"
NEAR = {"W": 291, "L": 92.3, "P1": 8.8, "P5": 9.4, "N": 1.10}  # RULE.txt, as written


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def kept(w, c, k):
    return [x for x, l in zip(w.get(k) or [], "ab") if (c.get(k) or {}).get(l)]


def windows(r, cw68, w1, c1, w2, c2, w3, c3):
    """(status, windows); status: ok | no window | pending: <the step left>."""
    k = r["id"]
    if r["control"]:
        return "ok", cw68[r["control"]]
    first = bool(w1.get(k))
    if first:
        kk = kept(w1, c1, k)
        if kk:
            return "ok", kk
    w, c = (w3, c3) if first else (w2, c2)
    if w is None or k not in w:
        return "pending: second marking", []
    if not w[k]:
        return "no window", []
    if c is None or k not in c:
        return "pending: check of the second marking", []
    kk = kept(w, c, k)
    return ("ok", kk) if kk else ("no window", [])


def eqb(ws, cwin, excl=None):
    """Fur at equal brightness: each window against Chili's t2v windows with luma within 10% (RULE.txt, N)."""
    out = []
    for r in ws:
        part = [q for q in cwin if q["clip"] != excl and max(q["luma"], r["luma"]) / min(q["luma"], r["luma"]) <= 1.10]
        if len(part) >= 3 and len({q["clip"] for q in part}) >= 2:
            out.append((r["F"] / st.median(q["F"] for q in part), r["A"] / st.median(q["A"] for q in part)))
    return (st.median(x[0] for x in out), st.median(x[1] for x in out)) if out else None


def main():
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    ref, ours, chili, widths, rows68 = refs()
    cwin = [q for q in rows68 if q["side"] == "chili" and q["mode"] == "t2v"]

    def rclip(names, excl):
        v = [eqb([q for q in rows68 if q["clip"] == c], cwin, c if excl else None) for c in names]
        v = [x for x in v if x]
        return st.median(x[0] for x in v), st.median(x[1] for x in v)
    ctlr, chr_ = rclip(ours, False), rclip(chili, True)
    refv = {m: ref[m] for m in ("W", "L", "P1", "P5")}
    refv["rF"], refv["rA"] = (ctlr[0], chr_[0]), (ctlr[1], chr_[1])

    def cl(m, v):
        o, c = refv[m]
        return math.log(v / o) / math.log(c / o)

    marks = {}
    if os.path.exists(M + "/marks.jsonl"):
        for l in open(M + "/marks.jsonl"):
            d = json.loads(l)
            marks[(d["id"], d["x"], d["y"])] = d
    rows = [r for r in json.load(open(HERE + "/rows.json")) if r["klass"] != "gate-chili"]
    cj = {c["tag"]: c for c in json.load(open(HERE + "/clips.json"))}
    look1, look2 = jl(L + "/width-look1.json"), jl(L + "/width-look2.json")
    cw68 = json.load(open(SM + "/windows.json"))
    wc = [jl(f"{L}/{n}.json") for n in ("wins-mark", "check1", "wins-mark2", "check2", "wins-mark3", "check3")]
    info = {}
    for r in rows:
        k = r["id"]
        s, ws = windows(r, cw68, *wc)
        d = {"r": r, "status": s, "near": set(), "W1": look1[k]["r"] - look1[k]["l"], "W2": look2[k]["r"] - look2[k]["l"]}
        ms = [marks.get((k, x, y)) for x, y in ws]
        if s == "ok" and not all(ms):
            d["status"] = s = "pending: scan"
        if s == "no window":  # windows the check look dropped: printed as an indication, they decide nothing
            ms = [m for (i, _, _), m in sorted(marks.items()) if i == k]
            d["unchecked"] = bool(ms)
        if s == "ok" or d.get("unchecked"):
            d["ms"], d["n"] = ms, len(ms)
            d["L"] = st.median(m["luma"] for m in ms)
            for a, b in (("P1", "e1"), ("P5", "e5")):
                v = [m[b] for m in ms if m.get(b)]
                d[a] = st.median(v) if v else None
            d["F"], d["A"] = st.median(m["F"] for m in ms), st.median(m["A"] for m in ms)
            q = eqb(ms, cwin)
            d["rF"], d["rA"] = q if q else (None, None)
            if d["L"] <= NEAR["L"]:
                d["near"].add("L")
            if d["P1"] and d["P5"] and d["P1"] >= NEAR["P1"] and d["P5"] >= NEAR["P5"]:
                d["near"].add("P")
            if r["n_ok"] and q and q[0] <= NEAR["N"] and q[1] <= NEAR["N"]:
                d["near"].add("N")
            d["near_u"] = d["near"]
            if s != "ok":
                d["near"] = set()
        info[k] = d

    def line(d, name=""):
        r = d["r"]
        ex = {"crf17": "crf17", "enc": "crf17*"}.get(r["kind"], r["export"])
        head = f"  {name}s{r['seed']}  att: {cj[r['tag']]['attention'][:44]}  exp: {ex}  W {d['W1']}/{d['W2']}"
        u = d.get("unchecked")
        if d["status"] == "no window" and not u:
            return head + "  L, P, N: no fur window found in two markings (counts as not near)"
        if d["status"].startswith("pending"):
            return head + f"  L, P, N: not read ({d['status'][9:]} left)"

        def p(m, v, f="%.1f"):
            return "-" if v is None else (f % v) + " (%.2f)" % cl(m, v)
        n = (f"N {p('rF', d['rF'], '%.2f')} / {p('rA', d['rA'], '%.2f')}" if r["n_ok"]
             else f"N not judged [F {d['F']:.2f} A {d['A']:.2f}]")
        b = f"L {p('L', d['L'])}  P {p('P1', d['P1'])} / {p('P5', d['P5'])}  {n}"
        if u:
            return (head + f"  L, P, N: no fur window passed the check (counts as not near)  [its {d['n']} dropped windows, an indication: {b}"
                    f"  would be near: {''.join(sorted(d['near_u'])) or '-'}]")
        return head + f"  {b}  near: {''.join(sorted(d['near'])) or '-'}  ({d['n']} win)"

    def verdict(g):
        ds = [g[s] for s in (42, 43) if s in g]
        if any(d["status"].startswith("pending") for d in ds):
            return "not read"
        if not ds:
            return "seeds 44/45 only: decides nothing"
        if len(ds) < 2:
            return "one seed, an indication: near " + ("".join(sorted(ds[0]["near"])) or "none")
        common = ds[0]["near"] & ds[1]["near"]
        if all(d["r"]["n_ok"] for d in ds) and common >= {"L", "P", "N"}:
            v = "gives Chili's marks (L, P, N; no valid width)"
        elif len(common) >= 2:
            v = "comes near (" + ", ".join(sorted(common)) + " near on both seeds)"
        else:
            v = "does not" + (", a seed has no fur window (not a measured mark)" if any(d["status"] == "no window" for d in ds) else "")
        return ("other export, an indication: " if any(d["r"]["kind"] == "other" for d in ds) else "") + v

    def verdict_u(g):
        """The same verdict with the windows the check look dropped counted too: an indication, decides nothing."""
        ds = [g[s] for s in (42, 43) if s in g]
        if len(ds) < 2 or all(d["status"] == "ok" for d in ds) or not all(d["status"] == "ok" or d.get("unchecked") for d in ds):
            return None
        common = ds[0]["near_u"] & ds[1]["near_u"]
        if all(d["r"]["n_ok"] for d in ds) and common >= {"L", "P", "N"}:
            return "would give Chili's marks (L, P, N)"
        if len(common) >= 2:
            return "would come near (" + ", ".join(sorted(common)) + ")"
        return "would not (near on both seeds: " + (", ".join(sorted(common)) or "none") + ")"

    sets = collections.defaultdict(dict)
    for d in info.values():
        if d["r"]["klass"] in ("main", "beside"):
            sets[re.sub(r"-s4[2-5]$", "", d["r"]["tag"])][d["r"]["seed"]] = d
    one, oth, body, vus = [], [], {}, {}
    for key in sorted(sets):
        g = sets[key]
        c = cj[next(iter(g.values()))["r"]["tag"]]
        v = verdict(g)
        vus[key] = vu = verdict_u(g)
        (oth if any(d["r"]["kind"] == "other" for s, d in g.items() if s in (42, 43) or not {42, 43} & set(g)) else one).append((key, v))
        body[key] = [f"{key}  ({c['model']}, {c['forwards']} forwards, {c['sampler']}; task {c['task']})  ->  {v}" + (f"  |  with the dropped windows counted, an indication: {vu}" if vu else "")] + [
            line(g[s]) + ("  [beside, decides nothing]" if s > 43 else "") for s in sorted(g)]

    out = [f"MARKS TABLE of the hedgehog renders on record (FastH3 tasks 1073 and 1074). Written {time.strftime('%H:%M PST %Y-%m-%d')}.",
           "Rule: RULE.txt (unchanged) with AMENDMENTS.txt (written before any clip was opened). No threshold was changed.",
           "export: x264 veryfast crf 17, no sharpen, from lossless frames. crf17 = that file as rendered; crf17* = encoded here",
           "  from the row's lossless file (first 81 frames). Any other exp: tag is another export: W, L, P only, an indication.",
           "Every look (width, belly windows, window check) is an AI look on stills. Nobody has watched the clips play.",
           "All marks are over frames 0-80. Numbers per window as measured: marks.jsonl (appended row by row).",
           "", "WIDTH: no valid width. The rule's gate failed on both blind looks, so the verdict is taken on L, P and N alone."]
    for nm, lk in (("look 1", "width-look1"), ("look 2 (another looker, one scale)", "width-look2")):
        b = io.StringIO()
        with contextlib.redirect_stdout(b):
            gate1073.main(f"{L}/{lk}.json")
        out += [f" {nm}:"] + ["   " + x for x in b.getvalue().strip().splitlines()]
    mw = [d for d in info.values() if d["r"]["klass"] == "main"]
    wide = sorted(d["r"]["tag"] for d in mw if d["W1"] >= NEAR["W"] and d["W2"] >= NEAR["W"])
    out += [f" W is printed per row as look 1 / look 2, an indication only. s4 rows at seeds 42/43: median {st.median(d['W1'] for d in mw):.0f} / "
            f"{st.median(d['W2'] for d in mw):.0f} px; {len(wide)} rows read {NEAR['W']} or more in both looks, seeds "
            f"{sorted({info_d['r']['seed'] for info_d in mw if info_d['r']['tag'] in wide})}: " + ", ".join(wide), "",
            "REFERENCE (task 1068's rows): control / Chili, closure in brackets after each mark = ln(clip/control)/ln(Chili/control)",
            f" W {refv['W'][0]:.0f} / {refv['W'][1]:.0f} px, near if >= 291.  L {refv['L'][0]:.1f} / {refv['L'][1]:.1f}, near if <= 92.3.",
            f" P (E1 / E5) {refv['P1'][0]:.1f} / {refv['P1'][1]:.1f} and {refv['P5'][0]:.1f} / {refv['P5'][1]:.1f} px, near if E1 >= 8.8 and E5 >= 9.4.",
            f" N (r_F / r_A at equal brightness: against Chili's t2v windows with luma within 10%) {refv['rF'][0]:.2f} / {refv['rF'][1]:.2f} and "
            f"{refv['rA'][0]:.2f} / {refv['rA'][1]:.2f}, near if both <= 1.10; judged only on 1344x768 renders at the one export."]
    out += [" Row: W look 1 / look 2 (an indication), then each mark with its closure in brackets; near: the marks that are near (L, P, N);",
            " (n win) = fur windows measured. N '-' = fewer than 3 of Chili's windows at equal brightness: no reading, counts as not near.",
            " A row in [..] holds windows the check look dropped: an indication, it decides nothing."]
    # checks of the scan itself
    dev = []
    for d in info.values():
        if d["r"]["control"] and d["status"] == "ok":
            for m in d["ms"]:
                o = [q for q in rows68 if q["clip"] == d["r"]["control"] and (q["x"], q["y"]) == (m["x"], m["y"])][0]
                dev += [abs(m[f] / o[f] - 1) for f in ("luma", "e1", "e5", "F", "A") if m.get(f) and o.get(f)]
    bn = [abs(m[f] / m["bn" + f] - 1) for m in marks.values() for f in ("F", "A") if m.get("bn" + f)]
    out += [f" scan check: the 4 control clips re-measured against task 1068's rows: largest difference {max(dev) * 100:.1f}%" if dev else " scan check: control rows not read",
            f" bandnoise.py itself on the N-judged windows: largest difference to the scan's F / A {max(bn) * 100:.1f}% ({len(bn) // 2} windows)" if bn else ""]
    cnt = collections.Counter(d["status"] if not d["status"].startswith("pending") else "not read" for d in info.values())
    nu = sum(1 for d in info.values() if d.get("unchecked"))
    ck = [x for n in (1, 3, 5) for q in (wc[n] or {}).values() for x in q.values()]
    summ = ["", f"ROWS: {len(info)}; L, P, N read on {cnt['ok']} (4 are the control clips, with task 1068's windows); no fur window after two markings "
            f"{cnt['no window']} ({nu} had windows marked that the check look dropped, {cnt['no window'] - nu} had none marked); not read {cnt['not read']}.",
            f" The check look (a second AI look, on sheets it saw at low resolution) kept {sum(ck)} of {len(ck)} marked windows; in task 1068 the same step kept 60 of 64.",
            " So most 'no fur window' rows say what the look could confirm, not what the clip holds: such a row counts as not near by the rule, but no mark of it was measured far."]
    for nm, lst in (("at the one export", one), ("at another export (indication only)", oth)):
        vc = collections.Counter(re.sub(r" \(.*", "", v.split(": ")[-1] if "indication: near" not in v else "one seed") for _, v in lst)
        summ.append(f"S4 SETTINGS {nm}: {len(lst)}; " + "; ".join(f"{k}: {n}" for k, n in vc.most_common()))
        summ += [f"   {k}: {v}" for k, v in lst if "gives" in v or "comes near" in v]
        uc = collections.Counter(re.sub(r" \(.*", "", vus[k]) for k, _ in lst if vus.get(k))
        if uc:
            summ.append("   with the windows the check look dropped counted too (an indication, decides nothing): "
                        + "; ".join(f"{k}: {n}" for k, n in uc.most_common()))
            summ += [f"      {k}: {vus[k]}" for k, _ in lst if vus.get(k) and "would not" not in vus[k]]
    out += summ
    for nm, lst in (("S4 SETTINGS AT THE ONE EXPORT (seeds 42 and 43 decide)", one), ("S4 SETTINGS AT ANOTHER EXPORT (indication only)", oth)):
        out += ["", nm]
        for key, _ in lst:
            out += body[key]
    out += ["", "OTHER WORDING (ex4-original) AND SERVED REFERENCES: one clip each, an indication only"]
    out += [line(d, d["r"]["tag"] + "  ") for d in sorted(info.values(), key=lambda d: d["r"]["tag"]) if d["r"]["klass"].startswith("ind")]
    left = sorted(d["r"]["tag"] + " (" + d["status"][9:] + ")" for d in info.values() if d["status"].startswith("pending"))
    out += ["", f"ROWS LEFT ({len(left)}): " + ("; ".join(left) if left else "none")]
    nw = sorted(d["r"]["tag"] for d in info.values() if d["status"] == "no window")
    out += [f"NO FUR WINDOW after two markings ({len(nw)}): " + "; ".join(nw)]
    nv, on = [], False
    for l in open(HERE + "/inputs.md"):
        on = on or l.startswith("## Ranked never-varied")
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if on and l.startswith("|") and c[0].isdigit():
            b = [float(x) for x in re.findall(r"[\d.]+", c[4].split("/")[0])]
            nv.append((b[-1], b[0], int(c[0]), f"{c[1]} ({c[3]} job(s), {c[4]} box-min; kind {c[2]})"))
    nv.sort()
    out += ["", "NEVER-VARIED INPUTS, cheapest first (tt-project/t1073/inputs.md; cost in device box-minutes; its rank by judgement in brackets)"]
    out += [f" {n + 1}. {t} [{j}]" for n, (_, _, j, t) in enumerate(nv)]
    with open(M + "/TABLE.txt.tmp", "w") as f:
        f.write("\n".join(x for x in out if x is not None) + "\n")
    os.replace(M + "/TABLE.txt.tmp", M + "/TABLE.txt")
    print("\n".join(summ + out[-len(nv):]))


if __name__ == "__main__":
    main()
