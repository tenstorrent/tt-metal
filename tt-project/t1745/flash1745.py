#!/usr/bin/env python3
"""flash1745.py: the three Flash rows of task 1736 (all 6 on first+last, first dense on first+last, first dense on
text; messages 5176, 5177) against TT Console LightX2V on every rule line, read with table1745.read (the addendum's
tolerance). Flicker and pulse come from eq1745.json (equal encode against Console as delivered, and one crf-17 encode
on both sides); B1, B2 and B3 from flarm1745.sh's records on the delivered clips (one crf-17 encode) against Console
after one crf-17 encode, B2 also at equal encode against Console as delivered; D from task 1736's scoring logs; C from
fdbg1745.sh's pairs; E from lineE1745.json and lineE-flash1745.json (stills read by the worker).
Writes flash1745.block.md beside this file and measures/flash1745.json. Reads only."""
import json
import os
import re
import statistics
import sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import table1745 as t  # noqa: E402

M, EQM = t.C, "/home/smarton/fasth3/data/console-lines/eq35/m"
VB = "/home/smarton/fasth3/data/flash-sol/post/vb"
ROWS = [("Flash all 6, first+last", "fl-sol6-e", "fl1736-sol6", "e"),
        ("Flash first dense, first+last", "fl-sol5d1-e", "fl1736-sol5d1", "e"),
        ("Flash first dense, text", "fl-sol5d1-t", "fl1736-sol5d1", "t")]  # fmt: skip
GATE = {"e": ["flick text", "flick leaves", "pulse still"], "t": ["flick still", "pulse whole"]}
DNAME = {"D subject": "subject_consistency", "D background": "background_consistency", "D imaging": "imaging_quality"}


def vb(path):
    r = None
    if os.path.exists(path):
        for l in open(path, errors="replace"):
            if l.startswith("VB {"):
                r = json.loads(l[3:])
    return r


def dvals(fmt):
    rs = [vb(fmt % s) for s in t.SEEDS]
    return None if any(r is None for r in rs) else {n: [r[k] for r in rs] for n, k in DNAME.items()}


def soft_eq(arm):
    """soft vs pic at frames 8 and 24 of the equal-encode clips, per seed"""
    out = {8: [], 24: []}
    for s in t.SEEDS:
        p = f"{EQM}/{arm}-ex4s-n243-fx-e-s{s}-eq-first.txt"
        if not os.path.exists(p):
            return None
        d = {int(a): float(b) for a, b in re.findall(r"(\d+):([\d.]+)", open(p).read().split("soft vs pic")[1].split("|")[0])}
        for n in out:
            out[n].append(d[n])
    return out


def c_line(label):
    ok, txt, sa, sd = [], [], [], []
    for s in t.SEEDS:
        r = t.last_json(f"{M}/bg-{label}-s{s}.jsonl")
        if r is None:
            txt.append(f"s{s} not made")
            continue
        d, a = r.get("dense") or {}, r.get("arm") or {}
        if not r.get("valid") or r.get("ratio_own") is None:
            txt.append(f"s{s} unreadable (static_frac {d.get('static_frac')} / {a.get('static_frac')})")
        elif min(d.get("cam_px", 0), a.get("cam_px", 0)) < 0.5:
            txt.append(f"s{s} still camera")
        else:
            ok.append(r["ratio_own"])
            sa.append(a.get("static_frac"))
            sd.append(d.get("static_frac"))
            txt.append(f"s{s} {r['ratio_own']:.2f} (camera {a.get('cam_px', 0):.1f} / {d.get('cam_px', 0):.1f} px a frame)")
    if not ok:
        return "does not read: " + ", ".join(txt), None
    mean = statistics.mean(ok)
    rd = "worse" if mean > 1.10 else ("better" if mean < 0.91 else "level")
    if statistics.mean(sd) and statistics.mean(sa) < 0.7 * statistics.mean(sd):
        rd = "worse"
    note = "" if len(ok) == 3 else f"; {len(ok)} of 3 seeds read"
    return (f"ratio_own mean {mean:.2f} ({', '.join(txt)}); static_frac {statistics.mean(sa):.2f} against Console's "
            f"{statistics.mean(sd):.2f}{note}"), rd


def main():
    eq = json.load(open(f"{H}/eq1745.json"))
    arms = t.parse_rule(f"{M}/flarm.rule.txt")
    b3 = t.parse_b3(f"{M}/flarm.b3.txt")
    con = {v: t.console_side(v) for v in ("enc", "del")}
    E = json.load(open(f"{H}/lineE1745.json"))
    EF = json.load(open(f"{H}/lineE-flash1745.json")) if os.path.exists(f"{H}/lineE-flash1745.json") else {}
    out, md = [], []
    md.append("| row | line | figure | arm (mean; seeds 44, 42, 43) | Console (mean; seeds 44, 42, 43) | encode of the two columns | reading |")
    md.append("|---|---|---|---|---|---|---|")
    for name, key, arm, kind in ROWS:
        cmode = t.CMODE[kind]
        rec = {"row": name, "key": key, "lines": [], "gate": {}, "other": {}}

        def add(line, fig, ours, cons, enc, rd, d=3, note=""):
            rec["lines"].append({"line": line, "figure": fig, "arm": ours, "Console": cons, "encode": enc, "reading": rd, "note": note})
            f = lambda v: v if isinstance(v, str) else t.cell(v, d)  # noqa: E731
            md.append(f"| {name} | {line} | {fig} | {f(ours)} | {f(cons)} | {enc} | {rd or 'does not read'}{(' (' + note + ')') if note else ''} |")

        gl = []
        for g in GATE[kind]:
            l = eq[key]["lines"][g]
            add("A" if g.startswith("flick") and kind == "e" else "flicker and pulse", g, l["ours eq-enc"], l["Console delivered"],
                "ours at Console's bit rate, Console as delivered", l["reading eq-enc vs delivered"])
            add("A" if g.startswith("flick") and kind == "e" else "flicker and pulse", g, l["ours 1x crf17"], l["Console 1x crf17"],
                "one crf-17 encode on both sides", l["reading 1x vs 1x"])
            gl.append(l["reading eq-enc vs delivered"])
            rec["gate"][g] = {"eq": l["reading eq-enc vs delivered"], "1x": l["reading 1x vs 1x"],
                              "Console at or above (bare means, equal encode)": statistics.mean(l["Console delivered"]) >= statistics.mean(l["ours eq-enc"])}  # fmt: skip
        other = {}
        if kind == "e":
            o = arms.get(f"{arm}-e") or {}
            for s, f in o.items():
                x = b3.get(f"{arm}-e-s{s}")
                f["B3 last offset"] = abs(x) if x is not None else None
            ce, cd = con["enc"].get(cmode, {}), con["del"].get(cmode, {})
            for line, figs in (("B1", ["B1 offset", "B1 ends"]), ("B2", ["B2 soft f8", "B2 soft f24"]), ("B3", ["B3 last offset"])):
                rs = []
                for fg in figs:
                    a, c = t.vals(o, fg), t.vals(ce, fg)
                    rd, tol, note = t.read(fg, a, c)
                    add(line, fg, a, c, "one crf-17 encode on both sides", rd, t.DEC[line], note)
                    rs.append(rd)
                other[line] = t.line_reading(rs)
            se = soft_eq(arm)
            if se:
                for n in (8, 24):
                    fg = f"B2 soft f{n}"
                    rd, tol, note = t.read(fg, se[n], t.vals(cd, fg))
                    add("B2", fg, se[n], t.vals(cd, fg), "ours at Console's bit rate, Console as delivered", rd, 2, note)
                    rec.setdefault("B2 eq", []).append(rd)
            dv = dvals(f"{VB}/{arm}-ex4s-n243-f6-e-s%d-fast.log")
        else:
            txt, rd = c_line("sol5d1t-vs-ttc")
            add("C", "bgstab ratio_own over Console's clip of the same seed", txt, "reference", "one crf-17 encode on both sides", rd)
            other["C"] = rd
            stxt, srd = c_line("stockt-vs-ttc")  # context only: the stock twin of the same job against Console
            add("C", "context, not a reading of the arm: the stock twin (fl1736-stock, text, same job) over Console's clip",
                stxt, "reference", "one crf-17 encode on both sides", "stock twin: " + (srd or "does not read"))
            rec["C stock twin"] = {"reading": srd, "text": stxt}
            dv = dvals(f"{VB}/{arm}-s%d-fast.log")
        cdv = dvals(f"{M}/vb-t1745-{cmode.replace('ttc-lx-', 'ttc-')}-s%d.log")
        rs = []
        for fg in DNAME:
            a, c = (dv or {}).get(fg), (cdv or {}).get(fg)
            rd, tol, note = t.read(fg, a, c)
            add("D", fg, a, c, "one crf-17 encode on both sides", rd, 3, note)
            rs.append(rd)
        other["D"] = t.line_reading(rs)
        ours_e, cons_e = EF.get(key), E.get(cmode)
        if ours_e is None:
            other["E"] = None
            add("E", "stills at frames 0, 8, 24, 120, last (seed 44)", "not read", cons_e or "nothing named", "one crf-17 encode on both sides", None)
        else:
            rd = EF.get(key + " reading") or ("level" if bool(ours_e) == bool(cons_e) else ("better" if not ours_e else "worse"))
            other["E"] = rd
            add("E", "stills at frames 0, 8, 24, 120, last (seed 44)", ours_e or "nothing named", cons_e or "nothing named",
                "one crf-17 encode on both sides", rd)
        rec["other"] = other
        rec["gate reading"] = t.line_reading(gl)
        rec["gate passes"] = rec["gate reading"] in ("level", "better")
        rec["open"] = [k for k, v in other.items() if v is None]
        rec["others pass"] = all(v in ("level", "better") for v in other.values() if v is not None)
        rec["passes"] = bool(rec["gate passes"] and rec["others pass"] and not rec["open"])
        out.append(rec)
    json.dump(out, open(f"{M}/flash1745.json", "w"), indent=1)
    head = []
    for r in out:
        g = ", ".join(f"{k} {v['eq']} at equal encode ({v['1x']} at one crf-17 encode each)" for k, v in r["gate"].items())
        o = ", ".join(f"{k} {v or 'open'}" for k, v in r["other"].items())
        v = "PASSES" if r["passes"] else ("does NOT pass" if not (r["gate passes"] and r["others pass"]) else "passes on the lines that read")
        head.append(f"- **{r['row']}: {v}.** Flicker and pulse: {g}. Other lines: {o}.")
    open(f"{H}/flash1745.block.md", "w").write("\n".join(head) + "\n\n" + "\n".join(md) + "\n")
    print("\n".join(head))


if __name__ == "__main__":
    main()
