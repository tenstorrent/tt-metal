#!/usr/bin/env python3
"""table1745.py [OUT.md [OUT.json]]: task 1745's two Console columns for the 14 as-served rows of task 1712.
Reads only records: our rows' rule files, lineD.json and bg records (data/t1712/measures, read only), and the Console
clips' records made by chain1745.sh (data/console-lines/measures). Applies RULE-add-console-1213.txt: Console's figure
per line (three-seed mean, values in seed order 44, 42, 43) and better / level / worse per line, the tolerance being
Console's own spread over its seeds between the reading step and the cap. Run with python -I. No device, no clip read."""
import ast, glob, json, os, re, statistics, sys

K = 255.0 / 219.0
T = "/home/smarton/fasth3/data/t1712/measures"
C = "/home/smarton/fasth3/data/console-lines/measures"
SEEDS = (44, 42, 43)
# figure: (better is, reading step, cap)
SPEC = {
    "A text": ("lower", 0.01, 0.05), "A leaves": ("lower", 0.01, 0.05),
    "B1 offset": ("lower", 0.1, 1.0), "B1 ends": ("lower", 0.1, 1.0),
    "B2 soft f8": ("higher", 0.02, 0.20), "B2 soft f24": ("higher", 0.02, 0.20),
    "B3 last offset": ("lower", 0.1, 1.0),
    "D subject": ("higher", 0.005, 0.02), "D background": ("higher", 0.005, 0.02), "D imaging": ("higher", 0.005, 0.05),
}  # fmt: skip
FIXED = {"A text": 0.15, "A leaves": 0.15, "B1 offset": 2.0, "B1 ends": 2.0, "B2 soft f8": 0.90, "B2 soft f24": 0.90, "B3 last offset": 2.0}
DEC = {"A": 2, "B1": 1, "B2": 2, "B3": 1, "D": 3, "C": 2}
# line E, read by the worker from stills (frames 0, 8, 24, 120, last of seed 44); no person watched. "" = nothing named.
_EQ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eq1745.json")
EQ = json.load(open(_EQ)) if os.path.exists(_EQ) else {}  # eq1745.py's figures: the pulse line at equal encode (order 5185)
E_CONSOLE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lineE1745.json"))) if os.path.exists(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "lineE1745.json")) else {}  # fmt: skip
# (n, row, key, kind, rule file, mode, text pair label, verdict by RULE.txt as task 1712 recorded it, our line E defect)
ROWS = [
    (1, "10Eros-Max first+last, one pass 4 (stream recipe)", "emfl", "e", "em-b", "em-ex4fl-10-f4-eu", None, "MISS: A, B1, B2, B3", ""),
    (2, "10Eros-Max start picture, one pass 6 (ours, not served)", "ems1p", "a", "em-a", "em-ex4s-10-f6-eu", None, "MISS: A, B1, B2", "sign text softer than the picture from frame 24 on"),
    (3, "10Eros-Max start picture, two-pass", "ems2p", "a", "em-a", "em-ex4s-10-f8r3-2p", None, "MISS: A, B1, D background", ""),
    (4, "10Eros-Max text, two-pass", "emt2p", "t", None, None, "emt", "PASS by the letter (stills alone)", ""),
    (5, "Flash first+last", "fle", "e", "fl", "t1712fl-served-ex4s-n243-f6-e", None, "MISS: B1, B3", ""),
    (6, "Flash start picture", "fla", "a", "fl", "t1712fl-served-ex4s-n243-f6-a", None, "MISS: B1, A (three-seed mean)", ""),
    (7, "Flash text", "flt", "t", None, None, "flt", "NO VERDICT (C unreadable at seed 42)", ""),  # E read by task 1745 (ours-flt-s44.png)
    (8, "HyperFlow 8 first+last", "hfe", "e", "hf", "t1712hf-served-hex4s-n243-f8-e", None, "MISS by little: A, B1", ""),
    (9, "HyperFlow 8 start picture", "hfa", "a", "hf", "t1712hf-served-hex4s-n243-f8-a", None, "MISS: B1 at frame 24 only", ""),
    (10, "HyperFlow 8 text", "hft", "t", None, None, "hft", "MISS by the letter: C, D imaging", ""),
    (11, "Mystic start picture", "mys", "a", "mys", "mys-ex4s-10-f8-eu", None, "MISS: A, B1, B2, D, E", "background repainted between frames 24 and 120"),
    (12, "LightX2V first+last", "lxe", "e", "lx", "t1712lx-served-lex4s-n243-f4-e", None, "MISS: A leaves only", ""),
    (13, "LightX2V start picture", "lxa", "a", "lx", "t1712lx-served-lex4s-n243-f4-a", None, "MISS by the letter: B1 bright end, A (three-seed mean)", ""),
    (14, "LightX2V text", "lxt", "t", None, None, "lxt", "NO VERDICT (C unreadable at seed 42)", ""),
]  # fmt: skip
# the lines each row misses by RULE.txt's fixed thresholds, as task 1712 recorded them ("?" = the line did not read)
MISSED = {"emfl": ["A", "B1", "B2", "B3"], "ems1p": ["A", "B1", "B2"], "ems2p": ["A", "B1", "D"], "emt2p": [], "fle": ["B1", "B3"],
          "fla": ["A", "B1"], "flt": ["C?"], "hfe": ["A", "B1"], "hfa": ["B1"], "hft": ["C", "D"], "mys": ["A", "B1", "B2", "D", "E"],
          "lxe": ["A"], "lxa": ["A", "B1"], "lxt": ["C?", "D?"]}  # fmt: skip
CMODE = {"e": "ttc-lx-ex4s-e", "a": "ttc-lx-ex4s-a", "t": "ttc-lx-mos-t", "emt": "ttc-lx-ex4s-t"}


def parse_rule(path):
    """{mode: {seed: figures}} of one rule file (the parsing of tt-project/t1712/tmp/lines2dp.py)."""
    out, cur = {}, None
    if not os.path.exists(path):
        return out
    blocks = []
    for l in open(path, errors="replace"):
        if l.startswith("== "):
            cur = {"clip": l[3:].strip(), "fits": {}}
            blocks.append(cur)
        elif cur is None:
            continue
        elif "| dark " in l and "static text" in l:
            m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", l)
            cur["text"], cur["leaves"] = float(m.group(1)), float(m.group(2))
            s = l.split("soft vs pic")[1].split("|")[0]
            cur["soft"] = {int(a): float(b) for a, b in re.findall(r"(\d+):([\d.]+)", s)}
        elif "mean Y / U / V" in l:
            cur["y"] = {int(a): float(b) for a, b in re.findall(r"f(\d+) ([\d.]+)/", l)}
        elif "frame 0 vs start picture" in l:
            m = re.search(r"601 full: Y0 = ([\d.]+)\*pic ([+-][\d.]+).*picture mean 601 ([\d.]+)", l)
            cur["f0"] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        elif "vs frame 0 on still pixels" in l:
            m = re.search(r"frame (\d+)\s+vs frame 0 on still pixels: Y = ([\d.]+)\*Y0 ([+-][\d.]+)\s+\(dark end ([+-][\d.]+) at Y0=30, bright end ([+-][\d.]+)", l)
            cur["fits"][int(m.group(1))] = tuple(float(m.group(i)) for i in (2, 3, 4, 5))
        elif "last_frame_psnr" in l:
            cur["psnr"] = float(re.search(r'"psnr_db": ([\d.]+)', l).group(1))
    for b in blocks:
        m = re.search(r"s(\d+)$", b["clip"])
        if not m or "y" not in b or "f0" not in b:
            continue
        mode, seed = re.sub(r"-?s\d+$", "", b["clip"]), int(m.group(1))
        pic, y0 = 16 + 0.8588 * b["f0"][2], b["y"][0]
        off = {0: (y0 - pic) * K}
        ends = []
        for n, (a, bb, d, br) in sorted(b["fits"].items()):
            off[n] = off[0] + (a * y0 + bb - y0) * K
            ends += [d * K, br * K]
        f = {"off": off, "ends": ends}
        f["A text"], f["A leaves"] = b.get("text"), b.get("leaves")
        f["B1 offset"] = max(abs(v) for v in off.values())
        f["B1 signed"] = max(off.values(), key=abs)
        f["B1 ends"] = max(abs(v) for v in ends) if ends else None
        f["B1 ends signed"] = max(ends, key=abs) if ends else None
        f["B2 soft f8"], f["B2 soft f24"] = b.get("soft", {}).get(8), b.get("soft", {}).get(24)
        f["psnr"] = b.get("psnr")
        out.setdefault(mode, {})[seed] = f
    return out


def parse_b3(path):
    """{clip without .mp4: last-frame mean luma offset against the last picture}"""
    out = {}
    if os.path.exists(path):
        for l in open(path, errors="replace"):
            m = re.match(r"(\S+?)(?:\.mp4)? frame mean luma minus this picture's \(full-range 601\): (\{.*\})", l.strip())
            if m:
                out[os.path.basename(m.group(1))] = ast.literal_eval(m.group(2))["last"]
    return out


def last_json(path):
    r = None
    if os.path.exists(path):
        for l in open(path, errors="replace"):
            l = l.strip()
            if l.startswith("{"):
                try:
                    r = json.loads(l)
                except ValueError:
                    pass
    return r


def vals(figs, name):
    """[value at 44, 42, 43] or None when a seed is missing."""
    v = [(figs.get(s) or {}).get(name) for s in SEEDS]
    return None if any(x is None for x in v) else v


def outlier(v):
    """the seed whose value is more than 3 times the median of the three (sizes), or None"""
    med = statistics.median(abs(x) for x in v)
    for s, x in zip(SEEDS, v):
        if med > 0 and abs(x) > 3 * med:
            return s
    return None


def fm(x, d):
    return "n/a" if x is None else f"{x:.{d}f}"


def cell(v, d, mean=None):
    if v is None and mean is None:
        return "not read"
    if v is None:
        return fm(mean, d)
    return f"{fm(statistics.mean(v), d)} ({', '.join(fm(x, d) for x in v)})"


def read(name, ours, cons, ours_mean=None):
    """(reading, tolerance, notes) of one figure: the row's three-seed mean against Console's."""
    if cons is None or (ours is None and ours_mean is None):
        return None, None, "does not read on " + ("Console's side" if cons is None else "our side")
    sense, step, cap = SPEC[name]
    spread = max(cons) - min(cons)
    tol = min(max(spread, step), cap)
    notes = []
    if spread > cap:
        med = statistics.median(cons)
        s = max(zip(SEEDS, cons), key=lambda p: abs(p[1] - med))[0]
        notes.append(f"cap used: Console's spread {spread:.3g} comes from seed {s}")
    om, cm = (statistics.mean(ours) if ours else ours_mean), statistics.mean(cons)

    def r(a, b):
        d = a - b if sense == "lower" else b - a
        return "level" if abs(d) <= tol + 1e-9 else ("better" if d < 0 else "worse")

    out = r(om, cm)
    for side, v in (("ours", ours), ("Console", cons)):
        s = outlier(v) if v else None
        if s:
            alt = r(statistics.median(ours) if ours else ours_mean, statistics.median(cons))
            notes.append(f"seed {s} makes the mean of {side}; by the medians: {alt}")
    return out, tol, "; ".join(notes)


def holds(name, v):
    """does this side hold RULE.txt's fixed threshold on this figure (values in seed order 44, 42, 43)"""
    if v is None or name not in FIXED:
        return None
    if name.startswith("B2"):
        return min(v) >= FIXED[name]
    if name.startswith("A"):
        return v[0] <= FIXED[name] and statistics.mean(v) <= FIXED[name]
    return max(v) <= FIXED[name]


def line_reading(rs):
    rs = [x for x in rs if x]
    if not rs:
        return None
    return "worse" if "worse" in rs else ("better" if "better" in rs else "level")


def console_side(v):
    figs = parse_rule(f"{C}/console-{v}.rule.txt")
    b3 = parse_b3(f"{C}/console-{v}.b3.txt")
    for mode, per in figs.items():
        for s, f in per.items():
            x = b3.get(f"{mode}-s{s}")
            f["B3 last offset"], f["B3 signed"] = (abs(x), x) if x is not None else (None, None)
    return figs


def main():
    ours = {}
    for name in ("lx", "hf", "fl", "em-a", "em-b", "mys"):
        ours.update(parse_rule(f"{T}/{name}.rule.txt"))
    ob3 = parse_b3(f"{C}/ours.b3.txt")
    ob3.update(parse_b3(f"{T}/lx.b3.txt"))
    for mode, per in ours.items():
        for s, f in per.items():
            x = ob3.get(f"{mode}-s{s}")
            f["B3 last offset"], f["B3 signed"] = (abs(x), x) if x is not None else (None, None)
    con = {v: console_side(v) for v in ("enc", "del")}
    lineD = json.load(open(f"{T}/lineD.json"))
    # Console's D, per mode and seed, from the scoring logs of the encoded clips
    cD = {}
    for p in glob.glob(f"{C}/vb-t1745-ttc-*.log"):
        for l in open(p, errors="replace"):
            if l.startswith("VB {"):
                r = json.loads(l[3:])
                m = re.match(r"t1745-ttc-(.+)-s(\d+)$", r["tag"])
                if m and all(k in r for k in ("subject_consistency", "background_consistency", "imaging_quality")):
                    cD.setdefault("ttc-lx-" + m.group(1), {})[int(m.group(2))] = {
                        "D subject": r["subject_consistency"], "D background": r["background_consistency"], "D imaging": r["imaging_quality"]}  # fmt: skip
    # cameras of single clips
    cam = {}
    for p in glob.glob(f"{C}/bg-one-*.jsonl") + glob.glob(f"{T}/bg-one-*.jsonl"):
        r = last_json(p)
        if r and "cam_px" in r:
            cam[r["label"] if "label" in r else os.path.basename(p)[7:-6]] = r["cam_px"]

    def pairs(label):
        """per seed: (ratio_own or None, why, arm static_frac, reference static_frac)"""
        out = {}
        for s in SEEDS:
            r = last_json(f"{C}/bg-{label}-s{s}.jsonl")
            if r is None:
                out[s] = (None, "not made yet", None, None)
                continue
            d, a = r.get("dense") or {}, r.get("arm") or {}
            why = ""
            if not r.get("valid") or "ratio_own" not in r or r.get("ratio_own") is None:
                why = "unreadable (static_frac %s / %s)" % (d.get("static_frac"), a.get("static_frac"))
            elif min(d.get("cam_px", 0), a.get("cam_px", 0)) < 0.5:
                why = "still camera (%.2f / %.2f px a frame)" % (d.get("cam_px", 0), a.get("cam_px", 0))
            out[s] = (None if why else r["ratio_own"], why, a.get("static_frac"), d.get("static_frac"))
        return out

    def c_line(label, own=False):
        """(cell text, reading, note) of line C from the three pairs of one label"""
        p = pairs(label)
        ok = [(s, p[s]) for s in SEEDS if p[s][0] is not None]
        txt = ", ".join(f"s{s} {fm(p[s][0], 2) if p[s][0] is not None else p[s][1]}" for s in SEEDS)
        if not ok:
            return "does not read: " + txt, None, ""
        mean = statistics.mean(x[1][0] for x in ok)
        sf_a, sf_d = statistics.mean(x[1][2] for x in ok), statistics.mean(x[1][3] for x in ok)
        if own:
            rd = "misses" if mean > 1.10 else "holds"
        else:
            rd = "worse" if mean > 1.10 else ("better" if mean < 0.91 else "level")
            if sf_d and sf_a < 0.7 * sf_d:
                rd = "worse"
        note = f"{len(ok)} of 3 seeds read" if len(ok) < 3 else ""
        v = [x[1][0] for x in ok]
        if len(v) == 3 and outlier(v):
            med = statistics.median(v)
            alt = ("misses" if med > 1.10 else "holds") if own else ("worse" if med > 1.10 else ("better" if med < 0.91 else "level"))
            note += f" seed {outlier(v)} makes the mean; by the median {med:.2f}: {alt}"
        return f"mean {mean:.2f} ({txt}); static_frac {sf_a:.2f} against the reference's {sf_d:.2f}", rd, note.strip()

    out = {"rows": [], "console": {}}
    md = []
    # Console's own figures against the fixed thresholds
    md.append("Console's own figures against RULE.txt's fixed thresholds (three-seed mean, then seeds 44, 42, 43):\n")
    md.append("| Console clip set | file | A text | A leaves | B1 largest offset | B1 largest end | B2 soft f8 | B2 soft f24 | B3 last-frame offset (PSNR) | lines Console misses |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    misses = {}
    for mode, kind in (("ttc-lx-ex4s-a", "start picture"), ("ttc-lx-ex4s-e", "first+last")):
        for v in ("enc", "del"):
            figs = con[v].get(mode, {})
            cells, miss = [], []
            for name in ("A text", "A leaves", "B1 offset", "B1 ends", "B2 soft f8", "B2 soft f24", "B3 last offset"):
                if name.startswith("B3") and kind != "first+last":
                    cells.append("does not apply")
                    continue
                x = vals(figs, name)
                c = cell(x, DEC[name.split()[0]])
                if name.startswith("B3") and x:
                    ps = vals(figs, "psnr")
                    sg = vals(figs, "B3 signed")
                    c += " signed " + ", ".join(fm(q, 1) for q in sg) + ("; PSNR " + ", ".join(fm(q, 1) for q in ps) + " dB" if ps else "")
                if name in ("B1 offset", "B1 ends") and x:
                    c += " signed " + ", ".join("%+.1f" % q for q in vals(figs, name.replace("offset", "signed").replace("ends", "ends signed")))
                cells.append(c)
                if x:
                    if name.startswith("B2"):
                        bad = min(x) < FIXED[name]
                    elif name.startswith("A"):
                        bad = x[0] > FIXED[name] or statistics.mean(x) > FIXED[name]
                    else:
                        bad = max(x) > FIXED[name]
                    if bad:
                        miss.append(name)
            lines = sorted({m.split()[0] for m in miss})
            misses[(mode, v)] = miss
            md.append(f"| {kind} ({mode}-s*) | {'after the one encode step (second generation)' if v == 'enc' else 'as delivered'} | " + " | ".join(cells) + f" | {', '.join(lines) if lines else 'none of A, B'}{' (' + ', '.join(miss) + ')' if miss else ''} |")
    own_c = c_line("ttc-own", own=True)
    md.append("")
    md.append(f"Console's own line C (its text `mo` clips over our HyperFlow 8 text clips of the same seed number, threshold 1.10): {own_c[0]}: {own_c[1] or 'does not read'}{'; ' + own_c[2] if own_c[2] else ''}.")
    cams = {m: [cam.get(f"{m}-s{s}") for s in SEEDS] for m in ("ttc-lx-ex4s-a", "ttc-lx-ex4s-e")}
    md.append("Console's camera on the picture clips, px a frame (seeds 44, 42, 43): " + "; ".join(f"{m}: {', '.join(fm(x, 2) for x in c)}" for m, c in cams.items()) + ".")
    dl = []
    for m in ("ttc-lx-ex4s-a", "ttc-lx-ex4s-e", "ttc-lx-mos-t", "ttc-lx-ex4s-t"):
        dl.append(f"{m}: " + " / ".join(cell(vals(cD.get(m, {}), n), 3) for n in ("D subject", "D background", "D imaging")))
    md.append("Console's line D (subject / background / imaging_quality; no fixed threshold for a clip with no record): " + "; ".join(dl) + ".")
    md.append("Console's line E (stills of seed 44, read by the worker): " + "; ".join(f"{m}: {E_CONSOLE[m] or 'nothing named'}" for m in sorted(E_CONSOLE)) + ("." if E_CONSOLE else "not read yet."))
    out["console"] = {"misses": {f"{m} {v}": x for (m, v), x in misses.items()}, "own_C": own_c, "cams": cams, "D": cD, "E": E_CONSOLE}
    md.append("")

    summary, detail = [], []
    for n, row, key, kind, rf, mode, tl, verdict, e_ours in ROWS:
        cm = CMODE["emt" if key == "emt2p" else kind]
        of = ours.get(mode, {}) if mode else {}
        lines, ccol, rcol, drows, wf = {}, [], [], [], []
        names = []
        if kind in "ae":
            names = ["A text", "A leaves", "B1 offset", "B1 ends", "B2 soft f8", "B2 soft f24"] + (["B3 last offset"] if kind == "e" else [])
        both = {}
        for name in names:
            ln = name.split()[0]
            ov = vals(of, name)
            res = {}
            for v in ("enc", "del"):
                cv = vals(con[v].get(cm, {}), name)
                res[v] = (cv,) + read(name, ov, cv)
            cv, rd, tol, note = res["enc"]
            both.setdefault(ln, {"enc": [], "del": []})
            both[ln]["enc"].append(rd)
            both[ln]["del"].append(res["del"][1])
            extra = ""
            if res["del"][1] and res["del"][1] != rd:
                extra = f"; on the delivered file: {res['del'][1]} (Console {cell(res['del'][0], DEC[ln])})"
            ho, hc = holds(name, ov), holds(name, cv)
            fx = "" if ho is None or hc is None else f"fixed {FIXED[name]}: ours {'holds' if ho else 'misses'}, Console {'holds' if hc else 'misses'}"
            note = "; ".join(x for x in (fx, note) if x)
            if rd == "worse":
                wf.append((name, ho))
            drows.append(f"| {n} | {name} | {cell(ov, DEC[ln])} | {cell(cv, DEC[ln])} | {fm(tol, 3)} | {rd or 'does not read'}{extra} | {note} |")
        for ln in ("A", "B1", "B2", "B3"):
            if ln in both:
                e, d = line_reading(both[ln]["enc"]), line_reading(both[ln]["del"])
                lines[ln] = e
                fs = [x for x in names if x.split()[0] == ln]
                ccol.append(f"{ln} " + ", ".join(fm(statistics.mean(x), DEC[ln]) if x else "not read" for x in (vals(con["enc"].get(cm, {}), f) for f in fs)))
                rcol.append(f"{ln} {e or 'does not read'}" + (f" (delivered file: {d})" if d and d != e else ""))
        # C
        if kind == "t":
            c = c_line(f"{tl}-vs-ttc")
            lines["C"] = c[1]
            ccol.append("C (row over Console) " + c[0])
            rcol.append(f"C {c[1] or 'does not read'}" + (f" ({c[2]})" if c[2] else ""))
            drows.append(f"| {n} | C ratio_own, row over Console | | {c[0]} | 0.91 to 1.10 | {c[1] or 'does not read'} | {c[2]} |")
            if c[1] == "worse":
                wf.append(("C", None))
        else:
            oc = [cam.get(f"{mode}-s{s}") for s in SEEDS]
            cc = cams[cm]
            moving = [s for s, a, b in zip(SEEDS, oc, cc) if a is not None and b is not None and min(a, b) >= 0.5]
            lines["C"] = None
            t = "still camera" if not moving else f"both cameras move at seed {moving}: pair to make"
            ccol.append(f"C {t} (Console's camera {', '.join(fm(x, 2) for x in cc)} px a frame)")
            rcol.append("C does not read (still camera: line A is the background line)" if not moving else "C pair to make")
            drows.append(f"| {n} | C camera px a frame | {', '.join(fm(x, 2) if x is not None else 'recorded: still camera' for x in oc)} | {', '.join(fm(x, 2) for x in cc)} | 0.5 px on both | {t} | |")
        # D
        dr = []
        for i, name in enumerate(("D subject", "D background", "D imaging")):
            cv = vals(cD.get(cm, {}), name)
            om = (lineD.get(key) or {}).get("mean", [None] * 3)[i]
            rd, tol, note = read(name, None, cv, ours_mean=om)
            dr.append(rd)
            if rd == "worse":
                wf.append((name, None))
            drows.append(f"| {n} | {name} | {fm(om, 3)} | {cell(cv, 3)} | {fm(tol, 3)} | {rd or 'does not read'} | {note} |")
        lines["D"] = line_reading(dr) if all(dr) else None
        ccol.append("D " + " / ".join(fm(statistics.mean(x), 3) if x else "not scored" for x in (vals(cD.get(cm, {}), f) for f in ("D subject", "D background", "D imaging"))))
        rcol.append(f"D {lines['D'] or 'does not read (Console not scored)'}" + (" (" + ", ".join(f"{a} {b}" for a, b in zip(("subject", "background", "imaging"), dr)) + ")" if all(dr) else ""))
        # E
        ec = E_CONSOLE.get(cm)
        if ec is None or e_ours is None:
            lines["E"] = None
            er = "does not read (" + ("Console's stills not read yet" if ec is None else "our stills not in task 1712's section") + ")"
        else:
            lines["E"] = "level" if bool(ec) == bool(e_ours) else ("worse" if e_ours else "better")
            er = lines["E"]
        ccol.append("E " + (ec or "nothing named" if ec is not None else "not read"))
        rcol.append("E " + er + (f" (ours: {e_ours})" if e_ours else ""))
        drows.append(f"| {n} | E stills | {e_ours or ('nothing named' if e_ours is not None else 'not in the section')} | {ec or ('nothing named' if ec is not None else 'not read')} | a named defect | {er} | |")
        # pulse (order 5185 and the addendum: a line of its own, read at equal encode; RULE.txt has no pulse line)
        _el = EQ.get(key, {}).get("lines", {})
        pe = _el.get("pulse still") or _el.get("pulse whole")
        if pe and pe.get("reading eq-enc vs delivered") and all(isinstance(x, (int, float)) for k in ("ours eq-enc", "Console delivered") for x in pe[k]):
            po, pc = (statistics.mean(pe[k]) for k in ("ours eq-enc", "Console delivered"))
            lines["pulse"] = pe["reading eq-enc vs delivered"]
            ccol.append(f"pulse {pc:.3f} (as delivered)")
            rcol.append(f"pulse {lines['pulse']} (ours {po:.3f} at Console's bit rate)")
            drows.append(f"| {n} | pulse ({'still area' if 'pulse still' in _el else 'whole frame'}), equal encode | {po:.3f} | {pc:.3f} | none in RULE.txt | {lines['pulse']} | order 5185 |")
        # line A at equal encode (RULE.txt's dated line of 12-13, message id 5154; the addendum): the verdict reads it there
        fa = [(_el.get(k) or {}).get("reading eq-enc vs delivered") for k in ("flick text", "flick leaves")]
        if lines.get("A") and all(fa):
            a1 = lines["A"]
            lines["A"] = "worse" if "worse" in fa else ("level" if "level" in fa else "better")
            rcol.append(f"A at equal encode: {lines['A']} (text {fa[0]}, leaves {fa[1]}); at one crf-17 encode on both sides: {a1}")
            if lines["A"] != "worse":
                wf = [(a, h) for a, h in wf if not a.startswith("A ")]
        applies = [ln for ln in lines]
        readl = [ln for ln in applies if lines[ln]]
        openl = [ln for ln in applies if not lines[ln] and not (ln == "C" and kind != "t")]
        worse = [ln for ln in readl if lines[ln] == "worse"]
        if worse:
            bar = "does not pass: worse on " + ", ".join(worse)
            hl = [a for a, h in wf if h is True]
            ml = [a for a, h in wf if h is False]
            if wf and not ml and len(hl) == len(wf):
                bar += " (each figure it is worse on still holds RULE.txt's fixed threshold: " + ", ".join(hl) + ")"
            elif ml:
                bar += " (of these, over RULE.txt's fixed threshold too: " + ", ".join(ml) + ")"
        elif openl:
            bar = "level or better on the lines that read (" + ", ".join(readl) + "); open: " + ", ".join(openl)
        else:
            bar = "passes: level or better on every line that applies (" + ", ".join(readl) + ")"
        ms = MISSED[key]
        sh = [m for m in ms if lines.get(m.rstrip("?")) in ("level", "better")]
        ns = [m for m in ms if lines.get(m.rstrip("?")) == "worse"]
        op = [m for m in ms if lines.get(m.rstrip("?")) is None]
        if not ms:
            shared = "no recorded miss"
        else:
            shared = "; ".join(x for x in (
                "shared with Console (level or better): " + ", ".join(sh) if sh else "",
                "not shared (worse than Console): " + ", ".join(ns) if ns else "",
                "open: " + ", ".join(op) if op else "") if x)
        summary.append(f"| {n} | {row} | {verdict} | {'<br>'.join(ccol)} | {'<br>'.join(rcol)} | {bar} | {shared} |")
        detail += drows
        out["rows"].append({"n": n, "row": row, "key": key, "console_mode": cm, "lines": lines, "bar": bar, "verdict_fixed": verdict, "missed": ms, "worse_figures": [[a, h] for a, h in wf], "shared": sh, "not_shared": ns, "open": op, "open_lines": openl})
    md.append("| # | row (as served, tree 2714361fe8e8) | by RULE.txt's fixed thresholds (task 1712's record) | Console's figure per line (three-seed mean; encoded once like our rows) | better / level / worse than Console per line | the user's bar by this reading | the row's recorded misses against Console |")
    md.append("|---|---|---|---|---|---|---|")
    md += summary
    md.append("")
    rs = out["rows"]
    name = lambda r: f"{r['n']} ({r['row'].split('<br>')[0]})"
    ps = [name(r) for r in rs if r["bar"].startswith("passes")]
    lo = [name(r) + ", open: " + ", ".join(r["open_lines"]) for r in rs if r["bar"].startswith("level or better")]
    no = [name(r) + ": worse on " + ", ".join(k for k, v in r["lines"].items() if v == "worse") for r in rs if r["bar"].startswith("does not pass")]
    cname = {"ttc-lx-ex4s-a": "start picture", "ttc-lx-ex4s-e": "first+last", "enc": "encoded once like our rows", "del": "as delivered"}
    deld = os.path.exists("/home/smarton/fasth3/data/console-lines/measures/console-del.rule.txt")
    cmiss = "; ".join(f"{cname[k.split()[0]]}, {cname[k.split()[1]]}: " + ("not read yet" if k.endswith("del") and not deld else (v if isinstance(v, str) else (", ".join(v) or "none")))
                      for k, v in out["console"]["misses"].items())  # fmt: skip
    md.append("**Under the table (the reading of the addendum; no fixed threshold is re-set here).** Rows that pass the user's bar, level with or "
              "better than Console on every line that applies and reads on both sides: " + ("; ".join(ps) or "none") + ". Level or better on the "
              "lines that read, with a line that does not read on one side: " + ("; ".join(lo) or "none") + ". Rows that do not pass: "
              + ("; ".join(no) or "none") + ". Lines Console itself misses by RULE.txt's fixed thresholds (lines to re-set): " + cmiss + ".")  # fmt: skip
    md.append("")
    md.append("Per figure (ours and Console: three-seed mean, then seeds 44, 42, 43; tolerance: Console's own spread between the reading step and the cap):\n")
    md.append("| # | figure | ours | Console | tolerance | reading | notes |")
    md.append("|---|---|---|---|---|---|---|")
    md += detail
    text = "\n".join(md) + "\n"
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(text)
    if len(sys.argv) > 2:
        json.dump(out, open(sys.argv[2], "w"), indent=1, default=str)
    print("\n".join(f"{r['n']:2d} {r['key']:6s} " + " ".join(f"{k}:{v or '-'}" for k, v in r["lines"].items()) + " | " + r["bar"][:40] + " | sh " + ",".join(r["shared"]) + " ns " + ",".join(r["not_shared"]) + " op " + ",".join(r["open"]) for r in out["rows"]))
    print("console misses:", {k: v for k, v in out["console"]["misses"].items()}, "| own C:", own_c[1], own_c[0][:80])


if __name__ == "__main__":
    main()
