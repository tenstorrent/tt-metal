#!/usr/bin/env python3
"""eq1745.py [OUT.json [OUT.md]]: the flicker and pulse lines of task 1745's Console columns on equal encodes (order 5185).
Per row and per line: ours at "eq-enc" (our clip re-encoded to the video bit rate of Console's clip of the same kind and
seed, eq/<name>.mp4) against Console "delivered" (its file as it came), three seeds (44, 42, 43); and, beside it, the
one-encode reading (ours "1x crf17" against Console "1x crf17"). Figures and scripts:
  kind a (start picture): flicker = first.py static text and leaves (the rule's line A); pulse not measured: "follows".
  kind e (first+last): flicker = method.py static_text, static_leaves; pulse = pulse1432.py read, still amp.
  kind t / emt (text): flicker = flicker1634c.py arm.on_own_mask (still area); pulse = pulse1634c.py whole.amp.
Tolerance and better / level / worse: table1745.read (Console's own spread over its seeds between a step and a cap).
Reads only records of eq1745's measures (data/console-lines/eq35/m from the lane, or EQM=.../eq/m for the project-host set; measures/). Python -I. No clip is read here."""
import glob, importlib.util, json, os, re, statistics, sys

H = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("table1745", os.path.join(H, "table1745.py"))
T45 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T45)
D = "/home/smarton/fasth3/data/console-lines"
# figures of our clips: the ones taken on yyz2-d35u02 (eq35/m, message id 5201); EQM=<folder> reads another set
# (eq/m: the 6 clips the project host encoded and measured, the cross-check)
EM, M = os.environ.get("EQM", f"{D}/eq35/m"), f"{D}/measures"
SEEDS = T45.SEEDS
T45.SPEC.update({"flick text": ("lower", 0.01, 0.05), "flick leaves": ("lower", 0.01, 0.05), "flick still": ("lower", 0.25, 1.0),
                 "pulse still": ("lower", 0.005, 0.02), "pulse whole": ("lower", 0.05, 0.2)})
LINES = {"a": ["flick text", "flick leaves"], "e": ["flick text", "flick leaves", "pulse still"],
         "t": ["flick still", "pulse whole"], "emt": ["flick still", "pulse whole"]}
CTOK = T45.CMODE  # kind -> Console clip token


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def jline(p):
    try:
        return json.loads(open(p).readline())
    except Exception:
        return None


def first_txt(p):
    """first.py line of a file: (static text, leaves) or None"""
    try:
        for l in open(p, errors="replace"):
            m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", l)
            if m:
                return {"flick text": float(m.group(1)), "flick leaves": float(m.group(2))}
    except Exception:
        pass
    return None


def pulse_e(p, name):
    """still amp of one clip in a pulse1432 read file (jsonl of all clips or one)"""
    try:
        for l in open(p):
            r = json.loads(l)
            if r.get("name") == name:
                return abs(r["still"]["amp"])
    except Exception:
        pass
    return None


def ours_fig(name, kind, var):
    """figures of one of our clips: var 'eq' (eq/m) or 'dl' (the one-encode clip, 1x crf17)"""
    f = {}
    if kind == "a":
        if var == "eq":
            return first_txt(f"{EM}/{name}-eq-first.txt")
        return None  # dl comes from the rule files (see main)
    if kind == "e":
        j = jload(f"{EM}/{name}-{var}-method.json")
        if j:
            f["flick text"], f["flick leaves"] = j[0]["static_text"], j[0]["static_leaves"]
        p = pulse_e(f"{EM}/{name}-{var}-pulse.jsonl", name)
        if p is not None:
            f["pulse still"] = p
        return f or None
    j = jload(f"{EM}/{name}-{var}-flicker.json")
    if j:
        f["flick still"] = j["arm"]["on_own_mask"]
    j = jload(f"{EM}/{name}-{var}-pulsew.json")
    if j:
        f["pulse whole"] = abs(j["whole"]["amp"])
    return f or None


def cons_fig(token, seed, kind, var):
    """Console's figures; var 'del' (as delivered) or 'enc' (re-encoded once, crf 17)"""
    n = f"{token}-s{seed}"
    f = {}
    if kind == "a":
        p = f"{M}/console-{var}.rule.txt"
        if os.path.exists(p):
            r = T45.parse_rule(p).get(token, {}).get(seed)
            if r:
                return {"flick text": r["A text"], "flick leaves": r["A leaves"]}
        return None
    if kind == "e":
        j = jload(f"{M}/fd-method-{n}-{var}.json")
        if j:
            f["flick text"], f["flick leaves"] = j[0]["static_text"], j[0]["static_leaves"]
        p = pulse_e(f"{M}/fd-pulse-ttc-e-{var}.jsonl", n)
        if p is not None:
            f["pulse still"] = p
        return f or None
    j = jload(f"{M}/fd-flicker-{n}-{var}.json")
    if j:
        f["flick still"] = j["arm"]["on_own_mask"]
    j = jload(f"{M}/fd-pulsew-{n}-{var}.json")
    if j:
        f["pulse whole"] = abs(j["whole"]["amp"])
    return f or None


def bitrate(token, seed):
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=bit_rate", "-of", "csv=p=0",
                          f"{D}/clips/{token}-s{seed}/{token}-s{seed}.mp4"], capture_output=True, text=True)
    return out.stdout.strip()


def vals(per_seed, line):
    v = [(per_seed.get(s) or {}).get(line) for s in SEEDS]
    return None if any(x is None for x in v) else v


def row_figs(names, kind, oneenc):
    """names: seed -> clip name. returns {line: {...}}"""
    tok = CTOK[kind]
    eq = {s: ours_fig(n, kind, "eq") for s, n in names.items()}
    dl = {s: ours_fig(n, kind, "dl") for s, n in names.items()} if kind != "a" else oneenc
    cdel = {s: cons_fig(tok, s, kind, "del") for s in SEEDS}
    cenc = {s: cons_fig(tok, s, kind, "enc") for s in SEEDS}
    res = {}
    for ln in LINES[kind]:
        oe, od, cd, ce = vals(eq, ln), vals(dl, ln), vals(cdel, ln), vals(cenc, ln)
        r_eq = T45.read(ln, oe, cd)[0] if oe and cd else None
        r_1x = T45.read(ln, od, ce)[0] if od and ce else None
        res[ln] = {"ours eq-enc": oe, "ours 1x crf17": od, "Console delivered": cd, "Console 1x crf17": ce,
                   "reading eq-enc vs delivered": r_eq or "follows", "reading 1x vs 1x": r_1x or "follows"}
    return res


def main():
    out = {}
    ours_rule = {}
    for nm in ("lx", "hf", "fl", "em-a", "em-b", "mys"):
        ours_rule.update(T45.parse_rule(f"{T45.T}/{nm}.rule.txt"))
    for (n, row, key, kind, rf, mode, tl, verdict, _e) in T45.ROWS:
        label = mode if mode else {"emt": "em-ex4t-10-f8r3-2p", "flt": "t1712fl-served-mos-n243-f6-t", "hft": "t1712hf-served-hmos-n243-f8-t",
                                    "lxt": "t1712lx-served-lmos-n243-f4-t"}[tl]
        names = {s: f"{label}-s{s}" for s in SEEDS}
        one = None
        if kind == "a":
            one = {s: {"flick text": (ours_rule.get(label, {}).get(s) or {}).get("A text"),
                       "flick leaves": (ours_rule.get(label, {}).get(s) or {}).get("A leaves")} for s in SEEDS}
        out[key] = {"row": row, "kind": kind, "lines": row_figs(names, kind if kind != "emt" or True else kind, one)}
    # Flash first-dense arms (order 5176): all 6 forwards (sol6) and first forward dense (sol5d1) against their stock twins
    for arm in ("sol6", "sol5d1", "stock"):
        for kind, case in (("e", "ex4s-n243-fx-e"), ("t", "mos-n243-fx-t")):
            names = {s: f"fl1736-{arm}-{case}-s{s}" for s in SEEDS}
            out[f"fl-{arm}-{kind}"] = {"row": f"Flash {arm} {'first+last' if kind == 'e' else 'text'}", "kind": kind,
                                       "lines": row_figs(names, kind, None)}
    for k in ("e", "a", "t", "emt"):
        out[f"_bitrate-{k}"] = {str(s): bitrate(CTOK[k], s) for s in SEEDS}
    return out


def md(out):
    L = ["| row | line | ours eq-enc (44, 42, 43) | Console delivered | reading at equal encode | ours 1x crf17 | Console 1x crf17 | 1x reading |", "|---|---|---|---|---|---|---|---|"]
    fm = lambda v: "follows" if not v else f"{statistics_mean(v):.3f} ({', '.join(f'{x:.3f}' for x in v)})"
    for k, r in out.items():
        if k.startswith("_"):
            continue
        for ln, x in r["lines"].items():
            L.append(f"| {r['row']} | {ln} | {fm(x['ours eq-enc'])} | {fm(x['Console delivered'])} | {x['reading eq-enc vs delivered']} | "
                     f"{fm(x['ours 1x crf17'])} | {fm(x['Console 1x crf17'])} | {x['reading 1x vs 1x']} |")
    return "\n".join(L)


def gate(out, key):
    """flicker and pulse gate of a row at equal encode: ('pass'|'not pass'|'follows', [lines worse than Console])"""
    ls = out[key]["lines"]
    rd = {ln: x["reading eq-enc vs delivered"] for ln, x in ls.items()}
    worse = [ln for ln, r in rd.items() if r == "worse"]
    if worse:
        return "not pass", worse
    if any(r == "follows" for r in rd.values()):
        return "follows", [ln for ln, r in rd.items() if r == "follows"]
    return "pass", []


def block(out):
    """the text put under the table: encodes, the equal-encode figures, the Flash rows"""
    br = {k[len("_bitrate-"):]: v for k, v in out.items() if k.startswith("_bitrate-")}
    rate = lambda k: " / ".join(f"{int(br[k][str(s)])/1000:.0f}" for s in SEEDS if br[k].get(str(s)))
    L = ["**Flicker and pulse at equal encode (order 5185).** Console delivers a coarser encode than ours. For the flicker and pulse lines only, "
         "each of our clips (the row's own) was re-encoded video only to the ffprobe video bit rate of Console's clip of the same job kind and seed "
         "(x264 veryfast, two-pass average bit rate, yuv420p; all 60 clips encoded and measured on yyz2-d35u02 with the same ffmpeg 4.4.2 and x264 core 163 files by sha256 as the project host, order 5201): this is the column `ours eq-enc`. `Console delivered` is Console's file as it came. "
         "The reading better / level / worse for these two lines uses these two columns (tolerance: Console's own spread over its three seeds, "
         "as everywhere in this table); the reading with both sides encoded once at crf 17 (`1x crf17`, the encode of every other column) is beside it. "
         f"Console video bit rates, seeds 44 / 42 / 43, kbit/s: start picture {rate('a')}; first+last {rate('e')}; text (hedgehog ex4) {rate('emt')}; text (`mo`) {rate('t')}. "
         "Detail, sharpness, thin-line, luma, background and VBench columns stay on the delivered 1x crf17 clips: Console's own detail comes from its coarser encode "
         "(our detail drops 6 to 13 percent at crf 23), so on those lines Console's figures read lower than its source would and the readings lean towards our side. "
         "A figure that did not finish in time reads `follows`. Start-picture pulse is not measured (`follows`). No person watched any clip: every figure is a measure.", ""]
    L.append(md(out))
    fl = []
    for key, name in (("fl-sol6-e", "Flash all 6 forwards Sol-Attn, first+last"), ("fl-sol5d1-e", "Flash first forward dense, first+last"),
                      ("fl-sol5d1-t", "Flash first forward dense, text"), ("fl-sol6-t", "Flash all 6 forwards Sol-Attn, text")):
        if key in out:
            g, w = gate(out, key)
            fl.append(f"{name}: {g} on flicker and pulse at equal encode" + (f" (Console is lower on {', '.join(w)})" if w else ""))
    L += ["", "**Flash rows, the flicker and pulse gate at equal encode:** " + "; ".join(fl) + ".", ""]
    return "\n".join(L)


statistics_mean = statistics.mean

if __name__ == "__main__":
    o = main()
    json.dump(o, open(sys.argv[1] if len(sys.argv) > 1 else f"{H}/eq1745.json", "w"), indent=1)
    t = md(o)
    open(sys.argv[2] if len(sys.argv) > 2 else f"{H}/eq1745.md", "w").write(t + "\n")
    open((sys.argv[2] if len(sys.argv) > 2 else f"{H}/eq1745.md").replace(".md", ".block.md"), "w").write(block(o) + "\n")
    print(t)
