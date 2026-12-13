#!/usr/bin/env python3
"""eq1745.py [OUT.json [OUT.md]]: the flicker and pulse lines of task 1745's Console columns on equal encodes (order 5185).
Per row and per line: ours at "eq-enc" (our clip re-encoded to the video bit rate of Console's clip of the same kind and
seed, eq/<name>.mp4) against Console "delivered" (its file as it came), three seeds (44, 42, 43); and, beside it, the
one-encode reading (ours "1x crf17" against Console "1x crf17"). Figures and scripts:
  kind a (start picture): flicker = first.py static text and leaves (the rule's line A); pulse not measured: "follows".
  kind e (first+last): flicker = method.py static_text, static_leaves; pulse = pulse1432.py read, still amp.
  kind t / emt (text): flicker = flicker1634c.py arm.on_own_mask (still area); pulse = pulse1634c.py whole.amp.
Tolerance and better / level / worse: table1745.read (Console's own spread over its seeds between a step and a cap).
Reads only records of eq1745's measures (data/console-lines/eq/m, measures/). Python -I. No clip is read here."""
import glob, importlib.util, json, os, re, statistics, sys

H = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("table1745", os.path.join(H, "table1745.py"))
T45 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T45)
D = "/home/smarton/fasth3/data/console-lines"
EM, M = f"{D}/eq/m", f"{D}/measures"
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


statistics_mean = statistics.mean

if __name__ == "__main__":
    o = main()
    json.dump(o, open(sys.argv[1] if len(sys.argv) > 1 else f"{H}/eq1745.json", "w"), indent=1)
    t = md(o)
    open(sys.argv[2] if len(sys.argv) > 2 else f"{H}/eq1745.md", "w").write(t + "\n")
    print(t)
