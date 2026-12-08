#!/usr/bin/env python3
"""rule1508.py (task 1508), adapted from tt-project/t1442/l3rule1442.py; the tests are table1442.py's, unchanged.

  rule1508.py rows <arm>   ROWS-<arm>.txt: every R1-R6 line of RULE.txt for the arm against S as three-seed means,
                           each seed listed (44/42/43), 'holds' or 'MISS'; the arm beside it the same way; for ML and
                           ML3 the B4(b) lines against the same clip without Mystic (L / L3).
  rule1508.py table        TABLE.txt: one per-seed table over all arms present, S, L, L3, Ls3 beside.

Reads the per-clip files post1508.sh made under round2/ and, read only, task 1442's (eros-adapters) and task 1422's
(fast-vs-full). A seed with no export yet is 'not rendered yet' and the arm's verdict is then 'incomplete'."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import times1508  # noqa: E402

R1 = "/home/smarton/fasth3/private/eros-adapters"   # task 1442's results: read only
R22 = "/home/smarton/fasth3/private/fast-vs-full"   # task 1422's results (arm S, the 50-step clip): read only
R = os.environ.get("R1508", R1 + "/round2")         # this task's results
OUT = os.environ.get("OUT1508", "/home/smarton/fasth3/data/t1508/out")
OUT42 = "/home/smarton/fasth3/data/t1442/out"       # read only
OUT22 = "/home/smarton/fasth3/data/t1422/out"       # read only
SEEDS = (44, 42, 43)
# arm: (clip name prefix, token)
ARMS = {"S": ("srv", "ex4fl-10-f4-eu"), "L": ("L", "ex4fl-10-f4-eu"), "L3": ("L3", "ex4fl-10-f3-eu"),
        "Ls3": ("Ls3", "ex4fl-10-f3-eu"), "ML": ("ML", "ex4fl-10-f4-eu"), "ML3": ("ML3", "ex4fl-10-f3-eu"),
        "2pL3": ("2pL3", "ex4fl-10-f4r3-2e"), "2pLs3": ("2pLs3", "ex4fl-10-f4r3-2e"), "L4s": ("L4s", "ex4fl-10-f4-eu")}
# new arm: (the arm beside it, what it is)
NEW = {"ML": ("L", "v1nm025 (Mystic fuse on) + LightX2V x1.0 with L's keys, 4 forwards"),
       "ML3": ("L3", "v1nm025 (Mystic fuse on) + LightX2V x1.0 with L3's keys, 3 forwards"),
       "2pL3": ("L3", "v1n + LightX2V x1.0 with L3's keys, two passes: 4 small forwards, learned upscaler, 3 full forwards"),
       "2pLs3": ("Ls3", "v1n + LightX2V x1.0 with Ls3's keys, two passes: 4 small forwards, learned upscaler, 3 full forwards"),
       "L4s": ("L", "task 1442's arm Ls (L with MINIMAX_H3_SDPA_MM_FIDELITY=hifi2, 4 forwards): seeds 44 and 42 are its "
                    "clips, seed 43 rendered here")}
W = 6   # width of the arm column (ROWS-Ls3-rule.txt has 4; the names here are longer)


def name(arm, seed):
    if arm == "L4s" and seed in (44, 42):
        return f"Ls-ex4fl-10-f4-eu-s{seed}"   # task 1442's clip
    return f"{ARMS[arm][0]}-{ARMS[arm][1]}-s{seed}"


def path(sub, n, ext):
    for res in (R, R1, R22):
        p = f"{res}/{sub}/{n}-raw.{ext}"
        if os.path.exists(p):
            return p
    return None


def jl(p, key):
    out = {}
    if os.path.exists(p):
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and key in r:
                out[r[key]] = r
    return out


def load_json(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}


_memo = {}


def memo(key, make):
    if key not in _memo:
        _memo[key] = make()
    return _memo[key]


def crisp_all():
    out = {}
    for res in (R22, R1, R):
        out.update(jl(f"{res}/crisp.jsonl", "label"))
    return out


def heads_all():
    out = {}
    for res in (R22, R1, R):
        out.update(load_json(f"{res}/headdrop.json"))
    return out


def rows_all():
    out = {}
    for res in (R22, R1, R):
        out.update(jl(f"{res}/rows.jsonl", "name"))
    return out


def crisp_row(rec, win):   # table1442.py's crisp_row: band c at frames 8, 24, 120
    d = rec.get("win", {}).get(win)
    if not d:
        return {}
    v = [float(x) if x is not None else float("nan") for x in d["c"]]
    return {f"f{i}": (v[i] if i < len(v) and v[i] == v[i] else None) for i in (8, 24, 120)}


def pulse(arm, seed):
    """(arm's pulse amp, S's pulse amp in the same still mask): the group post1508.sh made, else task 1442's."""
    files = [f"{R}/pulse/{arm}-s{seed}-rows.jsonl"] if arm in NEW else []
    files.append(f"{R1}/pulse/cLs3-s{seed}-rows.jsonl")   # S, 50, L, L3, Ls3 in one mask
    for p in files:
        rows = jl(p, "name")
        a, s = rows.get(name(arm, seed)), rows.get(name("S", seed))
        if a and s:
            return a.get("still", {}).get("amp"), s.get("still", {}).get("amp")
    return None, None


def clip(arm, seed):
    n = name(arm, seed)
    c = {"name": n, "rendered": path("clips", n, "mp4") is not None}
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
        c["kept_min"] = load_json(p).get("kept_min")
    rec = memo("crisp", crisp_all).get(n)
    if rec:
        for w in ("eyes", "quill"):
            for k, v in crisp_row(rec, w).items():
                c[f"{w}_{k}"] = v
    c["p_amp"], c["p_amp_S"] = pulse(arm, seed)
    h = memo("heads", heads_all).get(n)
    c["head_D"] = h.get("D") if isinstance(h, dict) else None
    if c["head_D"] is None:   # no t1380 row (L3, Ls3, Ls): t1334's row of the same shift (equal wherever both exist)
        c["head_D"] = (memo("rows4", rows_all).get(n + "-raw") or {}).get("head", {}).get("D")
    for res in (R, R1):
        hd = memo(f"hd {res} {seed}", lambda: jl(f"{res}/series/hd-s{seed}.jsonl", "name")).get(n)
        if hd and "own" in hd:
            c["Dll_own"] = hd["own"]["D"]
            break
    return c


def rule_rows():
    """(rule, label, key, test, what): table1442.py's and l3rule1442.py's lines, thresholds unchanged."""
    rows = [("R1", "sign-text flicker", "sign_fl", lambda a, s: a <= 0.70 * s, "needs at least 30 % under S"),
            ("R1", "leaves flicker", "leaves_fl", lambda a, s: a <= 0.70 * s, "needs at least 30 % under S"),
            ("R2", "pulse amp (S in the same still mask)", "p_amp", lambda a, s: a <= 0.60 * s, "needs at most 0.6 of S")]
    for w, lab in (("eyes", "eyes"), ("quill", "quills")):
        for f in (8, 24, 120):
            rows.append(("R3", f"{lab} band c f{f}", f"{w}_f{f}", lambda a, s: a >= 0.97 * s, "not more than 3 % under S"))
    for f in (8, 24, 120):
        rows.append(("R3", f"fur detail f{f} (rewards grain)", f"det{f}", lambda a, s: a >= 0.97 * s, "not more than 3 % under S"))
    for f in (0, 8, 24, 120):
        rows.append(("R4", f"luma against the start picture f{f}", f"luma{f}", lambda a, s: abs(a) <= abs(s) + 1.0,
                     "not more than 1 grey level further off than S"))
    rows.append(("R5", "kept_min", "kept_min", lambda a, s: a >= s - 0.05, "not more than 0.05 under S (repaint: by eye)"))
    rows.append(("R6", "head dip D, export", "head_D", lambda a, s: a <= s, "not deeper than S"))
    rows.append(("R6", "head dip D, lossless frames", "Dll_own", lambda a, s: a <= s, "not deeper than S"))
    return rows


class Clips:
    def __init__(self, arms):
        self.C = {a: [clip(a, s) for s in SEEDS] for a in arms}

    def vals(self, arm, k, side="arm"):
        """the three per-seed values of key k: the arm's, or S's as the arm's line reads it."""
        if side == "arm":
            return [c.get(k) for c in self.C[arm]]
        if k == "p_amp":
            return [c.get("p_amp_S") for c in self.C[arm]]
        return [c.get(k) for c in self.C["S"]]

    def missing(self, arm):
        return [s for s, c in zip(SEEDS, self.C[arm]) if not c["rendered"]]


def mean(v):
    return None if any(x is None for x in v) else sum(v) / len(v)


def each(v):
    return "/".join("-" if x is None else f"{x:.2f}" for x in v)


def fmt(x):
    return "-" if x is None else f"{x:.2f}"


def lines(K, arm):
    """prints the arm's R lines against S; returns (missed rules, not-read rules, seeds not rendered)."""
    miss, unread, gone = [], [], K.missing(arm)
    for rule, lab, k, test, what in rule_rows():
        va, vs = K.vals(arm, k), K.vals(arm, k, "S")
        a, s = mean(va), mean(vs)
        ok = None if a is None or s is None else test(a, s)
        mark = "holds" if ok else "MISS" if ok is False else "not read" if not gone else "no clip" if len(gone) == len(SEEDS) else "partial"
        if ok is False:
            miss.append(rule)
        elif ok is None and not gone:
            unread.append(f"{rule} ({lab})")
        pct = "" if a is None or not s else f" [{100 * (a / s - 1):+.1f} %]"
        tail = f"; seed{'s' if len(gone) > 1 else ''} {', '.join(map(str, gone))} not rendered yet" if gone and ok is None else ""
        print(f"  {arm:<{W}}{rule:<3}{mark:<9}{lab}: {arm} {fmt(a)} ({each(va)}) against S {fmt(s)} ({each(vs)}){pct}; {what}{tail}")
    return sorted(set(miss)), unread, gone


def verdict(arm, miss, unread, gone):
    if gone:
        return (f"  {arm}: incomplete: seed{'s' if len(gone) > 1 else ''} {', '.join(map(str, gone))} not rendered yet"
                + (f"; of the lines that could be read, misses {', '.join(miss)}" if miss else ""))
    if not miss and not unread:
        return f"  {arm}: holds R1 to R6 on these rows (R7 by eye, R8 by TIMES.txt)"
    return (f"  {arm}: " + (f"misses {', '.join(miss)}" if miss else "no line missed")
            + (f"; not read: {', '.join(unread)}" if unread else ""))


def b4b(K, arm, tw):
    print(f"B4(b): Mystic on against off, same noise: {arm} against {tw} (three-seed means, each seed listed)")
    gone = K.missing(arm)
    blur, dark = [], None
    for f in (8, 24, 120):
        va, vt = K.vals(arm, f"det{f}"), K.vals(tw, f"det{f}")
        a, t = mean(va), mean(vt)
        ok = None if a is None or t is None else a < 0.97 * t
        blur.append((f, ok))
        mark = "remains" if ok else "gone" if ok is False else "not read" if not gone else "no clip" if len(gone) == len(SEEDS) else "partial"
        pct = "" if a is None or not t else f" [{100 * (a / t - 1):+.1f} %]"
        print(f"  {arm:<{W}}B4b {mark:<9}fur detail f{f}: {arm} {fmt(a)} ({each(va)}) against {tw} {fmt(t)} ({each(vt)}){pct}; "
              f"fur blur remains if more than 3 % under {tw}")
    va, vt = K.vals(arm, "luma120"), K.vals(tw, "luma120")
    a, t = mean(va), mean(vt)
    dark = None if a is None or t is None else a < t - 1.0
    mark = "remains" if dark else "gone" if dark is False else "not read" if not gone else "no clip" if len(gone) == len(SEEDS) else "partial"
    diff ="" if a is None or t is None else f" [{a - t:+.2f} grey levels]"
    print(f"  {arm:<{W}}B4b {mark:<9}luma against the start picture f120: {arm} {fmt(a)} ({each(va)}) against {tw} {fmt(t)} ({each(vt)}){diff}; "
          f"darkening remains if more than 1 grey level further below than {tw}")
    if gone or any(ok is None for _, ok in blur) or dark is None:
        why = f"seed{'s' if len(gone) > 1 else ''} {', '.join(map(str, gone))} not rendered yet" if gone else "a row is not read"
        print(f"  {arm} B4(b): incomplete: {why}")
    else:
        fr = [f"f{f}" for f, ok in blur if ok]
        print(f"  {arm} B4(b): fur blur remains: " + (f"yes ({', '.join(fr)})" if fr else "no")
              + "; darkening remains: " + ("yes" if dark else "no"))


def cmd_rows(arm):
    tw, what = NEW[arm]
    K = Clips(["S", arm, tw])
    print(f"arm {arm} ({what}), seeds 44, 42, 43, by RULE.txt's own measures (R1 to R6), each line against S as a")
    print(f"three-seed mean with each seed listed; arm {tw} of task 1442 beside it. R7: the crops, looks and pairs; R8: TIMES.txt.")
    print(f"clips: {', '.join(c['name'] if c['rendered'] else c['name'] + ' (not rendered yet)' for c in K.C[arm])}")
    print(verdict(arm, *lines(K, arm)))
    print(verdict(tw, *lines(K, tw)))
    if arm in ("ML", "ML3"):
        b4b(K, arm, tw)


def seconds():
    """clip name -> (render_s, state) from the render records of this task and, read only, tasks 1442 and 1422."""
    out = {}
    for folder in ([f"{OUT42}/{a}" for a in ("L", "L3", "Ls3", "Ls")] + [f"{OUT22}/srv"]
                   + [f"{OUT}/{lab}" for lab in ("ML", "2pL3", "2pLs3")]):
        label = os.path.basename(folder)
        for r in times1508.records(folder):
            if r["state"] in ("first", "steady"):
                n = r["name"]
                for arm, (lab, tok, _) in times1508.NEW.items():   # ML3 and L4s: named after the arm, not the folder
                    if folder.startswith(OUT) and lab == label and r["arm_token"] == tok:
                        n = arm + n[len(label):]
                out[n] = (r["render_s"], r["state"])
    return out


def cmd_table():
    arms = ["S", "L", "L3", "Ls3"] + list(NEW)
    K = Clips(arms)
    sec = seconds()
    print("Per-seed table, task 1508: the new arms present, with S, L, L3 and Ls3 of task 1442 beside (their numbers read from")
    print("where task 1442 left them). 'pulse/S' = the arm's pulse amp over S's in the same still mask. 'lines missed' is this")
    print("seed alone against S's clip of the same seed, with the rule's thresholds; the rule itself reads three-seed means")
    print("(ROWS-<arm>.txt). Seconds = the clip's own render time; * = first timed clip of its arm in its process, not a warm")
    print("time (TIMES.txt has the steady times; S as served is 10.18 s).")
    head = (f"  {'arm':<6} {'seed':>4} {'seconds':>8} {'sign fl':>7} {'leaves fl':>9} {'pulse/S':>7} {'eyes f120':>9} {'quills f120':>11} "
            f"{'fur f120':>8} {'luma f120':>9} {'kept_min':>8}  lines missed")
    print(head)

    def cell(x, w, d=2):
        return f"{'-':>{w}}" if x is None else f"{x:>{w}.{d}f}"

    for arm in arms:
        if arm in NEW and len(K.missing(arm)) == len(SEEDS):
            print(f"  {arm:<6} no clip yet")
            continue
        for i, seed in enumerate(SEEDS):
            c = K.C[arm][i]
            if not c["rendered"]:
                print(f"  {arm:<6} {seed:>4} not rendered yet")
                continue
            t = sec.get(c["name"])
            ts = f"{'-':>8}" if not t else f"{t[0]:>7.2f}{'*' if t[1] == 'first' else ' '}"
            ratio = c["p_amp"] / c["p_amp_S"] if c.get("p_amp") is not None and c.get("p_amp_S") else None
            if arm in NEW and all(c.get(k) is None for k in ("sign_fl", "det120", "kept_min", "eyes_f120", "p_amp")):
                print(f"  {arm:<6} {seed:>4} {ts} clip {c['name']} is there, not measured yet (post1508.sh {arm})")
                continue
            if arm == "S":
                missed = "-"
            else:
                m, q = [], False
                for rule, _lab, k, test, _what in rule_rows():
                    a, s = K.vals(arm, k)[i], K.vals(arm, k, "S")[i]
                    if a is None or s is None:
                        q = True
                    elif not test(a, s):
                        m.append(rule)
                missed = (", ".join(sorted(set(m))) or "none") + (" (some lines not read)" if q else "")
            print(f"  {arm:<6} {seed:>4} {ts} {cell(c.get('sign_fl'), 7)} {cell(c.get('leaves_fl'), 9)} {cell(ratio, 7)} "
                  f"{cell(c.get('eyes_f120'), 9)} {cell(c.get('quill_f120'), 11)} {cell(c.get('det120'), 8)} "
                  f"{cell(c.get('luma120'), 9, 1)} {cell(c.get('kept_min'), 8, 3)}  {missed}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "rows" and sys.argv[2] in NEW:
        cmd_rows(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] == "table":
        cmd_table()
    else:
        sys.exit("usage: rule1508.py rows <ML|ML3|2pL3|2pLs3|L4s> | rule1508.py table")
