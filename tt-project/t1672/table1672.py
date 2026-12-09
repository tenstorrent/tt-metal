#!/usr/bin/env python3
"""Task 1672: per-stage table of the two timing arms (O = ours, H = the author's tree), after RULE-1672.md.

Reads out/ss1672o<n>/ and out/ss1672h<n>/ (results.jsonl, setup.jsonl, run.log), jobs/t1672-j<n>/arms.txt and flash-*.log
of --lane. Prints plain text (and to --out). Standard library only. A missing field prints n/a.
  --pair N O_DIR H_DIR   point repetition N at other folders (repeatable)     --first   print only the FIRST: line
  --lenient              test only: skip the frame-count and clip-name filters (the rule's filters are the default)
"""
import argparse
import glob
import json
import os
import re
import sys

THR = 0.05          # s, a stage, a single forward included (RULE FASTER)
LOAD_GAP = 5.0      # mean 1-minute loads of the two arms within this
MIN_TIMED = 3       # timed clips of each tree for a repetition to count
MIN_TABLE = 5       # the CLIPS paragraph's "at least 5 timed clips a tree" (noted, not a gate)
FRAMES, STEPS = 243, 6
NAME_RE = re.compile(r"-ex4s-n243-f6-t-s\d+(-r\d+)?$")
AUTHOR_S, TARGET_S = 13.54, 8.0
DEFAULT_LANE = "/home/smarton/fasth3/data/t1672/lane-yyz2-d30u08"

# (label, key, unit); the unit is only for display, everything is kept in seconds
STAGES = [("text encode", "enc", "s"), ("set-up before forward 1", "setup", "s")] + \
         [("forward %d" % k, "f%d" % k, "ms") for k in range(2, 7)] + \
         [("steady forward (mean 2..6)", "steady", "ms"), ("all six forwards (6 x steady)", "six", "s"),
          ("after the forwards", "after", "s"), ("audio decode", "audio", "s"), ("video decode", "vae", "s"),
          ("rest", "rest", "s"), ("whole clip", "call", "s")]
UNIT = {k: u for _, k, u in STAGES}


def num(x):
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def dget(d, *keys):
    for k in keys:
        if isinstance(d, dict):
            d = d.get(k)
        elif isinstance(d, (list, tuple)) and isinstance(k, int) and -len(d) <= k < len(d):
            d = d[k]
        else:
            return None
    return d


def sub(a, b):
    a, b = num(a), num(b)
    return None if a is None or b is None else a - b


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, nd=3, scale=1.0, sign=False):
    x = num(x)
    if x is None:
        return "n/a"
    return ("{:+.%df}" if sign else "{:.%df}").__mod__(nd).format(x * scale)


def disp(key, x, sign=False):
    """one stage value in its display unit: forwards in ms, the rest in s"""
    if UNIT.get(key) == "ms":
        return fmt(x, 1, 1000.0, sign)
    return fmt(x, 3, 1.0, sign)


def find_file(d, name):
    p = os.path.join(d, name)
    if os.path.isfile(p):
        return p
    hits = sorted(glob.glob(os.path.join(d, "*", name)))
    return hits[0] if hits else None


def read_jsonl(path):
    rows, bad = [], 0
    if not path:
        return rows, bad
    try:
        with open(path, errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if isinstance(r, dict):
                    rows.append(r)
                else:
                    bad += 1
    except OSError:
        pass
    return rows, bad


def clip_stages(r):
    m = r.get("marks") if isinstance(r.get("marks"), dict) else {}
    st = [num(x) for x in r["step_t"]] if isinstance(r.get("step_t"), list) else []
    st += [None] * (6 - len(st))
    call = num(r.get("call_s"))
    s = {"call": call, "enc": sub(m.get("encoder:end"), m.get("encoder:start"))}
    for k in range(2, 7):
        s["f%d" % k] = sub(st[k - 1], st[k - 2])
    fs = [s["f%d" % k] for k in range(2, 7)]
    steady = sum(fs) / 5 if all(v is not None for v in fs) else None
    s["steady"] = steady
    s["six"] = 6 * steady if steady is not None else None
    s["f1"] = steady                                   # forward 1 is counted as one steady forward (RULE)
    s["setup"] = sub(sub(st[0], m.get("encoder:end")), steady)
    s["raw1"] = sub(st[0], m.get("denoising:start"))
    s["after"] = sub(m.get("denoising:end"), st[5])
    s["audio"] = sub(m.get("audio:end"), m.get("audio:start"))
    s["vae"] = sub(m.get("vae:end"), m.get("vae:start"))
    parts = [s["enc"], s["setup"], s["six"], s["after"], s["audio"], s["vae"]]
    s["rest"] = call - sum(parts) if call is not None and all(p is not None for p in parts) else None
    s["export"] = num(r.get("export_s"))
    s["load1"] = num(dget(r, "host", "load1"))
    return s


def left_out_reason(r, lenient):
    if r.get("warm_up_clip"):
        return "warm-up clip"
    if r.get("first_clip_of_process"):
        return "first clip of the process"
    if not lenient:
        fs = r.get("frames_shape")
        frames = fs[0] if isinstance(fs, list) and fs else dget(r, "request", "num_frames")
        if frames != FRAMES:
            return "frames %s (want %d)" % (frames if frames is not None else "n/a", FRAMES)
    steps = len(r["step_t"]) if isinstance(r.get("step_t"), list) else None
    if steps != STEPS:
        return "step ends %s (want %d)" % (steps if steps is not None else "n/a", STEPS)
    for k, v in r.items():
        if "stop" in str(k).lower() and v:
            return "stop asked (%s)" % k
    if not lenient and not NAME_RE.search(str(r.get("clip", ""))):
        return "name is not a text clip"
    return None


def load_arms(jobs_dir):
    arms = {}
    for p in sorted(glob.glob(os.path.join(jobs_dir, "*", "arms.txt"))):
        try:
            lines = open(p, errors="replace").read().splitlines()
        except OSError:
            continue
        for ln in lines:
            t = ln.split()
            if len(t) < 2:
                continue
            kv = dict(x.split("=", 1) for x in t[2:] if "=" in x)
            kv["job"] = os.path.basename(os.path.dirname(p))
            arms[t[1]] = kv                      # the last line of a label wins
    return arms


def load_proc(arm, n, label, d, arms, lenient, flash_log, out):
    p = {"arm": arm, "n": n, "label": label, "dir": d, "timed": [], "left": [], "recs": [], "setups": [],
         "arms": arms.get(label), "flash_log": flash_log, "notes": [], "stopped": None}
    if not os.path.isdir(d):
        out.append("skip: %s %s n%d (%s): folder not found" % (arm, label, n, d))
        p["missing"] = True
        return p
    rp, sp = find_file(d, "results.jsonl"), find_file(d, "setup.jsonl")
    p["recs"], bad = read_jsonl(rp)
    p["setups"], _ = read_jsonl(sp)
    p["run_log"] = find_file(d, "run.log")
    if not rp:
        p["notes"].append("no results.jsonl")
    if bad:
        p["notes"].append("%d unreadable line(s) in results.jsonl" % bad)
    sf = find_file(d, "stopped")
    if sf:
        try:
            p["stopped"] = open(sf, errors="replace").read().strip()[:120] or "(empty)"
        except OSError:
            p["stopped"] = "(unreadable)"
    for r in p["recs"]:
        name = str(r.get("clip", "n/a"))
        why = left_out_reason(r, lenient)
        if why:
            p["left"].append((name, why))
        else:
            s = clip_stages(r)
            s["clip"] = name
            p["timed"].append(s)
    return p


def pmean(p, key):
    return mean([s.get(key) for s in p["timed"]])


def short(p, name):
    pre = p["label"] + "-"
    return name[len(pre):] if name.startswith(pre) else name


# ---- 1. per process ---------------------------------------------------------------------------------------------

def section_proc(p, out):
    if p.get("missing"):
        return
    loads = [s for s in p["setups"] if s.get("kind") == "load" or "load_s" in s]
    ls = ", ".join(fmt(s.get("load_s"), 3) for s in loads) or "n/a"
    sw = dget(loads[-1], "switches") if loads else None
    if isinstance(sw, dict):
        sw = " ".join("%s=%s" % (k, v) for k, v in sorted(sw.items()))
    elif sw is None:
        sw = "n/a"
    a = p["arms"] or {}
    out.append("[%s n%d] %s  (%s)" % (p["arm"].upper(), p["n"], p["label"], p["dir"]))
    out.append("  load_s: %s" % ls)
    out.append("  switches: %s" % (str(sw)[:700] or "n/a"))
    out.append("  clips: timed %d, left out %d%s" % (len(p["timed"]), len(p["left"]),
               "".join("\n    left out: %s: %s" % (short(p, c), w) for c, w in p["left"])))
    out.append("  load1: start %s, end %s (arms.txt%s)%s" % (
        a.get("load1_start", "n/a"), a.get("load1_end", "n/a"),
        (": rc %s passed %s, %s" % (a.get("rc", "n/a"), a.get("passed", "n/a"), a.get("job", "n/a"))) if a else ": no line for this label",
        "; setup host.load1 %s" % fmt(dget(loads[-1], "host", "load1"), 2) if loads else ""))
    if p["stopped"]:
        out.append("  stop flag file: %s" % p["stopped"])
    for nt in p["notes"]:
        out.append("  note: %s" % nt)


# ---- 2. per clip ------------------------------------------------------------------------------------------------

ROWCOLS = [("call", "call", 3), ("enc", "enc", 3), ("setup", "setup", 3), ("raw1", "raw1", 3), ("f1*", "f1", 1),
           ("f2", "f2", 1), ("f3", "f3", 1), ("f4", "f4", 1), ("f5", "f5", 1), ("f6", "f6", 1), ("after", "after", 3),
           ("audio", "audio", 3), ("video", "vae", 3), ("rest", "rest", 3), ("export", "export", 3), ("load1", "load1", 2)]


def section_rows(procs, out):
    out.append("2. PER CLIP (s; f1..f6 in ms; f1* = forward 1 counted as one steady forward; raw1 = step 1 end - denoise start;"
               " rest = call - (enc+setup+6 steady+after+audio+video); export is outside call)")
    for p in procs:
        if p.get("missing"):
            continue
        out.append("-- %s n%d %s: %d timed clip(s)" % (p["arm"].upper(), p["n"], p["label"], len(p["timed"])))
        if not p["timed"]:
            continue
        out.append("%-28s" % "clip" + "".join("%9s" % h for h, _, _ in ROWCOLS))
        for s in p["timed"]:
            cells = ""
            for _, k, nd in ROWCOLS:
                cells += "%9s" % fmt(s.get(k), nd, 1000.0 if nd == 1 and k.startswith("f") else 1.0)
            out.append("%-28s" % short(p, s["clip"])[:28] + cells)


# ---- 3./4. repetitions ------------------------------------------------------------------------------------------

def verdict(d, gap):
    d = num(d)
    if d is None:
        return "n/a"
    d = round(d, 6)
    ok = gap is not None and abs(gap) <= LOAD_GAP
    if d > THR:
        return "his faster" if ok else "level (load apart)"
    if d < -THR:
        return "ours faster" if ok else "level (load apart)"
    return "level"


def rep_info(n, po, ph):
    mo, mh = {k: pmean(po, k) for k in UNIT}, {k: pmean(ph, k) for k in UNIT}
    lo, lh = pmean(po, "load1"), pmean(ph, "load1")
    gap = None if lo is None or lh is None else lo - lh
    d = {k: sub(mo[k], mh[k]) for k in UNIT}
    counts = len(po["timed"]) >= MIN_TIMED and len(ph["timed"]) >= MIN_TIMED
    return {"n": n, "po": po, "ph": ph, "mo": mo, "mh": mh, "d": d, "lo": lo, "lh": lh, "gap": gap, "counts": counts}


def section_rep(R, out):
    po, ph = R["po"], R["ph"]
    out.append("REPETITION n%d: ours %s (%d timed) vs his %s (%d timed)  [%s]" % (
        R["n"], po["label"], len(po["timed"]), ph["label"], len(ph["timed"]),
        "counts" if R["counts"] else "does NOT count: needs %d timed clips of each tree" % MIN_TIMED))
    if R["counts"] and (len(po["timed"]) < MIN_TABLE or len(ph["timed"]) < MIN_TABLE):
        out.append("  note: fewer than %d timed clips a tree (the CLIPS paragraph asks for %d); the repetition rule needs %d"
                   % (MIN_TABLE, MIN_TABLE, MIN_TIMED))
    out.append("  mean load1 ours %s / his %s, gap %s (%s)" % (
        fmt(R["lo"], 2), fmt(R["lh"], 2), fmt(R["gap"], 2, sign=True),
        "within %g" % LOAD_GAP if R["gap"] is not None and abs(R["gap"]) <= LOAD_GAP else "NOT within %g or n/a" % LOAD_GAP))
    out.append("  %-31s %-4s %10s %10s %10s  %s" % ("stage", "unit", "ours mean", "his mean", "d=ours-his", "verdict candidate"))
    for label, k, u in STAGES:
        out.append("  %-31s %-4s %10s %10s %10s  %s" % (label, u, disp(k, R["mo"][k]), disp(k, R["mh"][k]),
                                                       disp(k, R["d"][k], True), verdict(R["d"][k], R["gap"])))
    for tag, m in (("O", R["mo"]), ("H", R["mh"])):
        parts = [("set-up", m["setup"]), ("6 x steady", m["six"]), ("encode", m["enc"]), ("after", m["after"]),
                 ("audio", m["audio"]), ("video", m["vae"]), ("rest", m["rest"])]
        if any(v is None for _, v in parts) or m["call"] is None:
            out.append("  reconcile %s: n/a (a stage or the whole clip is missing)" % tag)
            continue
        tot = sum(v for _, v in parts)
        out.append("  reconcile %s: %s = %s s; whole clip %s s; diff %s ms" % (
            tag, " + ".join("%s %s" % (nm, fmt(v, 3)) for nm, v in parts), fmt(tot, 3), fmt(m["call"], 3),
            fmt(round(tot - m["call"], 6) + 0.0, 3, 1000.0, True)))


def section_ruled(reps, out):
    cr = [R for R in reps if R["counts"]]
    out.append("4. RULED TABLE over the repetitions (his faster = d > %.2f s in every counting repetition and the loads within %g;"
               " ours faster = d < -%.2f s likewise; else level)" % (THR, LOAD_GAP, THR))
    out.append("counting repetitions: %s of %d" % (", ".join("n%d" % R["n"] for R in cr) or "none", len(reps)))
    for label, k, _ in STAGES:
        ds = ["n%d %s" % (R["n"], fmt(R["d"][k], 3, sign=True)) for R in cr]
        dtxt = "(%s s)" % ", ".join(ds) if ds else ""
        if len(cr) < 2:
            res = ("measured, not ruled %s" % dtxt).strip()
        elif any(num(R["d"][k]) is None for R in cr):
            res = "n/a (a repetition lacks this stage) %s" % dtxt
        else:
            dv = [round(R["d"][k], 6) for R in cr]
            loads_ok = all(R["gap"] is not None and abs(R["gap"]) <= LOAD_GAP for R in cr)
            mx = sum(dv) / len(dv)
            if loads_ok and all(x > THR for x in dv):
                res = "his faster by %s s %s" % (fmt(abs(mx), 3), dtxt)
            elif loads_ok and all(x < -THR for x in dv):
                res = "ours faster by %s s %s" % (fmt(abs(mx), 3), dtxt)
            else:
                res = "level %s%s" % (dtxt, "" if loads_ok else " (load apart in a repetition)")
        out.append("  %-31s %s" % (label, res))


# ---- 5. padded rows / block sizes -------------------------------------------------------------------------------

LOG_RE = re.compile(r"packed sequence|rows/device|bucket|padded|padding|seq_len|sequence length|block size|block_size|max_sequence_length", re.I)
LOG_NO = re.compile(r"BuildKernels|Padding out_channels|T1205|compiled|\bunpad", re.I)


def log_lines(path, cap=6):
    found = {}
    if not path:
        return found
    try:
        with open(path, errors="replace") as fh:
            for ln in fh:
                if LOG_RE.search(ln) and not LOG_NO.search(ln):
                    msg = ln.rstrip("\n")
                    if " - " in msg:
                        msg = msg.split(" - ", 1)[1]
                    msg = msg[:200]
                    if msg in found:
                        found[msg] += 1
                    elif len(found) < cap:
                        found[msg] = 1
    except OSError:
        pass
    return found


def section_pad(procs, out):
    out.append("5. PADDED ROWS / BLOCK SIZES per arm (from run.log, flash-*.log, and the records)")
    for p in procs:
        if p.get("missing"):
            continue
        items = []
        for path in dict.fromkeys([p.get("run_log"), p.get("flash_log") if p.get("flash_log") and os.path.isfile(p["flash_log"]) else None]):
            for msg, c in log_lines(path).items():
                items.append("log %s: %s (x%d)" % (os.path.basename(path), msg, c))
        bs = sorted({str(x) for r in p["recs"] for x in ([r.get("bucket")] + list(r["buckets_seen"] if isinstance(r.get("buckets_seen"), list) else [])) if x is not None})
        if bs:
            items.append("records bucket/buckets_seen: %s" % ", ".join(bs))
        loads = [s for s in p["setups"] if "load_s" in s]
        if loads:
            kv = ["%s=%s" % (k, loads[-1][k]) for k in ("max_sequence_length", "dynamic_length", "encoder_dynamic_length", "bucket_denoise") if k in loads[-1]]
            if kv:
                items.append("setup.jsonl: " + " ".join(kv))
        out.append("  %s n%d %s: %s" % (p["arm"].upper(), p["n"], p["label"], "not in the log" if not items else ""))
        for it in items:
            out.append("      " + it)


# ---- 6. references ----------------------------------------------------------------------------------------------

def section_refs(reps, out):
    out.append("6. REFERENCE")
    out.append("task 1474 on blx04 (ours / his): forwards 12.86 / 12.52, decode 1.29 / 3.54, encode 0.18 / 0.17, rest 0.14 / 0.47, clip 14.47 / 16.68 s")
    out.append("task 1652 base on yyz2-d30u08: call 13.935 s, steady forward 2049.8 ms, denoise 12.386 s, load1 3.9-4.4")
    for tag, key, who in (("ours", "po", "ours"), ("his", "ph", "his")):
        xs = [s["call"] for R in reps for s in R[key]["timed"] if s.get("call") is not None]
        m = mean(xs)
        if m is None:
            out.append("gap: %s mean whole clip n/a (no timed clips)" % who)
        elif tag == "ours":
            out.append("gap: ours mean whole clip %s s (%d clips) is %s s against the author's table %.2f s and %s s against the %.1f s target"
                       % (fmt(m), len(xs), fmt(m - AUTHOR_S, 3, sign=True), AUTHOR_S, fmt(m - TARGET_S, 3, sign=True), TARGET_S))
        else:
            out.append("gap: his mean whole clip on this box %s s (%d clips) is %s s against the author's table %.2f s"
                       % (fmt(m), len(xs), fmt(m - AUTHOR_S, 3, sign=True), AUTHOR_S))


# ---- 7. --first -------------------------------------------------------------------------------------------------

def first_line(pairs):
    for n in sorted(pairs):
        po, ph = pairs[n]
        if po.get("missing") or ph.get("missing"):
            continue
        R = rep_info(n, po, ph)
        cells = ["%s %s / %s" % (label.split(" (")[0].replace(" ", "_"), fmt(R["mo"][k], 3), fmt(R["mh"][k], 3))
                 for label, k, _ in [STAGES[-1]] + STAGES[:-1]]
        return "FIRST: n%d (ours / his, s) %s | clips counted %d / %d | mean load1 %s / %s" % (
            n, "; ".join(cells), len(po["timed"]), len(ph["timed"]), fmt(R["lo"], 2), fmt(R["lh"], 2))
    return "FIRST: n/a (no repetition with both arms)"


# ---- main -------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lane", default=DEFAULT_LANE)
    ap.add_argument("--pair", nargs=3, action="append", metavar=("N", "O_DIR", "H_DIR"), default=[])
    ap.add_argument("--out")
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--lenient", action="store_true", help="test only: skip the frame-count and clip-name filters")
    a = ap.parse_args()

    arms = load_arms(os.path.join(a.lane, "jobs"))
    spec = {}
    for n in (1, 2, 3, 4):
        o = os.path.join(a.lane, "out", "ss1672o%d" % n)
        h = os.path.join(a.lane, "out", "ss1672h%d" % n)
        fl = lambda x, n=n: os.path.join(a.lane, "jobs", "t1672-j%d" % n, "flash-%s.log" % x)
        spec[n] = [("ss1672o%d" % n, o, fl("o")), ("ss1672h%d" % n, h, fl("h"))]
    for n, o, h in a.pair:
        try:
            k = int(n)
        except ValueError:
            sys.exit("--pair N must be an integer")
        o, h = o.rstrip("/"), h.rstrip("/")
        spec[k] = [(os.path.basename(o), o, None), (os.path.basename(h), h, None)]

    skips, pairs = [], {}
    for n in sorted(spec):
        (lo, do, fo), (lh, dh, fh) = spec[n]
        pairs[n] = (load_proc("o", n, lo, do, arms, a.lenient, fo, skips), load_proc("h", n, lh, dh, arms, a.lenient, fh, skips))

    if a.first:
        text = first_line(pairs)
    else:
        procs = [p for n in sorted(pairs) for p in pairs[n]]
        reps = [rep_info(n, *pairs[n]) for n in sorted(pairs) if n != 1 and not pairs[n][0].get("missing") and not pairs[n][1].get("missing")]
        out = []
        out.append("TASK 1672 per-stage table (filters: %s)" % ("LENIENT, frame-count and name filters off" if a.lenient else
                   "rule: not warm-up, 243 frames, 6 step ends, no stop, text-clip name"))
        out.append("")
        out.append("1. PROCESSES")
        out.extend("  " + x for x in skips)
        for p in procs:
            section_proc(p, out)
        out.append("")
        section_rows(procs, out)
        out.append("")
        out.append("3. PER REPETITION (n1 = spare rows, not a repetition)")
        if not reps:
            out.append("  no repetition with both arms")
        for R in reps:
            section_rep(R, out)
            out.append("")
        section_ruled(reps, out)
        out.append("")
        section_pad(procs, out)
        out.append("")
        section_refs(reps, out)
        text = "\n".join(out)
    print(text)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
