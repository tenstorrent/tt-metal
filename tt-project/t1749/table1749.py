#!/usr/bin/env python3
"""Task 1749: the voice overhead table from the chain's results.jsonl files (logs only, no device).
usage: table1749.py [out folder]   (default /home/smarton/fasth3/data/t1749/out)
Rows per recipe and tree: a = plain first+last (fl process), b = reference route without sound, c = with sound,
a soundtrack this process has not seen, d = the same soundtrack again. Seconds are the whole-clip wall time of the
generate call (total_s). The cut4 and off arms have no fl process: their a is the tip's."""
import json, re, sys, os

OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1749/out"
TREES = [("tip", "tip b81e9c0ca24f (encoder kept)"), ("srv", "served 54bc1bd94258"),
         ("off", "stand-in for the served tree (tip, encoder not kept)"), ("cut4", "cut-4 head 51525eaa9edc (warm-up at load)")]
SECS = ("encoder", "vae_encode", "denoising", "audio", "vae")

def clips(path):
    try:
        rows = [json.loads(l) for l in open(path) if l.strip()]
    except OSError:
        return None
    return [r for r in rows if r.get("event") is None and "total_s" in r and not r.get("warm_up")]

def mean(v):
    return sum(v) / len(v) if v else float("nan")

def cell(rs):
    return " ".join("%6.2f" % r["total_s"] for r in rs) + (" " * 7 * (3 - len(rs)))

def split(rs):  # mean seconds: per-step sum, set-up (denoising minus steps), each other stage, what no stage holds
    o = {"steps": mean([sum(r.get("steps_s") or []) for r in rs])}
    for k in SECS:
        o[k] = mean([(r.get("sections") or {}).get(k, 0) for r in rs])
    o["setup"] = o["denoising"] - o["steps"]
    o["rest"] = mean([r["total_s"] for r in rs]) - sum(o[k] for k in SECS)
    return o

for m, title in (("lx", "LightX2V (4 forwards)"), ("eros", "ErosMax v1t (6 forwards)")):
    print("\n%s, 10 s 1344x768, seconds a clip (whole generate call), seeds 42 43 44" % title)
    print("%-52s %-3s %-20s %6s %8s %9s  %s" % ("tree", "row", "s42    s43    s44", "mean", "minus a", "load 1min", "notes"))
    tip_a = None
    for arm, label in TREES:
        ref = clips("%s/%s-%s-ref/results.jsonl" % (OUT, m, arm)); fl = clips("%s/%s-%s-fl/results.jsonl" % (OUT, m, arm))
        if ref is None and fl is None:
            continue
        a = sorted([r for r in (fl or []) if re.match(r"fl-s\d+$", r.get("name", ""))], key=lambda r: r["seed"])
        if arm == "tip":
            tip_a = a
        borrowed = not a and tip_a
        a = a or tip_a or []
        b, c, d = [], [], []
        for seed in (42, 43, 44):
            rs = [r for r in (ref or []) if r.get("seed") == seed]
            b += [r for r in rs if re.match(r"n?anc-", r.get("name", ""))][:1]
            snd = [r for r in rs if re.match(r"n?v[abw]-", r.get("name", ""))]
            c += snd[:1]; d += snd[1:2]
        ma = mean([r["total_s"] for r in a])
        for key, rs in (("a", a), ("b", b), ("c", c), ("d", d)):
            if not rs:
                print("%-52s %-3s (no clips yet)" % (label, key)); continue
            mm = mean([r["total_s"] for r in rs]); notes = []
            miss = [r["name"] for r in rs if re.search(r":[1-9]", str(r.get("program_cache_misses") or ""))]
            if miss: notes.append("first-use compiles in " + ",".join(miss))
            if len(rs) < 3: notes.append("%d of 3 seeds" % len(rs))
            if key == "a" and borrowed: notes.append("a is the tip's")
            al = [((r.get("timers") or {}).get("_load_resident:MiniMaxH3AudioEncoder") or {}).get("s") for r in rs]
            if key in "cd" and any(x for x in al): notes.append("encoder load " + "/".join("%.2f" % (x or 0) for x in al))
            ld = "%.0f-%.0f" % (min(r.get("load1_start") or 0 for r in rs), max(r.get("load1_start") or 0 for r in rs))
            print("%-52s %-3s %s %6.2f %8s %9s  %s" % (label, key, cell(rs), mm, "" if key == "a" else "%+.2f" % (mm - ma), ld, "; ".join(notes)))
            s = split(rs)
            print("%-52s     split: steps %.2f (%d x %.3f) + set-up %.2f + text %.2f + picture/sound encode %.2f + audio %.2f + decode %.2f + rest %.2f" % (
                "", s["steps"], len(rs[0].get("steps_s") or []), s["steps"] / max(1, len(rs[0].get("steps_s") or [])), s["setup"], s["encoder"], s["vae_encode"], s["audio"], s["vae"], s["rest"]))
        if a and c and d:
            mc, md = mean([r["total_s"] for r in c]), mean([r["total_s"] for r in d])
            print("%-52s gap: same voice again minus a %+.2f s (%s 0.5); new voice minus same voice %+.2f s (%s 1.0)" % (
                label, md - ma, "holds" if md - ma <= 0.5 else "misses", mc - md, "holds" if mc - md <= 1.0 else "misses"))
