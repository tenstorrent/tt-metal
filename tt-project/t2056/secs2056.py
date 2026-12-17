#!/usr/bin/env python3
"""Task 2056: the seconds rows of one model from its rows.jsonl (drive2056.py's rows; no clip is opened). Markdown out.

    python secs2056.py <flash|lx|hf> [rows.jsonl]     default /home/smarton/fasth3/data/t2056/out/<model>/rows.jsonl

Only timed clips count (a clip that ran again counts once, its last row); the warm clips are listed apart.
decode       sections_s.vae (the decode section), its device part (decode_device_s) and the host joining
             (decode_join_s) apart
clip         wall_s, the pipeline call
per forward  (last step end - first step end) / (forwards - 1); set-up = first step end minus one such forward
             (what the first forward costs above a steady one, the denoise preamble in it)
encodes      sections_s.encoder (prompt), sections_s.vae_encode (picture / keyframe); any other section under its
             own name (a reference encode has no section of its own in these rows: it sits where the pipeline runs it)
saving       srv minus ov32, at the decode stage (mean and same seed); the whole clip beside it with both arms' encodes
reconcile    forwards x per forward + set-up + rest of the denoise section + prompt + picture + sound + decode
             + other sections + residue = clip; residue = clip minus all sections (outside every section)."""
import json
import statistics as st
import sys
from pathlib import Path

import lib2056 as L

if len(sys.argv) < 2 or sys.argv[1] not in L.MODELS:
    sys.exit("usage: secs2056.py <flash|lx|hf> [rows.jsonl]")
MODEL = sys.argv[1]
SRC = Path(sys.argv[2]) if len(sys.argv) > 2 else L.out_dir(MODEL) / "rows.jsonl"
if not SRC.exists():
    sys.exit("secs2056.py: no rows file %s" % SRC)
rows = [json.loads(l) for l in open(SRC) if l.strip()]
clips = [r for r in rows if r.get("row") == "clip"]
timed = {}
for r in clips:
    if r.get("kind") == "timed":
        timed[(r["arm"], r["seed"])] = r
KNOWN = ("encoder", "vae_encode", "denoising", "audio", "vae")


def split(r):
    s, e, n = r.get("sections_s") or {}, r.get("step_end_s") or [], r.get("forwards") or 0
    per = (e[-1] - e[0]) / (n - 1) if n > 1 and len(e) == n else None
    other = {k: v for k, v in s.items() if k not in KNOWN}
    d = {
        "clip": r.get("wall_s"),
        "decode": s.get("vae"),
        "device": r.get("decode_device_s"),
        "join": r.get("decode_join_s"),
        "per": per,
        "setup": e[0] - per if per is not None else None,
        "tail": s["denoising"] - e[-1] if e and "denoising" in s else None,
        "denoise": s.get("denoising"),
        "prompt": s.get("encoder"),
        "picture": s.get("vae_encode"),
        "sound": s.get("audio"),
        "other": sum(other.values()),
        "other_names": sorted(other),
        "forwards": n,
    }
    d["residue"] = r["wall_s"] - sum(s.values()) if s and r.get("wall_s") is not None else None
    return d


def f(v, n=3):
    return "-" if v is None else "%.*f" % (n, v)


def col(arm, key):
    return [split(timed[(arm, s)])[key] for s in L.SEEDS if (arm, s) in timed and split(timed[(arm, s)])[key] is not None]


def mean(v):
    return st.mean(v) if v else None


def cell(arm, key):
    v = col(arm, key)
    return "%s (%s)" % (f(mean(v)), " / ".join(f(x) for x in v)) if v else "-"


seeds = [s for s in L.SEEDS if all((a, s) in timed for a in L.ARMS)]
print("# Task 2056 seconds: %s, decode tile overlap 64 (`srv`) against 32 (`ov32`)" % MODEL)
print()
print("Rows: %s. Timed clips: %s. Seconds; a cell is mean (seed %s)." % (
    SRC, ", ".join("%s s%s" % k for k in timed) or "none", " / ".join(str(s) for s in L.SEEDS if any((a, s) in timed for a in L.ARMS))))
for r in rows:
    if r.get("row") in ("cut", "failed", "complete"):
        print("Job row `%s` at %s%s." % (r["row"], r.get("at"), ": " + str(r.get("error") or r.get("at_clip")) if r["row"] != "complete" else ""))
print()
if not timed:
    print("No timed clip in the rows: nothing to report.")
    sys.exit(1)
print("| row | srv (overlap 64) | ov32 (overlap 32) |")
print("|---|---|---|")
for name, key in (
    ("decode section", "decode"),
    ("decode: device part", "device"),
    ("decode: host joining", "join"),
    ("clip (pipeline call)", "clip"),
    ("per forward", "per"),
    ("set-up (first forward above a steady one)", "setup"),
    ("denoise section", "denoise"),
    ("rest of the denoise section after the last forward", "tail"),
    ("prompt encode (encoder)", "prompt"),
    ("picture / keyframe encode (vae_encode)", "picture"),
    ("sound decode (audio)", "sound"),
    ("other sections", "other"),
    ("residue (outside every section)", "residue"),
):
    print("| %s | %s | %s |" % (name, cell("srv", key), cell("ov32", key)))
names = sorted({n for k in timed for n in split(timed[k])["other_names"]})
print("| other sections' names | %s | |" % (", ".join(names) or "none: no reference encode section in the rows"))
for name, get in (
    ("forwards", lambda r: r.get("forwards")),
    ("overlap on the VAE", lambda r: (r.get("vae_seen") or {}).get("tile_overlap")),
    ("program cache misses", lambda r: sum((r.get("misses") or {}).values())),
    ("kept encodes forgotten before the clip", lambda r: len(r.get("forgot") or [])),
    ("'encode reused' log lines", lambda r: sum("encode reused" in l for l in r.get("log") or [])),
    ("host load (1 min) before > after", lambda r: "%s > %s" % ((r.get("before") or {}).get("load1", "-"), r.get("load1", "-"))),
    ("free memory GB (free; available)", lambda r: "%s; %s" % (r.get("mem_free_gb", "-"), r.get("mem_avail_gb", "-"))),
    ("AICLK (min-max)", lambda r: "-".join(map(str, r.get("aiclk") or [])) or "-"),
):
    print("| %s | %s | %s |" % (name, *(" / ".join(str(get(timed[(a, s)])) for s in L.SEEDS if (a, s) in timed) or "-" for a in L.ARMS)))
print()
print("## Saving, srv minus ov32")
print()
if seeds:
    for name, key in (("decode section", "decode"), ("decode: device part", "device"), ("decode: host joining", "join"), ("clip", "clip")):
        a, b = col("srv", key), col("ov32", key)
        if not (a and b):
            print("- %s: not read" % name)
            continue
        same = [(s, split(timed[("srv", s)])[key], split(timed[("ov32", s)])[key]) for s in seeds]
        same = [(s, x - y) for s, x, y in same if x is not None and y is not None]
        print("- %s: %+.3f s (srv %.3f, n %d; ov32 %.3f, n %d); same seed: %s" % (
            name, mean(a) - mean(b), mean(a), len(a), mean(b), len(b), ", ".join("s%s %+.3f" % x for x in same)))
    enc = lambda arm: "prompt %s + picture %s" % (f(mean(col(arm, "prompt"))), f(mean(col(arm, "picture"))))
    print("- encodes beside the clip saving: srv %s; ov32 %s. The key touches the decode only: judge the saving by the decode section." % (enc("srv"), enc("ov32")))
else:
    print("- not read: no seed with both arms timed")
print()
print("## Reconcile (mean of the timed clips)")
print()
for arm in L.ARMS:
    ks = [k for k in timed if k[0] == arm]
    if not ks:
        print("- %s: no timed clip" % arm)
        continue
    m = {k: mean(col(arm, k)) for k in ("per", "setup", "tail", "prompt", "picture", "sound", "decode", "other", "residue", "clip")}
    n = timed[ks[0]]["forwards"]
    if m["per"] is None:
        print("- %s: step ends not in the rows: no per-forward split" % arm)
        continue
    total = n * m["per"] + sum(m[k] or 0.0 for k in ("setup", "tail", "prompt", "picture", "sound", "decode", "other", "residue"))
    print(
        "- %s: %d forwards x %.3f = %.3f + set-up %.3f + rest of denoise %.3f + prompt %.3f + picture %.3f + sound %.3f + decode %.3f"
        " + other sections %.3f + residue %.3f = %.3f s; clip %.3f s (difference %+.3f). Residue: the pipeline call outside every section."
        % (arm, n, m["per"], n * m["per"], m["setup"], m["tail"], m["prompt"] or 0, m["picture"] or 0, m["sound"] or 0, m["decode"] or 0,
           m["other"], m["residue"], total, m["clip"], total - m["clip"]))
print()
print("## Gap to 8.0 s")
print()
for arm in L.ARMS:
    v = col(arm, "clip")
    if v:
        print("- %s: clip %.3f s, %+.3f s against 8.0 s" % (arm, mean(v), mean(v) - 8.0))
print()
print("## Every clip, in the job's order")
print()
print("| clip | kind | overlap | clip s | decode s | device | join | forwards | misses | load1 before > after | mem avail GB | AICLK | at |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in clips:
    d = split(r)
    print("| %s s%s r%s | %s | %s | %s | %s | %s | %s | %s | %s | %s > %s | %s | %s | %s |" % (
        r["arm"], r["seed"], r.get("round", 0), r.get("kind"), (r.get("vae_seen") or {}).get("tile_overlap"), f(d["clip"]), f(d["decode"]),
        f(d["device"]), f(d["join"]), d["forwards"], sum((r.get("misses") or {}).values()), (r.get("before") or {}).get("load1", "-"),
        r.get("load1", "-"), r.get("mem_avail_gb", "-"), "-".join(map(str, r.get("aiclk") or [])) or "-", r.get("at")))
for r in rows:
    if r.get("row") == "load":
        print()
        print("Load row: model load %s s, load1 %s, mem available %s GB, AICLK %s, %s s left to the deadline at %s." % (
            r.get("load_s"), r.get("load1"), r.get("mem_avail_gb"), "-".join(map(str, r.get("aiclk") or [])) or "-", r.get("left_s"), r.get("at")))
