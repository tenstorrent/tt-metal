#!/usr/bin/env python3
"""feas1296.py: task 1296, steps 2 and 3. Sizes the three forms of the CPU reference from the one timing run at 158
frames (probe.json, text.json: two-head attention groups at 4 and 8 threads, the linear parts of one block, load and
conditioning) and from the decode time on record, writes FEASIBILITY.txt in the cpu folder and the form the cap allows
(36 h of wall, 220 GB) into decision.json. Exit 0: a form fits (last line `DECISION <form> <threads>`); 3: none fits;
4: the timing run cannot be used as it is (a model reads it). Never rewrites a decision. Sizes decide feasibility only:
they are not a speed result."""
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["TZ"] = "America/Los_Angeles"
time.tzset()
B = Path(os.environ.get("T1296_DATA", "/home/smarton/fasth3/data/t1296"))
C = Path(os.environ.get("T1296_CPU", "/home/smarton/fasth3/private/lx-ref-dark/cpu"))
O = B / "ref" / "ex4-158-s44"
DEC = B / "decision.json"
CAP_H, CAP_GB, HEADS, GROUP, BLOCKS = 36.0, 220.0, 56, 2, 50
LATENT = {158: 47, 124: 37}   # latent frames; 1008 video rows each at 1344x768
DECODE_S = 39.9 * 60 / 12     # the authors' tiled decode on record: 12 latent frames at 1344x768 in 39.9 min, 4 threads
EXPORT_S = 600.0              # frames, the two exports, the read
RUN_EXTRA_GB = 4.0            # the run's kept latents and the block checkpoint above the timing run's peak


def end(form, threads, why):
    print(why)
    print(f"DECISION {form} {threads}")
    sys.exit(3 if form == "none" else 0)


def guard(why):
    (B / "decision-guard.txt").write_text(time.strftime("%Y-%m-%d %H:%M PST ") + why + "\n")
    print("GUARD: " + why)
    sys.exit(4)


if DEC.exists():
    d = json.load(open(DEC))
    end(d["form"], d["threads"], "decision on record: " + d["why"])
try:
    p = json.load(open(O / "probe.json"))
    tx = json.load(open(O / "text.json"))
except Exception as error:
    guard(f"probe.json or text.json unreadable: {error}")
two = [c for c in p.get("chunks", []) if c["heads"] == GROUP]
chunk = {T: [c["seconds"] for c in two if c["threads"] == T] for T in (4, 8)}
linear = {}
for r in p.get("blocks", []):
    if r.get("pre_s") is not None:
        linear[r["threads"]] = r["pre_s"] + r["post_s"]
    elif r.get("block") == 2:
        linear[r["threads"]] = r["seconds"]
if len(chunk[4]) < 2 or 4 not in linear or not p.get("rows_sequence"):
    guard(f"the timing run is short: {len(chunk[4])} two-head groups at 4 threads, block splits at threads {sorted(linear)}, partial {p.get('partial')}")
noise = (p.get("start") or {}).get("start_noise_max_abs_diff")
if noise is None or noise > 0.05:
    guard(f"start noise against job 574's saved input: max abs difference {noise} (start.json)")
check = (p.get("selfcheck") or {}).get(f"heads_{GROUP}") or {}
if check.get("max_abs_diff", 1.0) > 1e-4:
    guard(f"attention by groups of {GROUP} heads against the whole call: {check}")

N = p["rows_sequence"]
N124 = N - 10 * 1008
s = N124 / N
over = tx["seconds"] + p.get("load_seconds", 0) + p.get("prepare_seconds", 0)
peak158 = max(c["hwm_gb"] for c in two) + RUN_EXTRA_GB
extra = max(c["hwm_gb"] - c["rss_before_gb"] for c in two)
base = min(c["rss_before_gb"] for c in two)
peak124 = base + extra * s * s + RUN_EXTRA_GB
text_peak = tx.get("hwm_gb", 0.0)
gb = {"a": max(peak158, peak124, text_peak), "b": max(peak158, text_peak), "c": max(peak158, text_peak)}
Ts = [T for T in (4, 8) if chunk[T] and T in linear]
size = {}
for T in Ts:
    g = statistics.median(chunk[T])
    row = {"group_s": g, "linear_s": linear[T]}
    for n, k in ((158, 1.0), (124, s)):
        block = linear[T] * k + (HEADS / GROUP) * g * k * k
        fwd = BLOCKS * block + 2 * p.get("pre_blocks_seconds", 0)
        row[n] = dict(block_s=block, forward_h=fwd / 3600, clip_h=(over + 4 * fwd + LATENT[n] * DECODE_S + EXPORT_S) / 3600)
    row["a"], row["b"] = row[158]["clip_h"] + row[124]["clip_h"], row[158]["clip_h"]
    row["c"] = over / 3600 + row[158]["forward_h"]
    size[T] = row

form, threads, why = "none", 0, "no form projects inside 36 h and 220 GB"
for f in "abc":
    fits = [T for T in Ts if size[T][f] <= CAP_H and gb[f] <= CAP_GB]
    if fits:
        threads = 8 if 8 in fits and (4 not in fits or size[8][f] <= 0.75 * size[4][f]) else 4
        form = f
        why = (f"form {f} at {threads} threads projects to {size[threads][f]:.1f} h and {gb[f]:.0f} GB (cap 36 h, 220 GB); "
               + ("4 threads does not fit this form" if 4 not in fits else "8 threads does not fit or was not timed" if 8 not in fits
                  else "8 threads saves a quarter of the wall or more" if threads == 8 else "8 threads saves under a quarter of the wall"))
        break

name = {"a": "(a) both lengths, 4 forwards each, with decode", "b": "(b) 158 frames only, 4 forwards, with decode",
        "c": "(c) forward 1 only at 158 frames, latent compare, no decode"}
t = [f"FEASIBILITY.txt  task 1296, written {time.strftime('%Y-%m-%d %H:%M PST')} by tt-project/t1296/feas1296.py from the one timing run",
     f"({O}/probe.json, text.json). Sizes decide feasibility only: they are not a speed result.",
     "",
     "Clip: base H3 (transformer_ref, fp32) + LightX2V reference adapter v1.0 768p at strength 1, 4 forwards, ex4 with two",
     f"reference pictures, 1344x768. Packed sequence at 158 frames: {N} rows ({N124} at 124 frames); 56 heads, 50 blocks.",
     f"Host: blx04, CPUs 16-23 at nice 19 through fasth3-cpu; load average at the timing run {p.get('load_start', ['?'])[0]:.0f} to {p.get('load_now', ['?'])[0]:.0f}.",
     "",
     "Measured at 158 frames:",
     f"  conditioning (text stage, own process)   {tx['seconds']:.0f} s, peak {text_peak:.0f} GB",
     f"  load of the other parts                  {p.get('load_seconds', 0):.0f} s, resident after load {(p.get('capped') or {}).get('rss_after_load_gb', base):.0f} GB",
     f"  pictures encoded, latents prepared       {p.get('prepare_seconds', 0):.0f} s",
     f"  torch's attention on all 56 heads at once: {json.dumps(p.get('unchunked'))[:160]}",
     f"    (its matrix alone is {(p.get('attention') or {}).get('full_matrix_gb', '?')} GB), so the run calls the same function on {GROUP} heads at a time",
     f"    and joins the results (self-check at a small size: {json.dumps(check)})",
     f"  one group of {GROUP} heads, seconds            4 threads {chunk[4]}; 8 threads {chunk[8]}",
     f"  peak memory in a group of {GROUP} heads        {peak158 - RUN_EXTRA_GB:.0f} GB (groups of 4 heads: {'not run, ' + str(len(p.get('skipped', []))) + ' skipped as over the room under the cap' if p.get('skipped') else 'see probe.json'})",
     f"  rest of one block (linear parts), seconds  " + "; ".join(f"{T} threads {linear[T]:.0f}" for T in sorted(linear)),
     "",
     "Projection: block = linear parts + 28 groups; forward = 50 blocks; clip = conditioning + load + 4 forwards + decode",
     f"({DECODE_S / 60:.1f} min per latent frame on record: {LATENT[158] * DECODE_S / 3600:.1f} h at 158 frames, {LATENT[124] * DECODE_S / 3600:.1f} h at 124) + export.",
     f"124 frames: attention x {s * s:.3f} (rows squared), linear parts x {s:.3f}.",
     ""]
for T in Ts:
    r = size[T]
    t += [f"At {T} threads: block {r[158]['block_s']:.0f} s, forward {r[158]['forward_h']:.2f} h at 158 frames ({r[124]['forward_h']:.2f} h at 124)"]
    t += [f"  {name[f]:<62}{r[f]:>6.1f} h {gb[f]:>5.0f} GB   {'fits' if r[f] <= CAP_H and gb[f] <= CAP_GB else 'over the cap'}" for f in "abc"]
t += ["", f"Cap: 36 h of wall and 220 GB. Decision: {why}.",
      "Form c is contained in forms a and b: its latent row is written when forward 1 of the 158-frame clip ends.",
      "Guards in the run: the chain stops at 36 h after its start; the process cannot map more than the cap; in form a the",
      "124-frame clip starts only if, at the 158-frame clip's real pace, it still ends inside 36 h (ratio below).", ""]
if Ts:
    T = threads or Ts[0]
    t.append(f"ratio_124_to_158 {size[T][124]['clip_h'] / size[T][158]['clip_h']:.3f}")
C.mkdir(parents=True, exist_ok=True)
(C / "FEASIBILITY.txt").write_text("\n".join(t) + "\n")
DEC.write_text(json.dumps(dict(form=form, threads=threads, why=why, gb=gb, written=time.strftime("%Y-%m-%d %H:%M PST"),
                               hours={str(T): {f: round(size[T][f], 2) for f in "abc"} for T in Ts}), indent=1) + "\n")
end(form, threads, why)
