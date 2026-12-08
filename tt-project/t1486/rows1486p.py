#!/usr/bin/env python3
"""Task 1486: rows of our Flash port as served on yyz2-d35u08 (quiet-box lane), 10 s cells, 6 forwards.

Reads the fetched results of cells pt, pa, pe (results.jsonl of q86t, q86a, q86e) and prints ROWS-port.md:
per cell the median call of the 3 timed clips (the warm clip is left out), the stage split of the median
run with its residue, and the row beside the author's code on the same box (rows1486a.py) and his table.
These seconds are yyz2-d35u08's: never set beside blx04 rows.

usage: rows1486p.py <box/port dir> > ROWS-port.md
"""
import json, statistics, sys

D = sys.argv[1]
# cell: (folder, name, author's code on this box (median, forward), his table (dense), bucket line, clock line)
# clock lines: tt-project/t1500/post1500.py on the cell's telem file (telem-q86{t,a,e}.txt beside this file's output)
CELLS = [
    ("q86t", "from text", 14.70, 2.07, 13.54, "73,475 tokens padded to 76,800 (his 73,728)",
     "idle 1,350 on all 32; in forwards mean 1,197.2, slowest chips 21 (1,099.6), 25 (1,109.0), 9 (1,139.8)"),
    ("q86a", "first keyframe", 15.33, 2.15, 14.20, "75,666 padded to 76,800 (his 75,776)",
     "idle 1,350 on all 32; in forwards mean 1,189.8, slowest chips 21 (1,092.0), 25 (1,105.7), 9 (1,134.7)"),
    ("q86e", "first + last", 16.92, 2.24, 15.22, "77,690 padded to 82,688 (his 77,824)",
     "idle 1,350 on all 32; in forwards mean 1,211.1, slowest chips 21 (1,120.7), 25 (1,127.1), 9 (1,153.4)"),
]


def dur(m, k):
    return m[k + ":end"] - m[k + ":start"] if k + ":start" in m and k + ":end" in m else 0.0


def split(r):
    m, st = r["marks"], r["step_t"]
    gaps = [b - a for a, b in zip(st, st[1:])]
    fwd = sum(gaps) / len(gaps)
    p = {"forward": fwd, "n": len(st), "fmin": min(gaps), "fmax": max(gaps),
         "set-up": st[0] - m["denoising:start"] - fwd, "post": m["denoising:end"] - st[-1],
         "text": dur(m, "encoder"), "picture": dur(m, "vae_encode"), "decode": dur(m, "vae"), "audio": dur(m, "audio")}
    p["rest"] = r["call_s"] - (p["n"] * fwd + sum(p[k] for k in ("set-up", "post", "text", "picture", "decode", "audio")))
    return p


print("# Our Flash port as served, yyz2-d35u08, 10 s cells (243 frames, 1344x768, 6 forwards)\n")
print("Rows of yyz2-d35u08 only; never beside blx04 rows. Tree ddc859a8060c over build 74d30a3909cd, served switches")
print("(MINIMAX_H3_DYNAMIC_LENGTH=0, the tree's bucket ladder, no fit512, no table floor). 3 timed calls after 1 warm call.\n")
print("| cell | port median (min-max) s | author's code here | his table | port - his code | port - table | host load | job |")
print("|---|---|---|---|---|---|---|---|")
out = []
for d, name, acode, afwd, tab, bucket, clock in CELLS:
    rs = [json.loads(l) for l in open(f"{D}/{d}/results.jsonl")]
    rs = [r for r in rs if not r.get("warm_up_clip")]
    calls = sorted(r["call_s"] for r in rs)
    med = statistics.median(calls)
    r = min(rs, key=lambda r: abs(r["call_s"] - med))
    loads = [r_["host"]["load1"] for r_ in rs]
    print(f"| {name} | {med:.2f} ({calls[0]:.2f}-{calls[-1]:.2f}) | {acode:.2f} | {tab:.2f} | {med - acode:+.2f} | {med - tab:+.2f} "
          f"| {min(loads):.1f}-{max(loads):.1f} | {rs[0].get('job')} |")
    out.append((name, med, r, split(r), afwd, bucket, clock, [split(x)["forward"] for x in rs]))
print("\n## Stage split of each median run (reconcile: per-step x steps + stages = whole clip, residue named)\n")
for name, med, r, p, afwd, bucket, clock, fw in out:
    print(f"- {name} (seed {r['seed']}): {p['n']} x {p['forward']:.3f} + set-up {p['set-up']:.2f} + post {p['post']:.2f} + text {p['text']:.2f} "
          f"+ picture {p['picture']:.2f} + decode {p['decode']:.2f} + audio {p['audio']:.2f} + rest {p['rest']:.2f} = {r['call_s']:.2f} s. "
          f"Rest is the call's time outside the marks (latent preparation between text and the first forward, returns). "
          f"Forward over the 3 clips {min(fw):.3f}-{max(fw):.3f} s (his code here {afwd:.2f}); sequence {bucket}. "
          f"Export {r['export_s']:.2f} s is outside the call.")
    print(f"  Clock MHz, chip telemetry read only: {clock}; the 160 W power limit holds it on all 32 chips.")
name, med, r, p = out[2][:4]
print(f"\n## Gap\n\n10 s first + last against 8.0 s: port {med:.2f} s, +{med - 8.0:.2f} s (the author's code here 16.92 s, +8.92 s).")
