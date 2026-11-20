#!/usr/bin/env python3
"""t697: per-stage timings of served H3 requests from an ltx-host worker's broker log.

Read-only. Usage: parse_served.py <broker log> [weights-prefix, default h3-10eros]

A request is the span between two "PERF|render|generate_wall" lines. Inside it the pipeline
prints its config line (task, frames, steps), the denoise breakdown, the VAE decode profile
and then generate_wall. The "[worker] job N <weights>" line names the weights. The
"PERF|finalize|export" line that follows a request's generate_wall is that request's host
mp4 export (it runs while the next request renders).
"""
import re
import statistics as st
import sys
from collections import defaultdict

log = sys.argv[1]
want = sys.argv[2] if len(sys.argv) > 2 else "h3-10eros"

cfg_re = re.compile(r"_host_log:\d+ - (\w+) (\d+x\d+), (\d+) frames \(([\d.]+) s\), (\d+) latent frames, (\d+) audio latents, (\d+) steps")
job_re = re.compile(r"\[worker\] job (\d+) ([\w-]+):")
den_re = re.compile(r"denoise breakdown: preamble ([\d.]+)s \(rope ([\d.]+)s\) \| first step ([\d.]+)s \| steady ([\d.]+)s over (\d+) steps \((\d+) ms/step\)")
vae_re = re.compile(r"VAE decode profile: ([\d.]+) s over (\d+) waves")
part_re = re.compile(r"_report_profile:\d+ -\s+(device \(dispatch\)|readback_join|readback|upload|host_prep)\s+([\d.]+) s")
wall_re = re.compile(r"PERF\|render\|generate_wall=([\d.]+)s")
fin_re = re.compile(r"PERF\|finalize\|export=([\d.]+) .*total_to_done=([\d.]+)s.*sub_prep=([\d.]+) sub_venc=([\d.]+) sub_amux=([\d.]+)")
bucket_re = re.compile(r"packed sequence (\d+) -> bucket (\d+)")
enc_re = re.compile(r"encoding (\d+) presentation tokens")
ts_re = re.compile(r"^\[(\d\d):(\d\d):(\d\d)\]")


def secs(line):
    m = ts_re.match(line)
    return int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) if m else None


reqs = []
cur = {}
last_done = None
for line in open(log, errors="replace"):
    if "deprecated and will be removed" in line:
        continue
    m = cfg_re.search(line)
    if m:
        cur.update(task=m[1], res=m[2], frames=int(m[3]), steps=int(m[7]), t0=secs(line))
        continue
    m = job_re.search(line)
    if m:
        cur["job"], cur["weights"] = int(m[1]), m[2]
        continue
    m = bucket_re.search(line)
    if m:
        cur["rows"], cur["bucket"] = int(m[1]), int(m[2])
        continue
    m = den_re.search(line)
    if m:
        cur.update(preamble=float(m[1]), first=float(m[3]), steady=float(m[4]), nsteady=int(m[5]), ms_step=int(m[6]))
        cur["t_den"] = secs(line)
        continue
    m = vae_re.search(line)
    if m:
        cur["vae"] = float(m[1])
        continue
    m = part_re.search(line)
    if m:
        cur["vae_" + m[1].split()[0]] = float(m[2])
        continue
    m = wall_re.search(line)
    if m:
        cur["wall"] = float(m[1])
        if "task" in cur and "weights" in cur:
            reqs.append(cur)
            last_done = cur
        cur = {}
        continue
    m = fin_re.search(line)
    if m and last_done is not None and "export" not in last_done:
        last_done.update(export=float(m[1]), venc=float(m[4]), amux=float(m[5]), fprep=float(m[3]))

groups = defaultdict(list)
for r in reqs:
    if r["weights"].startswith(want):
        groups[(r["weights"], r["task"], r["res"], r["frames"], r["steps"])].append(r)


def col(rs, k):
    v = sorted(r[k] for r in rs if k in r)
    if not v:
        return "   -  "
    p90 = v[min(len(v) - 1, int(0.9 * len(v)))]
    return f"{st.median(v):6.2f}/{p90:<6.2f}"


keys = ["wall", "preamble", "first", "steady", "ms_step", "vae", "vae_device", "vae_readback_join", "export", "venc"]
print(f"log {log}\nrequests parsed {len(reqs)}; shown: weights starting {want}; cells are median/p90 seconds (ms_step in ms)")
print("weights task res frames steps n bucket | " + " | ".join(keys) + " | other=wall-denoise-vae (median)")
for g, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    other = [r["wall"] - r["preamble"] - r["first"] - r["steady"] - r["vae"] for r in rs if all(k in r for k in ("preamble", "vae"))]
    b = sorted({r.get("bucket") for r in rs if r.get("bucket")})
    print(" ".join(map(str, g)), len(rs), b, "|", " | ".join(col(rs, k) for k in keys), "|", f"{st.median(other):.2f}" if other else "-")
