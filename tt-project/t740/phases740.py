"""Per-request host phase times of MiniMax H3 requests in ltx-server worker logs (broker job logs).

    phases740.py <log>...               table per (weights, task, frames) of warm requests
    phases740.py --count fl2va <log>... only the number of warm requests of that task
    phases740.py --tsv <log>...         one line per warm request: log, start, weights, task, frames, tokens->packed, preamble

tokens->packed is the time from "encoding N presentation tokens" to "packed sequence": the encoder and
keyframe/reference VAE encode stage. preamble is the pipeline's own "denoise breakdown" figure.
Warm leaves out a request that builds the vision tower and the first request after a PERF|switch line.
"""
import datetime
import re
import statistics as st
import sys

STAMP = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) \|")
START = re.compile(r"_host_log:\d+ - (\w+va) \d+x\d+, (\d+) frames")
JOB = re.compile(r"\[worker\] job \d+ (\S+):")


def stamp(line):
    m = STAMP.search(line)
    return datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f") if m else None


def rows(path):
    cur, switched, weights = None, False, "?"
    for line in open(path, errors="replace"):
        if "deprecated and will be removed" in line:
            continue
        if "PERF|switch|" in line:
            switched = True
        m = JOB.search(line)
        if m:
            weights = m.group(1)
        m = START.search(line)
        if m:
            cur = {"weights": weights, "task": m.group(1), "frames": int(m.group(2)), "cold": switched}
        elif cur is None:
            continue
        elif "presentation tokens" in line:
            cur["tok"] = stamp(line)
        elif "vision tower" in line:
            cur["cold"] = True
        elif "packed sequence" in line:
            cur["packed"] = stamp(line)
        elif "denoise breakdown" in line:
            m = re.search(r"preamble ([\d.]+)s", line)
            if m and cur.get("tok") and cur.get("packed"):
                cur["tp"] = (cur["packed"] - cur["tok"]).total_seconds()
                cur["pre"] = float(m.group(1))
                yield cur
            cur, switched = None, False


args = sys.argv[1:]
count = args[1] if args[:1] == ["--count"] else None
tsv = args[:1] == ["--tsv"]
files = args[2:] if count else args[1:] if tsv else args
warm = [dict(r, log=f.rsplit("/", 1)[-1]) for f in files for r in rows(f) if not r["cold"]]
if tsv:
    for r in warm:
        print(r["log"], r["tok"], r["weights"], r["task"], r["frames"], f"{r['tp']:.2f}", r["pre"], sep="\t")
    sys.exit(0)
if count:
    print(sum(r["task"] == count for r in warm))
    sys.exit(0)
print(f"{len(files)} log(s), {len(warm)} warm requests")
print("| weights | task | frames | n | tokens->packed median | p90 | max | under 1.0 s | preamble median | max |")
print("|---|---|---|---|---|---|---|---|---|---|")
for key in sorted({(r["weights"], r["task"], r["frames"]) for r in warm}):
    tp = sorted(r["tp"] for r in warm if (r["weights"], r["task"], r["frames"]) == key)
    pre = sorted(r["pre"] for r in warm if (r["weights"], r["task"], r["frames"]) == key)
    print(
        f"| {key[0]} | {key[1]} | {key[2]} | {len(tp)} | {st.median(tp):.2f} s | {tp[int(len(tp) * 0.9)]:.2f} | {tp[-1]:.2f} "
        f"| {sum(x < 1.0 for x in tp)} | {st.median(pre):.1f} s | {pre[-1]:.1f} |"
    )
