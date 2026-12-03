#!/usr/bin/env python3
"""sizing1185.py PROGRESS.jsonl [--since UNIX] [--pid N]: one JSON line, the sizing of task 1185's CPU pair from the LightX2V arm.

The stop condition of the task's spec, checked at the first forward (RULE-SIZE-LENGTH.txt, task 1185's lines):
the pair is "not runnable at this size" when the 12 forwards (4 + 8) and the two decodes would take over 12 hours of
wall time, or when the host's available memory would fall under 40 GB.
  projection = 12 x the first forward + 2 x DECODE_S + 2 x OVERHEAD_S
  DECODE_S    2500 s an arm: task 1124's 448x256, 124-frame reference spent about 876 s after its last forward on the
              two decodes and the export (ref-ex4-lx: call 6139.7 s); 1344x768 x 39 frames is 2.83 times its pixels.
  OVERHEAD_S  900 s an arm: the model load, the text and start-frame encodes.
verdict: "wait" (no forward yet), "go", "stop: time", "stop: memory". A first forward still running F1_CAP_S (4 h)
after the text stage of the run that started at --since is "stop: time" with a lower bound in place of the forward's
time: 12 of them are over 48 h. Without --since that bound is never judged (rows of a run before a reboot are old).
Run with the system python and -I: it reads only the progress rows (JSON) and /proc.
"""
import json
import sys
import time

LIMIT_S, DECODE_S, OVERHEAD_S, F1_CAP_S, FLOOR_GB = 43200, 2500, 900, 14400, 40
rows = []
try:
    with open(sys.argv[1]) as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
except OSError:
    pass
pid = int(sys.argv[sys.argv.index("--pid") + 1]) if "--pid" in sys.argv else 0
since = float(sys.argv[sys.argv.index("--since") + 1]) if "--since" in sys.argv else 0.0
fw = [r for r in rows if r.get("stage") == "forward"]
text = [r for r in rows if r.get("stage") == "text"]
out = {"forwards_done": len(fw), "limit_s": LIMIT_S, "decode_estimate_s_an_arm": DECODE_S,
       "overhead_estimate_s_an_arm": OVERHEAD_S, "floor_gb": FLOOR_GB, "read_unix": round(time.time(), 1)}


def live():
    got = {}
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith(("VmHWM", "VmRSS")):
                    got[line.split(":")[0]] = round(int(line.split()[1]) / 1048576, 1)
    except (OSError, ValueError):
        pass
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable"):
                    got["MemAvailable"] = round(int(line.split()[1]) / 1048576, 1)
    except (OSError, ValueError):
        pass
    return got


if fw:
    f1 = float(fw[0]["seconds"])
    mem = fw[0].get("memory_gb") or {}
    low = mem.get("MemAvailable_lowest")
    proj = 12 * f1 + 2 * DECODE_S + 2 * OVERHEAD_S
    out.update(forward_1_s=f1, forward_s=[r["seconds"] for r in fw], memory_gb_at_forward_1=mem,
               projection_s=round(proj), projection_h=round(proj / 3600, 2))
    out["verdict"] = ("stop: memory" if low is not None and low < FLOOR_GB
                      else "stop: time" if proj > LIMIT_S else "go")
elif text and since and time.time() - max(text[-1]["unix"], since) > F1_CAP_S:
    waited = round(time.time() - max(text[-1]["unix"], since))
    least = 12 * waited + 2 * DECODE_S + 2 * OVERHEAD_S
    out.update(verdict="stop: time", forward_1_s_at_least=waited, projection_s_at_least=least,
               projection_h_at_least=round(least / 3600, 2))
else:
    out["verdict"] = "wait"
    if text:
        out["since_text_stage_s"] = round(time.time() - text[-1]["unix"])
if pid:
    out["memory_gb_live"] = live()
print(json.dumps(out))
