#!/usr/bin/env python3
"""sizing1194.py DATA_DIR --start UNIX [--running cpu-lx|cpu-hf --arm-start UNIX]: one JSON line, the stop condition
of task 1194's CPU chain (task 1185's sizing1185.py, changed for this run).

What changed against sizing1185.py: LIMIT_S is 20 hours (72000 s; it was 12 h), counted from the start of task 1194's
chain (--start), and the projection is made again after every forward, for the whole chain, from what is on disk
(RULE-SIZE-LENGTH.txt, the lines task 1194 added):
  projected end = time gone since --start
                  + for each arm without DONE: its forwards left x the mean forward of that arm so far
                    (HyperFlow's taken as LightX2V's x HF_FACTOR until it has one of its own; a forward replayed from
                    disk counts as done), + DECODE_S for its decode and export, + OVERHEAD_S for its load if the arm
                    has not yet ended a forward in its present start
  The arm that runs now (--running, started at --arm-start) gets the time it has already spent in its present stage
  taken off that stage, never below zero: so a forward that runs longer than the mean raises the projection by its
  overrun, and a chain that stands still is stopped once the time gone alone passes the cap.
  DECODE_S    2500 s an arm, OVERHEAD_S 900 s an arm: sizing1185.py's estimates, unchanged.
  HF_FACTOR   1.22: task 1124's HyperFlow forwards took about 22% longer than its LightX2V forwards.
verdict: "go", "stop: time" (the projected end passes 20 h), "stop: memory" (a forward of this chain saw the host's
available memory under 40 GB; refrun1194.sh also ends an arm itself at that floor).
Run with the system python and -I: it reads only the progress rows (JSON), DONE files and /proc/meminfo.
"""
import json
import os
import sys
import time

LIMIT_S, DECODE_S, OVERHEAD_S, FLOOR_GB, HF_FACTOR = 72000, 2500, 900, 40, 1.22
ARMS = (("cpu-lx", 4), ("cpu-hf", 8))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


data = sys.argv[1]
start = float(arg("--start", 0))
running = arg("--running", "none")
arm_start = float(arg("--arm-start", 0) or 0)
now = time.time()


def rows(arm):
    got = []
    try:
        with open(os.path.join(data, arm, "progress.jsonl")) as fh:
            for line in fh:
                try:
                    got.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return got


def available_gb():
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable"):
                    return round(int(line.split()[1]) / 1048576, 1)
    except (OSError, ValueError):
        pass
    return None


out = {"limit_s": LIMIT_S, "decode_estimate_s_an_arm": DECODE_S, "overhead_estimate_s_an_arm": OVERHEAD_S,
       "floor_gb": FLOOR_GB, "hyperflow_factor": HF_FACTOR, "chain_start_unix": start, "read_unix": round(now, 1),
       "elapsed_s": round(now - start), "running": running, "arms": {}}
left_s = 0.0
lowest = None
lx_mean = None
for arm, n in ARMS:
    r = rows(arm)
    fw = {}
    for row in r:
        if row.get("stage") == "forward":
            fw[int(row["index"])] = row  # a forward computed again replaces its earlier row
            low = (row.get("memory_gb") or {}).get("MemAvailable_lowest")
            if low is not None and row.get("unix", 0) >= start:
                lowest = low if lowest is None else min(lowest, low)
    done = os.path.exists(os.path.join(data, arm, "DONE"))
    seconds = [float(fw[i]["seconds"]) for i in sorted(fw)]
    mean = sum(seconds) / len(seconds) if seconds else None
    if arm == "cpu-lx":
        lx_mean = mean
    estimate = mean if mean is not None else (lx_mean * HF_FACTOR if lx_mean is not None else None)
    info = {"forwards_done": len(fw), "forwards": n, "forward_s": seconds, "done": done,
            "forward_estimate_s": None if estimate is None else round(estimate, 1)}
    if done:
        info["left_s"] = 0
    elif estimate is None:
        info["left_s"] = None  # no forward of either arm on disk: nothing to project from
        left_s = None
    else:
        forwards_left = max(n - len(fw), 0)
        # the forwards this arm ended in its present start (replayed ones write no row)
        fresh = [row.get("unix", 0) for row in r if row.get("stage") == "forward" and row.get("unix", 0) >= arm_start
                 ] if arm == running and arm_start else []
        stages = []  # the stages still to do, in order
        load = not fresh
        if load:
            stages.append(OVERHEAD_S)
        stages += [estimate] * forwards_left + [DECODE_S]
        if arm == running and arm_start:
            if load and forwards_left:
                # no forward ended in this start: the load and the forward that follows are one stage here
                stages = [stages[0] + stages[1]] + stages[2:]
                spent = now - arm_start
            else:
                spent = now - (max(fresh) if fresh else arm_start)
            stages[0] = max(stages[0] - spent, 0.0)
            info["spent_in_present_stage_s"] = round(spent)
        info["left_s"] = round(sum(stages))
        if left_s is not None:
            left_s += sum(stages)
    out["arms"][arm] = info
out["memory_available_gb"] = available_gb()
out["memory_available_lowest_gb_in_a_forward"] = lowest
if left_s is None:
    out["verdict"] = "stop: time" if now - start > LIMIT_S else "go"
    out["projection_s"] = None
else:
    proj = (now - start) + left_s
    out.update(left_s=round(left_s), projection_s=round(proj), projection_h=round(proj / 3600, 2))
    out["verdict"] = ("stop: memory" if lowest is not None and lowest < FLOOR_GB
                      else "stop: time" if proj > LIMIT_S else "go")
print(json.dumps(out))
