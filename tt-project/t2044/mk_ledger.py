#!/usr/bin/env python3
"""Task 2044: print the ledger of device render calls of tasks 2011 and 2029 from their saved records.

Reads only: renders.jsonl (one row per pipeline call, written before the call returns its outcome), the arm folders'
results.jsonl (one row per clip), setup.jsonl (load and bindings rows) and the chain state files. Starts nothing.
"""
import datetime
import glob
import json
import os
import zoneinfo

DATA = "/home/smarton/fasth3/data"
PST = zoneinfo.ZoneInfo("America/Los_Angeles")
# stage -> (task, out folder, state file, broker job id as the chain state file records it)
STAGES = [("pilot", 2011, "t2011/out", "t2011/pilot.state"), ("held", 2011, "t2011/out", "t2011/held.state"),
          ("ne4", 2029, "t2029/out-ne4", "t2029/ne4.state"), ("key", 2029, "t2029/out-key", "t2029/key.state")]


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def job_of(state):
    job = end = None
    for line in open(os.path.join(DATA, state)):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 3 and p[1] == "job":
            job = p[2]
        if len(p) >= 5 and p[1] == "end":
            end = f"{p[3]} exit {p[4]}"
    return job or "no record", end or "no record"


def kind(stage, arm, nth):
    if stage == "pilot":
        return "render, pilot seed" + (" (dense reference)" if arm == "D" else "")
    if stage == "held":
        return "render, held seed" + (" (dense reference)" if arm == "D" else "")
    if stage == "ne4":
        if nth == 0:
            return "dense twin, fresh" if arm == "D" else "arm render"
        return f"repeat {nth} of " + ("the dense twin" if arm == "D" else "the arm")
    if arm == "D":
        return "dense twin, fresh"
    return "key validation: " + ("key set (arm K)" if arm == "K" else "key unset (control)")


def main():
    n = 0
    print("| # | task | broker job | box | start, PST 12-16 | arm:seed | what it was | cold | instrumented | wall s |"
          " outcome | clip row | frames sha256 (12) | driver sha256 (12) | tree head |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for stage, task, out, state in STAGES:
        job, _ = job_of(state)
        bind = [r for r in rows(os.path.join(DATA, out, "setup.jsonl"))
                if r.get("kind") == "bindings" and r.get("stage") == stage]
        drv = head = "no record"
        if bind:
            head = str(bind[-1].get("tree_head"))[:12]
            for name, sha in bind[-1].get("files", {}).items():
                if os.path.basename(name).startswith("drive20") and "1808" not in name:
                    drv = f"{os.path.basename(name)} {sha[:12]}"
        clips = {}
        for f in glob.glob(os.path.join(DATA, out, "*", "results.jsonl")):
            for r in rows(f):
                clips[(r.get("pid"), r.get("cold", {}).get("proc_call"))] = r
        seen = {}
        for r in rows(os.path.join(DATA, out, "renders.jsonl")):
            if r.get("stage") != stage:
                continue
            n += 1
            c = clips.get((r.get("pid"), r.get("proc_call")))
            nth = seen.get((r["arm"], r["seed"]), 0)
            seen[(r["arm"], r["seed"])] = nth + 1
            cold = "no record"
            inst = "no record"
            acc = "no record"
            sha = "no record"
            if c:
                cd = c.get("cold", {})
                cold = "; ".join(x for x in (
                    "first call of the process" if cd.get("first_call_of_process") else "",
                    f"first sparse forward of the process (forward {cd['first_sparse_forward_of_process']})"
                    if cd.get("first_sparse_forward_of_process") is not None else "") if x) or "no"
                inst = "yes (mask reads)" if c.get("instrumented") else "no"
                acc = "accepted" if c.get("accepted") else "rejected"
                sha = str(c.get("frames_sha"))[:12]
            t = datetime.datetime.fromtimestamp(r["t"], PST).strftime("%H:%M:%S")
            print(f"| {n} | {task} | {job} | blx04 | {t} | {r['arm']}:{r['seed']} | {kind(stage, r['arm'], nth)} | {cold} |"
                  f" {inst} | {r.get('wall_s')} | {r.get('outcome')}{'' if r.get('full') else ' (not full)'} | {acc} |"
                  f" {sha} | {drv} | {head} |")
    print()
    print(f"render calls on record: {n}")
    for stage, task, out, state in STAGES:
        job, end = job_of(state)
        loads = sum(1 for r in rows(os.path.join(DATA, out, "setup.jsonl"))
                    if r.get("kind") == "load" and r.get("stage") == stage)
        print(f"- task {task} stage {stage}: broker job {job}, {end}; pipeline loads in its process: {loads}")


if __name__ == "__main__":
    main()
