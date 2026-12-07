#!/usr/bin/env python3
"""Task 1442: the clip records of this task's arms and of task 1422's S and O clips, one line per clip, in the
form harness/bin/fasth3_ab.py reads (wall_s, step_end_s, sections_s, kind, the decode profile as log lines).
Usage: ab1442.py > ab.jsonl ; fasth3_ab.py table ab.jsonl [--reconcile S <arm> forwards,set-up | fasth3-reconcile]"""
import json
import os
import sys

D = "/home/smarton/fasth3/data/t1442"
D22 = "/home/smarton/fasth3/data/t1422"
SRC = [("S", f"{D22}/out/srv/renders.jsonl"), ("O", f"{D22}/out/off/renders.jsonl"), ("L", f"{D}/out/L/renders.jsonl"),
       ("Lo", f"{D}/out/Lo/renders.jsonl"), ("H", f"{D}/out/H/renders.jsonl")]


def main():
    for arm, p in SRC:
        if not os.path.exists(p):
            continue
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "render_s" not in r or r.get("error") or not r.get("step_s") or not r.get("sections_s"):
                continue
            if "-ex4fl-10-%s-" % ("f8" if arm == "H" else "f4") not in r.get("name", ""):
                continue  # only the stream request of the still scene at the arm's own forwards
            ends, t = [], 0.0
            for s in r["step_s"]:
                t += s
                ends.append(round(t, 3))
            dp = r.get("decode_profile") or {}
            log = ["%s %.4f s (" % (k, dp[v]) for k, v in (("device (dispatch)", "device"), ("blend", "blend")) if v in dp]
            host = r.get("host") or {}
            rec = {"arm": arm, "seed": r.get("seed"), "job": r.get("job"), "name": r["name"], "wall_s": r["render_s"],
                   "kind": "warm" if r.get("warmup") else "timed", "step_end_s": ends, "sections_s": r["sections_s"], "log": log}
            for k, v in (("load1", "load1"), ("mem_avail_gb", "MemAvailable"), ("mem_free_gb", "MemFree")):
                if v in host:
                    rec[k] = round(host[v], 1)
            sys.stdout.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
