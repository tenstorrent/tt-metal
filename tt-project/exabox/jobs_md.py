#!/usr/bin/env python3
"""Writes tt-project/exabox/JOBS.md from stdin: exabox's /data/smarton/fasth3/alloc.log, a '----' line, then
`TZ=UTC sacct -n -X -P -o JobID,JobName,NodeList,Partition,Start,End,State,ExitCode`. Called by submit.sh.
`jobs_md.py --moves`: the output of `fh-move.sh --auto` on stdin, one JSON line {text, severity, key} per move out."""
import json
import re
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

LA = ZoneInfo("America/Los_Angeles")


def local(ts):
    try:
        t = datetime.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).astimezone(LA)
    except ValueError:
        return "-"
    return t.strftime("%m-%d %H:%M:%S %Z")


text = sys.stdin.read()
if sys.argv[1:] == ["--moves"]:  # fh-move.sh --auto output -> one observation line per move, for the schedule
    for m in re.finditer(r"^(MOVED|REFUSED) job (\d+) .*$", text, re.M):
        print(json.dumps({"text": "exabox auto-move: " + m.group(0), "severity": "low",
                          "key": "exabox-automove-%s-%s" % (m.group(1).lower(), m.group(2))}))
    sys.exit(0)
alloc, _, sacct = text.partition("\n----\n") if "\n----\n" in text else (text.replace("----", ""), "", "")
jobs = {}
for line in alloc.splitlines():
    parts = line.split()
    if len(parts) < 3:
        continue
    kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
    if not kv.get("job"):  # a node record (a stage script's "stage node=... cleared"), not a job
        continue
    j = jobs.setdefault(kv["job"], {})
    if parts[1] == "submit":
        j.update(node=kv.get("node"), part=kv.get("part"), mode=kv.get("mode"), purpose=kv.get("purpose", "").replace("_", " "), submit=parts[0])
    elif parts[1] == "start":
        j.update(start=parts[0], node=kv.get("node", j.get("node")))
    elif parts[1] == "end":
        j.update(end=parts[0], rc=kv.get("rc"))
    elif parts[1] == "cancel":
        j.update(note="cancelled by us: " + kv.get("reason", "").replace("_", " "))
    elif parts[1] == "move":  # a pending job re-pointed to another of our nodes (scontrol update ReqNodeList)
        j.update(node=kv.get("to", j.get("node")), note="moved from %s while pending, by %s" % (kv.get("from", "?"), kv.get("by", "?")))
for line in sacct.splitlines():
    f = line.split("|")
    if len(f) < 8 or not f[1].startswith("smarton-fasth3"):
        continue
    j = jobs.setdefault(f[0], {})
    j.update(name=f[1], part=f[3], state=f[6].split()[0], sexit=f[7])
    if f[2] and not f[2].startswith("None"):
        j["node"] = f[2]
    if f[4][:1].isdigit():
        j["start"] = f[4]
    if f[5][:1].isdigit():
        j["end"] = f[5]
print("# FastH3's exabox jobs\n")
print("Written by `tt-project/exabox/submit.sh` from the cluster's records (`/data/smarton/fasth3/alloc.log` and `sacct`);")
print("do not edit by hand. Times are America/Los_Angeles. Every job is one whole node, taken by sbatch and ended by itself.\n")
print("The node: `--node auto` is the default and is right for every job whose files are under /data/smarton/fasth3/ (all of")
print("ours: every node mounts it). Name a node only to compare a number with an earlier job on that node. Our scoring")
print("jobs wait for our pending device jobs that ask for the same node (EXABOX.md, order among our own jobs).")
print("Since 2026-12-08 (task 1516) every job goes to partition bh_wan_machines, on one of its eight nodes")
print("bh-glx-120-b0{2,3,4,5}u{02,08}: the toolkit refuses any other partition or node with exit 75. Rows of other")
print("partitions below are from before that day; that lane is withdrawn.\n")
print("| job | node | partition | kind | start | end | state | purpose |")
print("|---|---|---|---|---|---|---|---|")
for jid in sorted(jobs, key=lambda x: (len(x), x)):
    j = jobs[jid]
    state = j.get("state") or ("ended" if "end" in j else "submitted")
    if j.get("rc") is not None:
        state += " rc=%s" % j["rc"]
    elif j.get("sexit"):
        state += " exit=%s" % j["sexit"]
    if j.get("note"):
        state += " (%s)" % j["note"]
    started = "start" in j
    print("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
        jid, j.get("node") or "-", j.get("part") or "-", j.get("mode") or "-",
        local(j["start"]) if started else "never started", local(j.get("end", "")) if started else "-", state, j.get("purpose") or j.get("name", "")))
if not jobs:
    print("| none yet | | | | | | | |")
