#!/usr/bin/env python3
"""landline1862.py: read-only probe for task 1862's wait: does `ttp push` read a landing step in the task's spec?

Exit 0: yes (settinghold.lands, the function push._told_to_land ends in). Exit 1: not yet. 2: the record could not
be read. One line either way."""
import json
import subprocess
import sys

ROOT = "/home/smarton/fasth3/tt-metal"
TTP = f"{ROOT}/tt-project/harness/bin/ttp"
WAIT = "t1862: the spec has no landing line that ttp push reads yet"


def out(*cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=40).stdout


try:
    task = json.loads(out(TTP, "task", "FastH3", "show", "1862", "--json"))
    task = task[0] if isinstance(task, list) else task.get("task", task)
    branch = json.loads(out(TTP, "config", "FastH3", "delivery.push_branch"))
    sys.path.insert(0, f"{ROOT}/tt-project/harness/runtime")
    from ttp import settinghold

    reads = settinghold.lands(
        {"kind": task.get("kind"), "title": task.get("title"), "spec": task.get("spec")}, str(branch)
    )
except Exception as e:  # an unreadable record is a broken probe (exit 2 wakes the task), never a silent "not yet"
    print(f"t1862: the landing-line probe could not read the task record: {type(e).__name__}")
    sys.exit(2)
print("t1862: the spec has a landing line that ttp push reads" if reads else WAIT)
sys.exit(0 if reads else 1)
