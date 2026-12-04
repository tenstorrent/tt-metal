"""Shared helpers: task lists from the skill's tasks.json, pinned-flag writer, Wilson interval."""
import json
import math
import os
import platform
import sys
import time

TASKS_JSON = os.environ.get(
    "EVAL_TASKS_JSON",
    "/home/ubuntu/bringup/runs/qwen4-35b-a3b/kit/skills/evals/tasks.json",
)


def load_tasks():
    with open(TASKS_JSON) as f:
        return json.load(f)


def swe_ids(which):
    t = load_tasks()["swe"]
    if which == "short":
        return [x["id"] for x in t["short"]]
    if which == "smoke":
        return [t["short"][0]["id"]]
    if which == "hard":
        return [t["short"][1]["id"]]
    if which == "swe100":
        return [x["id"] for x in t["swe100"]]
    if which == "swe10":
        return [x["id"] for x in t["swe100"]][:10]
    raise ValueError(which)


def swe_image(iid):
    return "docker.io/swebench/sweb.eval.x86_64.%s:latest" % iid.replace("__", "_1776_").lower()


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def pin(path, flags, extra=None):
    d = {
        "argv": sys.argv,
        "flags": flags,
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": platform.node(),
        "python": sys.version.split()[0],
    }
    if extra:
        d.update(extra)
    with open(path, "w") as f:
        json.dump(d, f, indent=2, default=str)
