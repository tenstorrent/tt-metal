"""Shared helpers for the eval scripts (no ttnn)."""
import json, math, os, subprocess, sys, time
from pathlib import Path

ROOT = Path("/home/ttuser/bringup-nemochonk-claude")
TASKS_JSON = ROOT / "runs/nemochonk-claude/kit/skills/evals/tasks.json"
TASKS_COPY = Path(__file__).with_name("tasks.json")  # frozen copy, committed next to the scripts
DATA = ROOT / "evaldata"
MODEL_REV = "734979ee6f2e51b194a223139ce58b00f7a6dde2"

# Card setup: temperature=1.0 top_p=1.0 min_p=0.005, reasoning_effort set explicitly (low/high/max).
CARD_SAMPLING = dict(temperature=1.0, top_p=1.0, min_p=0.005)


def tasks():
    p = TASKS_COPY if TASKS_COPY.exists() else TASKS_JSON
    return json.load(open(p))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def fmt_score(k, n):
    lo, hi = wilson(k, n)
    return f"{100*k/max(n,1):.1f}% ({k}/{n}), 95% Wilson CI [{100*lo:.1f}, {100*hi:.1f}]"


def git_info():
    try:
        return subprocess.check_output(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
