# SPDX-License-Identifier: Apache-2.0
"""Paths, pinned revisions and small helpers shared by the eval scripts. No ttnn, no torch."""

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

EVALS = Path(__file__).resolve().parent
ROOT = Path("/home/ttuser/bringup-hy41-opus56")
WORK = Path(os.environ.get("HY41_EVAL_WORK", ROOT / "work" / "evals"))
DATA = WORK / "data"  # dataset text and frozen task directories; never in git
RESULTS = WORK / "results"
HARBOR = WORK / "venv" / "bin" / "harbor"
PRO_OS = WORK / "ds" / "SWE-bench_Pro-os"  # official evaluator
TASKLISTS = EVALS / "tasklists.json"
DROPS = EVALS / "drops.json"

SEED = 20261225
REVISIONS = {
    "Idavidrein/gpqa": "83022cefff930aea54f654c0b282e74b9eeda5c6",
    "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "ScaleAI/SWE-bench_Pro": "2d52cb3df914a3fcf80c7f66738b3a88ae37fc50",
}
HARBOR_DATASETS = {"swe": "scale-ai/swe-bench-pro", "tb": "terminal-bench/terminal-bench-2-1"}
DATASET_DIRS = {
    "swe": WORK / "ds" / "swebenchpro-scale" / "swe-bench-pro",
    "tb": WORK / "ds" / "tb21" / "terminal-bench-2-1",
}


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut by an interrupted run; the item is redone
    return out


def dir_hash(path):
    """Content hash of a task directory (names and bytes)."""
    h = hashlib.sha256()
    for f in sorted(Path(path).rglob("*")):
        if f.is_file():
            h.update(str(f.relative_to(path)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def git_commit():
    def run(*a):
        return subprocess.run(["git", "-C", str(EVALS), *a], capture_output=True, text=True).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "evals_dirty": bool(run("status", "--porcelain", "--", "."))}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt_score(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n if n else 0:.1f}% (95% Wilson {100 * lo:.1f}-{100 * hi:.1f}%)"
