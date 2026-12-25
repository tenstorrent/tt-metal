# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Draw the eval task lists once, by a recorded seed, before any model run.

Stratified by the benchmark's own metadata (largest-remainder allocation):
  DeepSWE v1.1        by language (it publishes no difficulty)
  Terminal-Bench 2.1  by difficulty
  SWE-bench Pro V2    one task outside HARD-51 with a small one-file reference patch, one from HARD-51
Each stratum is a seeded shuffle; the tasks after the drawn ones are the reserve, in order. A task whose
reference solution fails on this host is dropped by adding it to `excluded` in tasks.json (with the reason) and
running this again: the next in its stratum's seeded order takes its place and nothing else moves.
"""
import json
import random
import re
import sys
import tomllib
from pathlib import Path

SEED = 20261225
HERE = Path(__file__).parent
OUT = HERE / "tasks.json"


def allocate(sizes: dict, n: int) -> dict:
    total = sum(sizes.values())
    exact = {k: n * v / total for k, v in sizes.items()}
    out = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: (out[k] - exact[k], k))[: n - sum(out.values())]:
        out[k] += 1
    return out


def draw(name: str, strata: dict, quota: dict, excluded: dict) -> dict:
    tasks, reserve = [], {}
    for level in sorted(strata):
        order = sorted(strata[level])
        random.Random(f"{SEED}/{name}/{level}").shuffle(order)
        usable = [t for t in order if t not in excluded]
        tasks += [{"id": t, "level": level} for t in usable[: quota[level]]]
        reserve[level] = usable[quota[level] : quota[level] + 5]
    random.Random(f"{SEED}/{name}/order").shuffle(tasks)
    return {"tasks": tasks, "reserve": reserve, "population": {k: len(v) for k, v in sorted(strata.items())}}


def by_toml(root: Path, field) -> dict:
    strata = {}
    for toml in root.glob("*/task.toml"):
        strata.setdefault(field(tomllib.loads(toml.read_text())), []).append(toml.parent.name)
    return strata


def main(src: Path) -> None:
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    excluded = old.get("excluded", {})

    deepswe = by_toml(src / "deep-swe/tasks", lambda t: t["metadata"]["language"])
    tb = by_toml(src / "terminal-bench-2-1/tasks", lambda t: t["metadata"]["difficulty"])

    pro_root = src / "SWE-bench_Pro-os/v2"
    hard = set((pro_root / "hard51_ids.txt").read_text().split())
    easy = []
    for patch in pro_root.glob("tasks/*/solution/gold_patch.diff"):
        text = patch.read_text(errors="replace")
        changed = len(re.findall(r"^[+-](?![+-]{2} )", text, re.M))
        if patch.parent.parent.name not in hard and text.count("diff --git ") == 1 and changed <= 30:
            easy.append(patch.parent.parent.name)
    pro = {"easy": easy, "hard": sorted(hard)}

    out = {
        "about": "Drawn by pick_tasks.py before any model run; do not edit by hand except `excluded`.",
        "seed": SEED,
        "excluded": excluded,
        "deepswe": {
            "source": "github.com/datacurve-ai/deep-swe @ 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea (v1.1)",
            "stratified_by": "language (the benchmark publishes no difficulty)",
            **draw("deepswe", deepswe, allocate({k: len(v) for k, v in deepswe.items()}, 20), excluded),
        },
        "terminal-bench": {
            "source": "github.com/harbor-framework/terminal-bench-2-1 @ 12b7565679ce5006230b820666353673a133db93",
            "stratified_by": "difficulty",
            **draw("terminal-bench", tb, allocate({k: len(v) for k, v in tb.items()}, 10), excluded),
        },
        "swe-bench-pro-short": {
            "source": "github.com/scaleapi/SWE-bench_Pro-os @ 66f92766bba642462d4bbe5479e83f91f9211862 (V2)",
            "stratified_by": "easy = not in HARD-51, reference patch in one file with at most 30 changed lines; "
            "hard = HARD-51",
            **draw("swe-bench-pro-short", pro, {"easy": 1, "hard": 1}, excluded),
        },
        "gpqa": {
            "source": "Idavidrein/gpqa gpqa_diamond.csv @ 83022cefff930aea54f654c0b282e74b9eeda5c6",
            "tasks": "all 198 rows",
        },
        "gpqa10": {
            "source": "the kit's evals/tasks.json (seed 20261202), rows of gpqa_diamond.csv",
            "rows": [91, 173, 169, 56, 90, 93, 96, 148, 139, 73],
        },
        "omniscience": {
            "source": "ArtificialAnalysis/AA-Omniscience-Public-v1.1 @ 1f9cbcec472000b28f9782205f1ef9498b45bd21",
            "tasks": "all 300 public questions",
        },
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    for name in ("deepswe", "terminal-bench", "swe-bench-pro-short"):
        print(name, out[name]["population"])
        for t in out[name]["tasks"]:
            print("   ", t["level"], t["id"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
