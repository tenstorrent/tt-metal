# SPDX-License-Identifier: Apache-2.0
"""Recreate pre-eval selection using Python 3.12, with no model or grading inputs."""

import json
import os
import random
import sys
from pathlib import Path

import pyarrow.parquet as parquet

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("CASCADE_EVAL_DIR", "/tmp/cascade-20261226-evals/work"))
SEED = 20261226
SWE_REF = "66f92766bba642462d4bbe5479e83f91f9211862"
TB_REF = "7131e4375048a0e408a8fb404b5f499d726b695b"
TAU_REF = "fc0055dc4e0a316c3f83133267fbd6faaa770992"
DATA_REF = "2d52cb3df914a3fcf80c7f66738b3a88ae37fc50"


def draw(name, ids, size):
    ordered = sorted(ids)
    assert len(ordered) == len(set(ordered))
    return random.Random(f"{name}:{SEED}").sample(ordered, size)


def freeze(kit_path):
    kit = json.loads(kit_path.read_text())
    gpqa = kit["gpqa"]
    # Pro V1 lacks a difficulty label. Use patch size only to pick one
    # compact and one extensive smoke task outside the uniform gated sample.
    rows = parquet.read_table(WORK / "swe_v1.parquet", columns=["instance_id", "patch"]).to_pylist()
    lines = {r["instance_id"]: len(r["patch"].splitlines()) for r in rows}
    assert len(lines) == len(rows) == 731
    ids = draw("swe-bench-pro-v1", lines, len(lines))
    short = [next(i for i in ids[30:] if n(lines[i])) for n in (lambda k: k < 100, lambda k: k >= 500)]
    terminal = [p.parent.name for p in (WORK / f"terminal-bench-2-1-{TB_REF}" / "tasks").glob("*/task.toml")]
    assert len(terminal) == 89
    tau = {}
    for domain, count in (("airline", 4), ("retail", 8), ("telecom", 8)):
        path = WORK / "tau2-bench-1.0.1" / "data/tau2/domains" / domain / "split_tasks.json"
        tau[domain] = draw(f"tau3-{domain}", json.loads(path.read_text())["base"], count)
    return {
        "seed": SEED,
        "gpqa": {
            "revision": gpqa["revision"],
            "short_seed": kit["seed"],
            "short": gpqa["gpqa10"],
            "long_rows": draw("gpqa-diamond", range(198), 198),
        },
        "swe": {"revision": DATA_REF, "harness": SWE_REF, "short": short, "long": ids[:30]},
        "terminal": {"revision": TB_REF, "long": draw("terminal-bench-2.1", terminal, 10)},
        "tau3": {"revision": TAU_REF, "base": tau},
    }


if __name__ == "__main__":
    print(json.dumps(freeze(Path(sys.argv[1])), indent=2))
