# SPDX-License-Identifier: Apache-2.0
"""Verify complete FP32 layer checks and summarize worst residual errors on the CPU."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

KINDS = {"M": "GDP", "*": "DSA", "-": "Dense", "E": "MoE"}


def verify(lines, pattern, capacity):
    if capacity not in (1, 16) or Counter(pattern) != Counter({"M": 32, "*": 8, "-": 4, "E": 28}):
        raise ValueError("Unexpected serving configuration")
    paths = [f"B{2**i}" for i in range(capacity.bit_length())] + ["T128", "T4096"]
    expected = [(name, i, k) for name in paths for i, k in enumerate(pattern)]
    done = False
    records = {path: [] for path in paths}
    index = 0
    for line in lines:
        if line.startswith("verified layer outputs "):
            if done or index != len(expected) or int(line.split()[-1]) != index:
                raise ValueError("Unexpected completion marker")
            done = True
        elif line.startswith("layer reference "):
            r = json.loads(line.removeprefix("layer reference "))
            key = r["path"], r["index"], r["kind"]
            if index >= len(expected) or expected[index] != key:
                raise ValueError(f"Unexpected layer at row {index} {key}")
            if not (
                r["passed"] is True
                and r["same"] is True
                and math.isfinite(r["pcc"])
                and r["pcc"] > 0.999
                and 0 <= r["relative"] < 0.04
                and abs(r["gain"] - 1) < 0.02
            ):
                raise ValueError(f"Failed layer {key}")
            records[r["path"]].append(r)
            index += 1
    if not done:
        raise ValueError(f"Incomplete run at {index} of {len(expected)}")
    return records


def render(job):
    meta = json.loads((job / "offline.json").read_text())
    cmd = meta["command"]
    path = Path(meta["worker"]["NEMO_MODEL_PATH"])
    pattern = json.loads((path / "params.json").read_text())["hybrid_layer_pattern"]
    with (job / "output.log").open() as stream:
        records = verify(stream, pattern, int(cmd[cmd.index("--capacity") + 1]))
    yield f"### Layer residuals at {job.name}\n"
    yield "Each program receives its FP32 reference input rounded to the device format. Decode uses position zero on independent pages. Prefill uses contiguous rows. All four chips agreed exactly on every output. Layer indices start at zero.\n"
    yield "| Path | Passed | Min PCC | Max relative L2 | Layer at max L2 | Max absolute gain error |"
    yield "|---|---:|---:|---:|---|---:|"
    for name, rows in records.items():
        worst = max(rows, key=lambda r: r["relative"])
        pcc = min(r["pcc"] for r in rows)
        gain = max(abs(r["gain"] - 1) for r in rows)
        yield f"| {name} | {len(rows)} | {pcc:.7f} | {worst['relative']:.5%} | {KINDS[worst['kind']]} {worst['index']} | {gain:.5%} |"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=Path)
    for job in p.parse_args().jobs:
        print("\n".join(render(job)), end="\n\n")
