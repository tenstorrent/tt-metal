# SPDX-License-Identifier: Apache-2.0
"""Validate and print the million-token teacher's recurrence checkpoints."""

import argparse
import ast
import math
from pathlib import Path

ENDS = (32768, 262144, 524288, 1048064, 1048576)
LAYERS = (0, 23)


def read(lines, kind):
    result = {}
    for line in lines:
        if not line.startswith(f"GDP carry {kind} "):
            continue
        _, _, _, layer, pos, key, lane, record = line.split(maxsplit=7)
        if key != "lane" or lane != "0" or not layer.startswith("layer_"):
            raise ValueError(line)
        slot = (int(layer[6:]), int(pos))
        if slot in result:
            raise ValueError(f"Repeated carry {slot}")
        data = ast.literal_eval(record)
        fields = {"state", "history", "worst_head", "head_error"}
        if kind == "isolated":
            fields.add("update")
        if set(data) != fields or not all(math.isfinite(x) and x >= 0 for x in data.values()):
            raise ValueError(f"Invalid carry {slot}")
        if data["worst_head"] not in range(24) or data["head_error"] + 1e-6 < data["state"]:
            raise ValueError(f"Inconsistent head error {slot}")
        result[slot] = data
    expected = {(i, j) for i in LAYERS for j in ENDS}
    if kind == "isolated":
        expected.update((i, 1046528) for i in LAYERS)
    if result.keys() != expected:
        raise ValueError(f"Unexpected carry coverage {expected.symmetric_difference(result)}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", type=Path, nargs="+")
    p.add_argument("--isolated", action="store_true")
    a = p.parse_args()
    kind = "isolated" if a.isolated else "teacher"
    all_lines = (line for job in a.jobs for line in (job / "output.log").read_text().splitlines())
    records = read(all_lines, kind)
    print(f"\n### GDP {kind} carry · {', '.join(j.name for j in a.jobs)}\n")
    print(
        "Errors are relative L2 against FP32, after consuming the given number of tokens. Head numbers start at zero.\n"
    )
    print("| Layer | Tokens | State | History | Worst head | Its error |" + (" Update |" if a.isolated else ""))
    print("|---:|---:|---:|---:|---:|---:|" + ("---:|" if a.isolated else ""))
    for (i, j), d in sorted(records.items()):
        print(
            f"| {i} | {j} | {d['state']:.6f} | {d['history']:.6f} | {d['worst_head']} | {d['head_error']:.6f} |"
            + (f" {d['update']:.6f} |" if a.isolated else "")
        )


if __name__ == "__main__":
    main()
