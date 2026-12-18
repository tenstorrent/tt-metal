# SPDX-License-Identifier: Apache-2.0
"""Compare eight-layer serialized DSA probes to the corresponding in-kernel counters."""
import argparse
import ast
import re
from pathlib import Path
from statistics import mean


def last(line):
    return ast.literal_eval(line[line.rindex("[") :])


def read(path):
    rows = {}
    checks = 0
    for line in (path / "output.log").read_text().splitlines():
        if line.startswith("layer ") and " prefix " in line:
            _, layer, _, position, *_ = line.split()
            key = (int(layer), int(position))
            assert key not in rows
            data = rows[key] = {}
        elif line.startswith("direct, shared tail,"):
            direct, tail, _, scan, bs, ns, merge = last(line)
            data.update(scan=scan, direct=direct, stream=tail, brisc=bs, ncrisc=ns, through=merge)
        elif line.startswith(("direct reserve,", "tail reserve,")):
            for field, price in zip(
                ("reserve", "issue", "barrier", "wait", "consume", "cutoff"), last(line), strict=True
            ):
                data[field] = data.get(field, 0) + price
        elif line.startswith("mesh last arrivals,"):
            index, attention, write = last(line)
            data.update(index=index / 512, attn=attention / 512, output=write / 512)
        elif line.startswith("prefill DSA "):
            data["host"] = float(line.split()[4])
        elif line.startswith("all output heads and rank-local IDs match"):
            checks += 1
        elif line.startswith("replay prefix "):
            assert re.search(r"tokens 512\b", line)
    assert checks == len(rows) == 8, path
    assert {k[0] for k in rows} == {5, 12, 21, 30, 39, 48, 57, 64}
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=Path)
    args = p.parse_args()
    fields = "host index attn output scan direct stream brisc ncrisc reserve issue barrier wait consume cutoff".split()
    print("epoch", *fields)
    keys = None
    for path in args.jobs:
        rows = read(path)
        if keys is None:
            keys = rows.keys()
        assert keys == rows.keys()
        print(path.name.split("-")[0], *(f"{mean(r[k] for r in rows.values()):.3f}" for k in fields))


if __name__ == "__main__":
    main()
