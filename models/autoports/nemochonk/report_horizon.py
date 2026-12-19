# SPDX-License-Identifier: Apache-2.0
"""Verify the extended-context teachers against the original 245248 reference."""

import argparse
import json
from pathlib import Path

import torch

from .report_accuracy import load
from .report_sessions import verify_span, within_bounds
from .serving.session import compare, fixed

END = 245760
START = {"long_245248": (245248, 482), "capacity_245630": (245630, 130)}
COMMON = 245630


def coverage(records, start):
    for n, item in zip((2, 4, 8, 9, 16), records, strict=True):
        expected = dict(active=n, start=start, final=END - 1, rows=list(range(n)), exact=END - start)
        if item != expected:
            raise ValueError(f"Invalid remapped teacher at B{n}, got {item}")
    return sum(item["exact"] for item in records)


def tail(data, start):
    n = END - start
    pos = data["positions"][-n:]
    x = data["logits"][-n:]
    if not torch.equal(pos, torch.arange(start, END)) or x.shape != (n, 262144) or x.dtype != torch.float32:
        raise ValueError(f"Expected every FP32 vocabulary row at {start} through {END-1}")
    return dict(positions=pos, logits=x)


def read(job, data, gold):
    [path] = job.glob("session_*.pt")
    name = path.stem.removeprefix("session_")
    start, count = START[name]
    entry = json.loads(path.with_suffix(".json").read_text())[name]
    lanes = coverage(json.loads((job / f"buckets_{name}.json").read_text()), start)
    case = fixed(name, data, tail(gold, start), END - start)
    candidate = load(path)
    values = tail(candidate, start)
    report = verify_span(name, case, candidate, entry, (start, END, count))
    print(f"\n### {job.name} • {name} • restored {entry['restored']} • {lanes} exact remapped rows\n")
    print("| Positions | Scored | Mean KL | p95 KL | Top 1 | Aggregate |")
    print("|---|---:|---:|---:|---:|---|")
    total = report["all"]
    passed = within_bounds(start, total)
    for e in [total, *report["buckets"]]:
        result = ("pass" if passed else "FAIL") if e is total else ""
        first = max(start, e.get("start", start))
        last = min(END, e.get("stop", END)) - 1
        print(
            f"| {first}–{last} | {e['count']} | {e['kl_mean']:.7f} | {e['kl_p95']:.7f} | {e['top1']:.3%} | {result} |"
        )
    return passed, tail(values, COMMON)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("jobs", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(3)
    folder = args.root / "long_245248"
    data = load(folder / "tokens.pt")
    gold = load(folder / "logits.pt")
    mask = data["score_mask"]
    refs = {"fp32": tail(gold, COMMON)}
    failures = []
    for job in args.jobs:
        ok, values = read(job, data, gold)
        if not ok:
            failures.append(job.name)
        for name, other in refs.items():
            delta = compare(other, values, mask)
            stats = delta["all"]
            if stats["count"] != END - COMMON:
                raise ValueError("Incorrect overlap mask")
            print(
                f"\n{COMMON}–{END-1} vs {name}, {delta['exact_rows']} exact, "
                f"mean KL {stats['kl_mean']:.7f}, p95 {stats['kl_p95']:.7f}, top 1 {stats['top1']:.3%}, "
                f"first top-1 change {delta['first_top1_mismatch']}."
            )
        refs[job.name] = values
    if failures:
        raise SystemExit(f"Outside accuracy bounds {failures}")


if __name__ == "__main__":
    main()
