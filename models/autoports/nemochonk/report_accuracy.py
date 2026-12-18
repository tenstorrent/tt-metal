# SPDX-License-Identifier: Apache-2.0
"""Recompute the accuracy gates for complete 512-position runs and report 128-position buckets.

Run with python -m models.autoports.nemochonk.report_accuracy REFERENCE_ROOT JOB ...
on saved serving.accuracy jobs. For prefix tests on short text the first 128
positions are admitted in one chunk. Session logits must match cold logits.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from .reference.score import score


def load(path):
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def check(job, root, key, start, metrics, session):
    data, reference = load(root / key / "tokens.pt"), load(root / key / "logits.pt")
    first = int(reference["positions"][0])
    offset = start - first
    if len(reference["positions"]) != 512 or offset not in (0, 128) or (first and offset):
        raise ValueError(f"Unexpected position range for {key} at {start}")
    ref = {k: reference[k][offset:] for k in ("positions", "logits")}
    path = job / (f"session_{key}.pt" if session else f"teacher_{key}_{start}.pt")
    candidate = load(path)
    if not torch.equal(candidate["positions"], ref["positions"]):
        raise ValueError(f"{path} does not cover all {512-offset} positions")
    if "input_ids" in candidate and not torch.equal(candidate["input_ids"], data["input_ids"][: first + 512]):
        raise ValueError(f"Teacher IDs differ for {path}")
    computed = score(ref, candidate, data["score_mask"])
    groups = [computed["all"], *computed["buckets"]]
    for group, expected in zip(groups, [metrics["all"], *metrics["buckets"]], strict=True):
        if any(not math.isclose(v, expected[k], abs_tol=1e-11, rel_tol=0) for k, v in group.items()):
            raise ValueError(f"Saved and recomputed metrics differ for {path}")
    total = computed["all"]
    passed = total["kl_mean"] <= 0.003 and total["kl_p95"] <= 0.01 and total["top1"] >= (0.96 if first else 0.97)
    for group in groups:
        label = ("pass" if passed else "FAIL") if group is total else ""
        span = f"{group['start']}–{group['stop']-1}" if "start" in group else f"all from {start}"
        print(
            f"| {key} | {span} | {group['count']} | {group['kl_mean']:.7f} | {group['kl_p95']:.7f} | {group['top1']:.2%} | {label} |"
        )
    return passed


def evaluate(job, root):
    print(
        f"\n### {job.name}\n\n| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |\n|---|---|---:|---:|---:|---:|---|"
    )
    results = []
    restored = set()
    for line in (job / "output.log").read_text().splitlines():
        if line.startswith("concurrent accuracy teacher_"):
            _, _, filename, data = line.split(maxsplit=3)
            key, start = filename.removeprefix("teacher_").rsplit("_", 1)
            results.append(check(job, root, key, int(start), json.loads(data), False))
        elif line.startswith("accuracy "):
            _, key, start, data = line.split(maxsplit=3)
            results.append(check(job, root, key, int(start), json.loads(data), False))
        elif line.startswith("session "):
            _, key, data = line.split(maxsplit=2)
            entry = json.loads(data)
            if "fp32" in entry:
                first = int(load(root / key / "logits.pt")["positions"][0])
                restored.add(key)
                results.append(check(job, root, key, max(128, first), entry["fp32"], True))
        elif line.startswith("cold "):
            _, key, data = line.split(maxsplit=2)
            entry = json.loads(data)
            if key in restored:
                if entry["exact_rows"] != entry["rows"] or entry["rows"] != len(
                    load(job / f"session_{key}.pt")["positions"]
                ):
                    raise ValueError(f"Unmatched cold session for {key}")
                restored.remove(key)
    if not results or restored:
        raise ValueError(f"Missing fp32 results or cold comparisons for {job}")
    return all(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_root", type=Path)
    parser.add_argument("jobs", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(5)
    if not all([evaluate(job, args.reference_root) for job in args.jobs]):
        raise SystemExit("Accuracy bounds exceeded")


if __name__ == "__main__":
    main()
