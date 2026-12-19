# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Locate top-choice changes in the same adapter populations without disclosing text."""

import argparse
from pathlib import Path

import torch

from ..tests.alignment import population
from .adapter_report import POPULATIONS


def decisions(reference, current, previous=None):
    """Use argmax's tie order for top-1 and topk values only for the reference margin."""
    if reference.ndim != 2 or reference.size(1) < 2:
        raise ValueError("Expected at least two vocabulary entries")
    if any(t.shape != reference.shape for t in (current, previous) if t is not None):
        raise ValueError("Candidate vocabulary or length differs")
    errors, margins, prior = [], [], []
    for i in range(0, len(reference), 16):
        take = slice(i, i + 16)
        gold = reference[take]
        for t in (gold, current[take], previous[take] if previous is not None else None):
            if t is not None and not torch.isfinite(t).all():
                raise ValueError("Nonfinite logit")
        first, second = gold.topk(2).values.unbind(-1)
        margins.append(first.double() - second.double())
        ids = gold.argmax(-1)
        errors.append(current[take].argmax(-1) != ids)
        if previous is not None:
            prior.append(previous[take].argmax(-1) != ids)
    return torch.cat(margins), torch.cat(errors), torch.cat(prior) if prior else None


def summary(mask, margin, errors, prior):
    if mask.shape != errors.shape or mask.dtype != torch.bool or not mask.any():
        raise ValueError("Invalid score population")
    missed = mask & errors
    bands = [margin < 0.25, (margin >= 0.25) & (margin < 1), margin >= 1]
    fields = [str(int(mask.sum())), str(int(missed.sum()))]
    for band in bands:
        fields.append(f"{int((missed & band).sum())}/{int((mask & band).sum())}")
    if prior is None:
        fields.extend(["—"] * 3)
    else:
        fields.extend(str(int((mask & bits).sum())) for bits in (prior & ~errors, errors & ~prior, errors & prior))
    return fields


def report(directory, candidate, baseline):
    def load(path):
        return torch.load(path, mmap=True, map_location="cpu", weights_only=True)

    name = directory.name
    ids, positions, mask, reference = (load(directory / f"{key}.pt") for key in ("ids", "positions", "mask", "logits"))
    label, take = population(directory, ids, positions, mask)
    selected = torch.zeros_like(mask)
    selected[take] = mask[take]
    start, full, chosen = POPULATIONS[name]
    if int(mask.sum()) != sum(full) or int(selected.sum()) != sum(chosen):
        raise ValueError("Wrong population")
    results = decisions(reference, load(candidate), load(baseline) if baseline else None)
    for kind, include in (("all", mask), (label, selected)):
        if kind != "all" and torch.equal(mask, selected):
            continue
        yield [name, kind, *summary(include, *results)]
    if name.startswith("long"):
        bucket = mask & (positions // 128 == 1 + start // 128)
        if int(bucket.sum()) != 128:
            raise ValueError("Incomplete first full continuation bucket")
        yield [name, "first 128", *summary(bucket, *results)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("revision")
    parser.add_argument("datasets", nargs="+", metavar="DATASET[:PRIOR_REV]")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print("| Fixture | Targets | Count | Misses | <0.25 | 0.25 to <1 | ≥1 | Fixed | New | Both missed |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for item in args.datasets:
        name, _, previous = item.partition(":")
        if name not in POPULATIONS:
            parser.error(f"Unknown fixture {name}")

        def path(revision):
            return args.scores / f"{revision[:10]}_{name}.pt"

        for row in report(args.reference / name, path(args.revision), path(previous) if previous else None):
            print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
