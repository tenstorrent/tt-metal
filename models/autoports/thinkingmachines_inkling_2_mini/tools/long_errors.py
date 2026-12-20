# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure KL concentration and ranks of disagreeing choices on the matched long controls."""

import argparse
import json
from pathlib import Path

import torch

from ..tests.alignment import population
from .adapter_report import POPULATIONS


def analyze(reference, candidate, offsets, mask):
    """Offsets label predicting rows. Offset -1 is the last prompt row."""
    if reference.ndim != 2 or reference.shape != candidate.shape or reference.size(1) < 2:
        raise ValueError("Expected matching vocabulary matrices")
    if mask.dtype != torch.bool or mask.shape != (len(reference),) or not mask.any():
        raise ValueError("Invalid score mask")
    if not torch.equal(offsets, torch.arange(-1, len(reference) - 1)):
        raise ValueError("Incomplete suffix")
    errors = []
    divergence = []
    for rows in mask.nonzero().flatten().split(16):
        gold, actual = reference[rows].double(), candidate[rows].double()
        if not torch.isfinite(gold).all() or not torch.isfinite(actual).all():
            raise ValueError("Nonfinite logit")
        p, q = gold.log_softmax(-1), actual.log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1)
        divergence.append(kl)
        g, a = gold.argmax(-1), actual.argmax(-1)
        for i in (g != a).nonzero().flatten():
            errors.append(
                {
                    "offset": int(offsets[rows[i]]),
                    "tt_rank_in_fp32": 1 + int((gold[i] > gold[i, a[i]]).sum()),
                    "fp32_rank_in_tt": 1 + int((actual[i] > actual[i, g[i]]).sum()),
                    "fp32_gap": float(gold[i, g[i]] - gold[i, a[i]]),
                    "tt_gap": float(actual[i, a[i]] - actual[i, g[i]]),
                    "kl": float(kl[i]),
                }
            )
    scores = torch.cat(divergence)
    first = (offsets[mask] >= 0) & (offsets[mask] < 128)
    total = float(scores.sum())
    lost = sum(e["kl"] for e in errors)
    hits = len(scores) - len(errors)
    return {
        "count": len(scores),
        "mean_kl": float(scores.mean()),
        "mean_kl_agreement": (total - lost) / hits if hits else None,
        "kl_share_disagreements": lost / total if total > 0 else None,
        "kl_share_first_128": float(scores[first].sum()) / total if total > 0 else None,
        "errors": errors,
    }


def measure(directory, candidate):
    def load(path):
        return torch.load(path, weights_only=True, mmap=True, map_location="cpu")

    ids, positions, mask, gold = (load(directory / f"{key}.pt") for key in ("ids", "positions", "mask", "logits"))
    population(directory, ids, positions, mask)
    start, counts, _ = POPULATIONS[directory.name]
    if gold.shape != (len(positions), 200058) or int(mask.sum()) != sum(counts):
        raise ValueError("Unexpected reference population")
    return analyze(gold, load(candidate), positions - (start + 128), mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("revision")
    parser.add_argument("datasets", nargs="+", choices=[x for x in POPULATIONS if x.startswith("long")])
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = {
        name: measure(args.reference / name, args.scores / f"{args.revision[:10]}_{name}.pt") for name in args.datasets
    }
    common = set.intersection(*({e["offset"] for e in result["errors"]} for result in results.values()))
    print(json.dumps({"results": results, "common_offsets": sorted(common)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
