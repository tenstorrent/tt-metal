# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Compare full, teacher-forced next-token logits against the CPU distributions."""

import argparse
import json
from pathlib import Path

import torch


@torch.inference_mode()
def score(reference, candidate, score_mask, bucket_size=128):
    positions = reference["positions"]
    if not torch.equal(candidate["positions"], positions):
        raise ValueError("Missing, reordered or shifted positions")
    if not (positions[1:] > positions[:-1]).all() or positions[0] < 0:
        raise ValueError("Positions must be increasing and nonnegative")
    expected, measured = reference["logits"], candidate["logits"]
    if measured.shape != expected.shape or expected.ndim != 2 or len(expected) != len(positions):
        raise ValueError("Logits should be [positions, vocabulary] for both paths")
    if score_mask.dtype != torch.bool or score_mask.ndim != 1:
        raise ValueError("Expected one boolean per token position")
    rows = score_mask[positions].nonzero().flatten()
    if not rows.numel():
        raise ValueError("No scorable positions")
    kls, agreements = [], []
    for indices in rows.split(16):
        p = expected[indices].double().log_softmax(-1)
        q = measured[indices].double().log_softmax(-1)
        divergence = (p.exp() * (p - q)).sum(-1)
        if not divergence.isfinite().all():
            raise ValueError("Nonfinite logits or KL")
        kls.append(divergence)
        agreements.append(p.argmax(-1) == q.argmax(-1))
    kl, top1 = torch.cat(kls), torch.cat(agreements)

    def stats(mask):
        values = kl[mask]
        return {
            "count": len(values),
            "kl_mean": values.mean().item(),
            "kl_p95": values.quantile(0.95).item(),
            "top1": top1[mask].double().mean().item(),
        }

    bucket = positions[rows] // bucket_size
    return {
        "all": stats(slice(None)),
        "buckets": [
            {"start": i * bucket_size, "stop": (i + 1) * bucket_size, **stats(bucket == i)}
            for i in bucket.unique().tolist()
        ],
    }


def compare(directory, candidate_path, bucket_size=128):
    def load(path):
        return torch.load(path, weights_only=True, map_location="cpu", mmap=True)

    tokens = load(directory / "tokens.pt")
    reference = load(directory / "logits.pt")
    candidate = load(candidate_path)
    if "input_ids" in candidate and not torch.equal(tokens["input_ids"], candidate["input_ids"]):
        raise ValueError("Candidate input token IDs differ from the reference")
    return score(reference, candidate, tokens["score_mask"], bucket_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--bucket-size", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    print(json.dumps(compare(args.directory, args.candidate, args.bucket_size), indent=2))
