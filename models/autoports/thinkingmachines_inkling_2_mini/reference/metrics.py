# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced KL(reference || candidate) and top-1 agreement by absolute position."""

import argparse
import json
from pathlib import Path

import torch


@torch.no_grad()
def compare(reference, candidate, positions, mask, bucket_size=128, *, subsets=None):
    if candidate.shape != reference.shape or reference.ndim != 2:
        raise ValueError(f"Expected logits {reference.shape}, got {candidate.shape}")
    if mask.shape != positions.shape or mask.shape != (len(reference),) or mask.dtype != torch.bool:
        raise ValueError("Score mask and positions must have one entry per logit vector")
    if not mask.any() or bucket_size <= 0 or (positions < 0).any():
        raise ValueError("Invalid score mask, position or bucket size")
    kl, top = [], []
    for a, b in zip(reference.split(16), candidate.split(16)):
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise FloatingPointError("Nonfinite logits in unpadded vocabulary")
        logp, logq = a.double().log_softmax(-1), b.double().log_softmax(-1)
        kl.append((logp.exp() * (logp - logq)).sum(-1))
        top.append(a.argmax(-1) == b.argmax(-1))
    kl, top = torch.cat(kl), torch.cat(top)

    def summarize(keep):
        values = kl[keep]
        return dict(
            n=len(values),
            kl_mean=values.mean().item(),
            kl_p95=values.quantile(0.95).item(),
            top1=top[keep].double().mean().item(),
        )

    buckets = {}
    for start in torch.unique(positions[mask] // bucket_size * bucket_size).tolist():
        keep = (positions >= start) & (positions < start + bucket_size) & mask
        buckets[f"{start}-{start + bucket_size - 1}"] = summarize(keep)
    result = dict(overall=summarize(mask), buckets=buckets)
    # Every statistic uses the same checked double-precision per-position KL.
    # Additional breakdowns must be nonempty subsets of the scored population.
    for name, chosen in (subsets or {}).items():
        if name in result or chosen.shape != mask.shape or chosen.dtype != torch.bool:
            raise ValueError("Invalid subset or reserved statistic name")
        if not chosen.any() or (chosen & ~mask).any():
            raise ValueError("Each subset must select scored positions")
        result[name] = summarize(chosen)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output directory from goldens.py")
    parser.add_argument("logits", type=Path, help="A CPU tensor matching positions.pt and the unpadded vocabulary")
    parser.add_argument("--bucket-size", type=int, default=128)
    args = parser.parse_args()

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    result = compare(
        load(args.directory / "logits.pt"),
        load(args.logits),
        load(args.directory / "positions.pt"),
        load(args.directory / "mask.pt"),
        args.bucket_size,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
