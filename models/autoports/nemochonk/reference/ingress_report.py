# SPDX-License-Identifier: Apache-2.0
"""Localize changes between complete-prompt and one-token admission at fixed teacher positions."""

import argparse
import json
from pathlib import Path

import torch

from .fp32 import Checkpoint, snapshot_path
from .route_diff import project
from .trace_diff import load


def rows(reference, measured, positions):
    """Return KL and token IDs at absolute positions on the same scored suffix."""
    offsets = torch.tensor(positions, dtype=torch.long)
    available = reference["positions"]
    if not torch.equal(measured["positions"], available):
        raise ValueError("Different teacher positions")
    if available.numel() == 0 or (available[1:] <= available[:-1]).any():
        raise ValueError("Expected sorted unique positions")
    indices = torch.searchsorted(available, offsets)
    if (indices >= len(available)).any() or not torch.equal(available[indices], offsets):
        raise ValueError("Missing teacher position")
    p = reference["logits"][indices].double().log_softmax(-1)
    q = measured["logits"][indices].double().log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1)
    if not kl.isfinite().all():
        raise ValueError("Nonfinite distribution")
    return kl, p.argmax(-1), q.argmax(-1)


def capture_order(routes, positions):
    # The replay emits observations as the tokens arrive. The hidden
    # states and KLs use decreasing divergence order instead.
    if list(routes) != sorted(positions):
        raise ValueError("Expected one chronological capture per observed position")
    ordered = {p: routes[p] for p in positions}
    if list(ordered) != positions:
        raise ValueError("Expert capture was reordered")
    return ordered


def expert_report(ckpt, source, routes, positions):
    routes = capture_order(routes, positions)
    per_row = [dict(layers=[], changes=[0, 0, 0], first_margin=None) for _ in positions]
    layers = 0
    for file in sorted(source.glob("layer_*.pt")):
        gold = load(file)
        if "expert_ids" not in gold:
            continue
        i = int(file.stem[-2:])
        mismatch, changes, margins, _ = project(ckpt, gold, routes, i)
        layers += 1
        for n, detail in enumerate(per_row):
            if mismatch[n]:
                if not detail["layers"]:
                    detail["first_margin"] = margins[n].item()
                detail["layers"].append(i + 1)
            for j in range(3):
                detail["changes"][j] += int(changes[n, j])
    if layers != 28:
        raise ValueError(f"Expected 28 expert blocks, got {layers}")
    return per_row


@torch.inference_mode()
def compare(job, source, ckpt):
    name = source.name
    result = json.loads((job / f"ingress_{name}.json").read_text())
    positions = result["layers"]["positions"]
    if not positions or len(positions) != len(set(positions)):
        raise ValueError("Empty or repeated observation")
    ref = load(source / "logits.pt")
    report = {p: {} for p in positions}
    for key, kind in (("cold", "session"), ("single", "ingress")):
        measured = load(job / f"{kind}_{name}.pt")
        inputs = measured["input_ids"]
        tokens = load(source / "tokens.pt")
        if not torch.equal(tokens["input_ids"][: len(inputs)], inputs) or not tokens["score_mask"][positions].all():
            raise ValueError("Inconsistent token stream")
        kl, top, observed = rows(ref, measured, positions)
        details = expert_report(ckpt, source, load(job / f"routes_{key}_{name}.pt"), positions)
        for j, p in enumerate(positions):
            if key == "cold" and abs(float(kl[j]) - result["largest"][str(p)]) > 1e-10:
                raise ValueError("Capture and cold replay disagree")
            residual = torch.tensor(result["layers"][key][j])
            if len(residual) != 72 or not residual.isfinite().all():
                raise ValueError("Incomplete decoder capture")
            delta = residual.diff(prepend=torch.zeros(1))
            index = int(delta.argmax())
            report[p][key] = dict(
                kl=float(kl[j]),
                expected=int(top[j]),
                observed=int(observed[j]),
                worst_layer=index,
                increase=float(delta[index]),
                final=float(residual[-1]),
                **details[j],
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ckpt = Checkpoint(snapshot_path())
    print(json.dumps({source.name: compare(args.job, source, ckpt) for source in args.sources}, indent=2))


if __name__ == "__main__":
    main()
