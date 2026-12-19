# SPDX-License-Identifier: Apache-2.0
"""Localize changes in FP32 KL on identical teacher positions.

This diagnostic complements report_accuracy and report_sessions. It never
drops outliers or changes their role masks. A failing aggregate is still
a failure even if its entire regression comes from one token.
"""
import argparse
from pathlib import Path

import torch

from .report_accuracy import load
from .report_sessions import SPANS, within_bounds
from .serving.session import fixed


@torch.inference_mode()
def compare(case, controls):
    positions, reference = (case.reference[key] for key in ("positions", "logits"))
    if (
        reference.ndim != 2
        or len(reference) != len(positions)
        or not torch.equal(positions, torch.arange(case.start, len(case.inputs)))
    ):
        raise ValueError("Expected every reference position in order")
    if case.mask.dtype != torch.bool or case.mask.ndim != 1 or len(case.mask) < len(case.inputs):
        raise ValueError("Invalid reference role mask")
    scored = case.mask[positions].nonzero().flatten()
    if len(controls) < 2 or not len(scored):
        raise ValueError("Need a baseline and another measurement with scored positions")
    for result in controls:
        if not torch.equal(result["positions"], positions) or result["logits"].shape != reference.shape:
            raise ValueError("Not the same positions or vocabulary")
        if "input_ids" in result and not torch.equal(result["input_ids"], case.inputs):
            raise ValueError("Not the same teacher history")
    rows = []
    for indices in scored.split(8):
        p = reference[indices].double().log_softmax(-1)
        winner = p.argmax(-1)
        values = []
        for result in controls:
            q = result["logits"][indices].double().log_softmax(-1)
            kl = (p.exp() * (p - q)).sum(-1)
            values.append(torch.stack((kl, (q.argmax(-1) == winner).double())))
        rows.append(torch.stack(values))
    all_rows = torch.cat(rows, dim=2)
    if not torch.isfinite(all_rows).all():
        raise ValueError("Nonfinite divergence")
    return scored, all_rows[:, 0], all_rows[:, 1]


def describe(case, paths, controls, top):
    scored, kl, hits = compare(case, controls)
    start, stop, count = SPANS.get(case.name, (case.start, len(case.inputs), len(scored)))
    if (case.start, len(case.inputs), len(scored)) != (start, stop, count):
        raise ValueError(f"Wrong reference span for {case.name}")
    print(f"### {case.name} over {len(scored)} scored positions\n")
    print("| Job | Mean KL | p95 KL | Top 1 | Sum of KL changes | Aggregate |")
    print("|---|---:|---:|---:|---:|---|")
    passed = True
    for path, k, h in zip(paths, kl, hits, strict=True):
        mean, p95, match = float(k.mean()), float(k.quantile(0.95)), float(h.mean())
        ok = within_bounds(start, dict(kl_mean=mean, kl_p95=p95, top1=match))
        passed &= ok
        print(
            f"| {path.name} | {mean:.7f} | {p95:.7f} | {match:.3%} | {float((k-kl[0]).sum()):+.7f} | {'pass' if ok else 'FAIL'} |"
        )
    print("\nLargest absolute changes from the first job. Probabilities refer to the FP32 winner.\n")
    print("| Job | Position | Reference ID | Reference p | First p | New p | First KL | New KL | Change |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for j in range(1, len(controls)):
        diff = kl[j] - kl[0]
        for t in diff.abs().topk(min(top, len(scored))).indices.tolist():
            if not diff[t]:
                break
            row = int(scored[t])
            token = int(case.reference["logits"][row].argmax())
            p, a, b = (
                float(x["logits"][row].double().softmax(-1)[token]) for x in (case.reference, controls[0], controls[j])
            )
            print(
                f"| {paths[j].name} | {start+row} | {token} | {p:.6f} | {a:.6f} | {b:.6f} | {kl[0,t]:.6f} | {kl[j,t]:.6f} | {diff[t]:+.6f} |"
            )
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Single reference directory, e.g. reference/_local/tool-control")
    parser.add_argument("jobs", type=Path, nargs="+")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    if args.top <= 0 or len(args.jobs) < 2:
        parser.error("Use a positive top count and two or more jobs")
    torch.set_num_threads(2)
    folder = args.reference
    case = fixed(folder.name, load(folder / "tokens.pt"), load(folder / "logits.pt"), 1 << 20)
    controls = []
    for path in args.jobs:
        files = [path / f"session_{case.name}.pt", path / f"teacher_{case.name}_{case.start}.pt"]
        matches = [f for f in files if f.is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected a unique measurement of {case.name} in {path}")
        measurement = load(matches[0])
        if matches[0] == files[0] and "input_ids" not in measurement:
            raise ValueError("Missing session inputs")
        controls.append(measurement)
    if not describe(case, args.jobs, controls, args.top):
        raise SystemExit("Accuracy bounds exceeded")


if __name__ == "__main__":
    main()
