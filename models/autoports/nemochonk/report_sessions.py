# SPDX-License-Identifier: Apache-2.0
"""Recompute all six fixed-session diagnostics, including whole tool replies.

Use on complete six-teacher runs only. Like report_accuracy, return failure
for an out-of-bounds aggregate even if a second configuration passes it.
The deliberately clipped tool result is reported separately from the two
normally framed agent conversations. It participates in the checks.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from .reference.score import score
from .report_accuracy import load
from .serving.session import compare, fixed

# First logit, last logit + 1, scored count. Tail assertions are deliberately
# fixed, so a different output limit or a changed role mask cannot pass silently.
SPANS = {
    "short": (128, 512, 354),
    "long_32768": (32768, 33280, 482),
    "agent_33811": (33811, 34323, 512),
    "tool-control": (196, 324, 128),
    "tool-reply": (196, 916, 720),
    "stagger-0": (126, 640, 514),
}


def full_match(result, n):
    return (
        result["terminal_exact"] is True
        and result["rows"] == result["exact_rows"] == n
        and result["first_logit_mismatch"] is None
        and result["first_top1_mismatch"] is None
    )


def verify(name, case, candidate, report):
    return verify_span(name, case, candidate, report, SPANS[name])


def verify_span(name, case, candidate, report, span):
    start, stop, count = span
    if case.start != start or len(case.inputs) != stop or not torch.equal(case.inputs, candidate["input_ids"]):
        raise ValueError(f"Incorrect span or teacher IDs on {name}")
    if report["positions"] != stop - start or not (0 < report["restored"] <= report["available"] <= start + 1):
        raise ValueError(f"Incorrect position count or missing prefix reuse on {name}")
    for key in ("cold", "accepted"):
        if (key == "cold" or key in report) and not full_match(report[key], stop - start):
            raise ValueError(f"Expected all rows bit-identical on {name} against {key}")
    metrics = compare(case.reference, candidate, case.mask)
    expected = report["fp32"]
    if metrics["all"]["count"] != count:
        raise ValueError(f"Incorrect scored token count on {name}")
    for actual, saved in zip(
        [metrics["all"], *metrics["buckets"]], [expected["all"], *expected["buckets"]], strict=True
    ):
        if actual.keys() != saved.keys() or any(
            not math.isclose(v, saved[k], rel_tol=0, abs_tol=1e-11) for k, v in actual.items()
        ):
            raise ValueError(f"Recomputed metrics disagree on {name}")
    return metrics


def within_bounds(start, total):
    return (
        total["kl_mean"] <= 0.003 and total["kl_p95"] <= 0.010 and total["top1"] >= (0.96 if start >= 32768 else 0.97)
    )


def common_tool_decisions(control, reply):
    """Equal inputs through position 258 must have identical TT distributions."""
    p, q = control["input_ids"], reply["input_ids"]
    boundary = 259
    if (
        len(p) <= boundary
        or len(q) <= boundary
        or not torch.equal(p[:boundary], q[:boundary])
        or p[boundary] == q[boundary]
    ):
        raise ValueError("Expected the two tool histories to first differ at input 259")
    common = torch.arange(196, boundary)
    for result in control, reply:
        if not torch.equal(result["positions"][: len(common)], common):
            raise ValueError("Wrong tool decision positions")
    a, b = (result["logits"][: len(common)] for result in (control, reply))
    if (
        a.dtype != torch.float32
        or b.dtype != torch.float32
        or not torch.equal(a.view(torch.int32), b.view(torch.int32))
    ):
        raise ValueError("TT distributions changed across the common tool history")
    return boundary


def tool_diagnostic(root, job):
    control, reply = (load(job / f"session_{key}.pt") for key in ("tool-control", "tool-reply"))
    boundary = common_tool_decisions(control, reply)
    print(
        "Both tool trajectories have identical TT distributions for all 63 shared decisions. Separate FP32 comparisons follow.\n"
    )
    print("| Teacher | Decisions | Count | Mean KL | P95 KL | Top 1 |")
    print("|---|---|---:|---:|---:|---:|")
    for key, result in (("tool-control", control), ("tool-reply", reply)):
        folder = root / key
        case = fixed(key, load(folder / "tokens.pt"), load(folder / "logits.pt"), SPANS[key][1])
        for start, stop in ((case.start, boundary), (boundary, len(case.inputs))):
            positions = torch.arange(len(case.mask))
            mask = case.mask & (positions >= start) & (positions < stop)
            metrics = score(case.reference, result, mask)["all"]
            if metrics["count"] != stop - start:
                raise ValueError("Missing tool decisions")
            print(
                f"| {key} | {start}–{stop-1} | {metrics['count']} | {metrics['kl_mean']:.7f} | {metrics['kl_p95']:.7f} | {metrics['top1']:.3%} |"
            )
    print()


def evaluate(root, job):
    print(f"### Fixed sessions {job.name}\n")
    print("| Teacher | Positions | Restored | Scored | Mean KL | P95 KL | Top 1 | Aggregate |")
    print("|---|---|---:|---:|---:|---:|---:|---|")
    failed = []
    for name, (start, stop, _) in SPANS.items():
        folder = root / name
        case = fixed(name, load(folder / "tokens.pt"), load(folder / "logits.pt"), stop)
        report = json.loads((job / f"session_{name}.json").read_text())[name]
        metrics = verify(name, case, load(job / f"session_{name}.pt"), report)
        total = metrics["all"]
        passed = within_bounds(start, total)
        if not passed:
            failed.append(name)
        for m in [total, *metrics["buckets"]]:
            span = f"{start}–{stop-1}" if m is total else f"{max(start,m['start'])}–{min(stop,m['stop'])-1}"
            status = ("pass" if passed else "FAIL") if m is total else ""
            hit = report["restored"] if m is total else ""
            print(
                f"| {name} | {span} | {hit} | {m['count']} | {m['kl_mean']:.7f} | {m['kl_p95']:.7f} | {m['top1']:.3%} | {status} |"
            )
    print()
    tool_diagnostic(root, job)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("jobs", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(3)
    failed = [(job.name, errors) for job in args.jobs if (errors := evaluate(args.root, job))]
    if failed:
        raise SystemExit(f"Outside accuracy bounds {failed}")


if __name__ == "__main__":
    main()
