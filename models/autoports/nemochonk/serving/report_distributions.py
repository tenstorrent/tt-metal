# SPDX-License-Identifier: Apache-2.0
"""Check raw HTTP sampler inputs against FP32 per position and optional accepted adapter logits."""

import argparse
from pathlib import Path

import torch

from ..reference.score import score
from ..report_accuracy import load
from ..report_sessions import within_bounds
from .profiles import PROFILES
from .report_teacher import capture, teacher
from .teacher_inputs import records


def span(record, start, stop):
    positions = record["positions"]
    offset = start - int(positions[0])
    n = stop - start
    if offset < 0 or n <= 0 or not torch.equal(positions[offset : offset + n], torch.arange(start, stop)):
        raise ValueError("Incomplete or shifted raw predictions")
    return {k: record[k][offset : offset + n] for k in ("positions", "logits")}


def compare_adapter(full, observed, start, end):
    expected = span(full, start, end)
    if not torch.equal(expected["positions"], observed["positions"]):
        raise ValueError("Adapter and endpoint positions differ")
    a, b = expected["logits"], observed["logits"]
    if a.shape != b.shape or a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError("Expected matching FP32 logit arrays")
    return int((a.view(torch.int32) == b.view(torch.int32)).all(dim=-1).sum())


def evaluate(root, job, profile, adapter=None, horizon=None):
    turns, plan = map(list, zip(*records(root, profile)))
    capture(job, plan)
    failed = []
    print(f"### HTTP sampler inputs, {profile.name}, {job.name}\n")
    print("| Teacher | Positions | Scored | Mean KL | P95 KL | Top 1 | Exact adapter rows | Aggregate |")
    print("|---|---|---:|---:|---:|---:|---:|---|")
    for i, (turn, row) in enumerate(zip(turns, plan, strict=True)):
        key, start, end = row["task"], row["turn"], row["stop"]
        data = load(root / key / "tokens.pt")
        ref = span(load(root / key / "logits.pt"), start, end)
        replay = teacher(job, i, turn, row)
        if not torch.equal(replay["input_ids"], data["input_ids"][:end]):
            raise ValueError("HTTP inputs differ from the teacher")
        observed = span(replay, start, end)
        metrics = score(ref, observed, data["score_mask"])
        passed = within_bounds(start, metrics["all"])
        exact = "—"
        if adapter:
            name = f"session_{key}.pt" if profile.snapshots else f"teacher_{key}_{start}.pt"
            directory = horizon if key == "long_245248" else adapter
            if directory is None:
                raise ValueError("Need the matching horizon adapter job")
            rows = compare_adapter(load(directory / name), observed, start, end)
            exact = f"{rows}/{end-start}"
            passed &= rows == end - start
        if not passed:
            failed.append((key, start))
        for j, group in enumerate([metrics["all"], *metrics["buckets"]]):
            left = max(start, group.get("start", start))
            right = min(end, group.get("stop", end))
            status = "" if j else ("pass" if passed else "FAIL")
            print(
                f"| {key} | {left}–{right-1} | {group['count']} | {group['kl_mean']:.7f} | {group['kl_p95']:.7f} | {group['top1']:.3%} | {'' if j else exact} | {status} |"
            )
    print()
    return failed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("job", type=Path)
    p.add_argument("--profile", required=True, choices=PROFILES)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--horizon", type=Path)
    a = p.parse_args()
    torch.set_num_threads(3)
    failed = evaluate(a.root, a.job, PROFILES[a.profile], a.adapter, a.horizon)
    if failed:
        raise SystemExit(f"HTTP accuracy or bitwise adapter comparison failed on {failed}")


if __name__ == "__main__":
    main()
