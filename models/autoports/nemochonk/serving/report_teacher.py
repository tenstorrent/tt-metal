# SPDX-License-Identifier: Apache-2.0
"""Compare every forced HTTP distribution with an accepted capture or adapter session."""

import argparse
import json
from pathlib import Path

import torch

from .check_teacher import PLAN, VOCAB, check_row, filename, records
from .session import compare


def capture(root, plan):
    if json.loads((root / PLAN).read_text()) != plan:
        raise ValueError(f"Different teacher plan in {root}")
    replies = json.loads((root / "teacher_http.json").read_text())
    for i, (row, response) in enumerate(zip(plan, replies, strict=True)):
        check_row(root, i, row, response)


def teacher(root, i, turn, row):
    output = row["output"]
    inputs = torch.tensor(turn["prompt"] + output[:-1], dtype=torch.long)
    positions = torch.arange(len(inputs) - len(output), len(inputs))
    logits = torch.from_file(str(filename(root, i)), size=len(output) * VOCAB, dtype=torch.float32).view(
        len(output), VOCAB
    )
    return dict(input_ids=inputs, positions=positions, logits=logits)


def analyze(expected, candidate):
    result = compare(expected, candidate, torch.ones_like(candidate["input_ids"], dtype=torch.bool))
    rows = []
    for pos, ref, test in zip(
        candidate["positions"].split(16), expected["logits"].split(16), candidate["logits"].split(16), strict=True
    ):
        p = ref.double().log_softmax(-1)
        q = test.double().log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1)
        rows.extend(zip(pos.tolist(), kl.tolist(), p.argmax(-1).tolist(), q.argmax(-1).tolist(), strict=True))
    result["max_kl"] = max(r[1] for r in rows)
    result["positions_kl_reference_top1_measured_top1"] = rows
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("--load-log", type=Path, required=True)
    ref = p.add_mutually_exclusive_group(required=True)
    ref.add_argument("--accepted", type=Path)
    ref.add_argument("--offline", type=Path, nargs=2, metavar=("REQUESTS", "XARRAY"))
    a = p.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    turns, plan = map(list, zip(*records(a.load_log)))
    capture(a.job, plan)
    if a.accepted:
        capture(a.accepted, plan)
    failed = 0
    for i, (turn, row) in enumerate(zip(turns, plan, strict=True)):
        candidate = teacher(a.job, i, turn, row)
        if a.accepted:
            expected = teacher(a.accepted, i, turn, row)
        else:
            path = a.offline[i // (len(plan) // 2)] / f"session_agent_{row['turn']:04d}.pt"
            expected = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        result = analyze(expected, candidate)
        print(json.dumps(dict(task=row["task"], turn=row["turn"], **result)), flush=True)
        failed += result["rows"] - result["exact_rows"]
    if failed:
        raise SystemExit(f"{failed} distributions differ")


if __name__ == "__main__":
    main()
