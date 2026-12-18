# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Score teacher-forced HTTP completions against the exact recorded FP32 prefixes."""

import argparse
import json
from pathlib import Path

import torch

from ..reference.metrics import compare
from .agent_golden import fixture, points
from .http_replay import scores


def score(directory, output, records, tag, i, row):
    def load(name):
        return torch.load(directory / (name + ".pt"), weights_only=True, map_location="cpu", mmap=True)

    origin = json.loads((directory / "origin.json").read_text())
    ids, positions = fixture(tag, row)
    torch.testing.assert_close(load("ids"), ids, atol=0, rtol=0)
    torch.testing.assert_close(load("positions"), positions, atol=0, rtol=0)
    n = min(512, len(row["token_ids"]))
    if (
        row != records[i]
        or origin["reply_index"] != i
        or origin["model_tokens"] != n
        or origin["dataset"] != tag
        or origin["prompt"] != len(row["prompt_token_ids"])
        or origin["positions"] != len(positions)
    ):
        raise ValueError("Mismatched origin or prompt")
    mask = load("mask")[-n:]
    if not mask.all() or int(positions[-n]) != origin["prompt"] - 1:
        raise ValueError("Expected a contiguous set of model-written tokens")
    return compare(load("logits")[-n:], scores(output, i, len(row["token_ids"]))[:n], positions[-n:], mask)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    summary = json.loads((args.output / "summary.json").read_text())
    records = json.loads((args.output / "inputs.json").read_text())["records"]
    if (
        summary["tti"] != 0
        or summary["replies"] != len(records)
        or summary["scored"] != sum(len(r["token_ids"]) for r in records)
    ):
        raise ValueError("Incomplete HTTP run")
    for tag, i, row in points(records):
        result = score(args.directory / tag, args.output, records, tag, i, row)
        print(tag, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
