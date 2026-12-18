# SPDX-License-Identifier: Apache-2.0
"""Construct an fp32 teacher window from the exact IDs of a served SWE turn."""

import argparse
import json
from pathlib import Path

import torch

from .fp32 import Checkpoint, generate, snapshot_path


def select(root, prefix, count):
    with (root / "token-ids.jsonl").open() as log:
        for line in log:
            row = json.loads(line)
            prompt = row["prompt"]
            (output,) = row["outputs"]
            if len(prompt) >= prefix and len(output) >= count:
                break
        else:
            raise ValueError("No eligible served turn")
    (replies,) = root.glob("swe-*/model_replies.jsonl")
    with replies.open() as log:
        for line in log:
            response = json.loads(line)["response"]
            if response["id"] == row["id"]:
                break
        else:
            raise ValueError("Token record is missing from the SWE replies")
    usage = response["usage"]
    if len(prompt) != usage["prompt_tokens"] or len(output) != usage["completion_tokens"]:
        raise ValueError("SWE replies and the token log disagree")
    # The prediction for the first generated token comes from the
    # final prompt position. Include only predecessors of scored IDs.
    start = len(prompt) - 1
    inputs = torch.tensor(prompt + output[: count - 1], dtype=torch.long)
    assert inputs.min() >= 0 and inputs.max() < 262144
    data = dict(
        input_ids=inputs,
        score_mask=torch.arange(len(inputs)) >= start,
        response_id=row["id"],
        targets=torch.tensor(output[:count], dtype=torch.long),
    )
    return data, start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--minimum", type=int, default=32768)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    if min(args.minimum, args.count, args.threads) < 1:
        p.error("Expected positive arguments")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    data, start = select(args.job, args.minimum, args.count)
    print(data["response_id"], "logits", start, "through", len(data["input_ids"]) - 1, flush=True)
    generate(Checkpoint(snapshot_path()), data, args.output, start, layers=False)


if __name__ == "__main__":
    main()
