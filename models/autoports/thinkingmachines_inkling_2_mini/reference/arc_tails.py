# SPDX-License-Identifier: Apache-2.0
"""Teacher controls sampled from the recorded ARC-AGI-1 run, without regeneration."""

import argparse
import json
from pathlib import Path


def select(rows, scores):
    if len(rows) != 24 or len(scores) != 24 or {row["task_id"] for row in rows} != set(scores):
        raise ValueError("Expected the 24 distinct ARC-1 requests")
    capped = []
    passed = []
    wrong = []
    for row in rows:
        usage = row["usage"]
        if (
            len(row["token_ids"]) != usage["completion_tokens"]
            or len(row["prompt_token_ids"]) != usage["prompt_tokens"]
        ):
            raise ValueError("Cannot align logged text to server positions")
        if row["status"] != 200 or not row["stream_done"] or row["error"]:
            raise ValueError("Incomplete stream")
        if row["finish_reason"] == "length":
            capped.append(row)
        elif row["finish_reason"] == "stop":
            (passed if scores[row["task_id"]]["score"] == 1 else wrong).append(row)
        else:
            raise ValueError("Unexpected termination")
    if len(capped) < 2 or not passed or not wrong:
        raise ValueError("Missing control group")
    first, second = sorted(capped, key=lambda r: r["task_id"])[:2]
    return {
        "agent_arc_cap1": first,
        "agent_arc_cap2": second,
        "agent_arc_wrong": min(wrong, key=lambda r: r["task_id"]),
        "agent_arc_pass": max(passed, key=lambda r: (len(r["token_ids"]), r["task_id"])),
    }


def window(row, n=512):
    prompt = row["prompt_token_ids"]
    output = row["token_ids"]
    if n < 1 or not prompt or len(output) < n:
        raise ValueError("The scored window must consist of model-written tokens")
    ids = prompt + output[:-1]
    start = len(ids) - n
    if ids[start + 1 :] != output[-n:-1]:
        raise ValueError("Shifted targets")
    return ids, start


def main():
    import torch

    from .goldens import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("suite", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    scores = json.loads((args.suite / "summary.json").read_text())["results"]
    with (args.suite / "replies.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    for name, row in select(rows, scores).items():
        destination = args.destination / name
        ids, start = window(row)
        print(name, row["task_id"], "input positions", len(ids), flush=True)
        run(args.snapshot, destination, torch.tensor(ids, dtype=torch.long), torch.arange(start, len(ids)), False)
        mask = torch.load(destination / "mask.pt", weights_only=True)
        if mask.shape != (512,) or not mask.all():
            raise ValueError("Incomplete scoring mask")
        origin = dict(
            dataset=name,
            task=row["task_id"],
            prompt=start + 1,
            positions=512,
            model_tokens=512,
            input_tokens=len(row["prompt_token_ids"]),
            generated_tokens=len(row["token_ids"]),
        )
        (destination / "origin.json").write_text(json.dumps(origin) + "\n")


if __name__ == "__main__":
    main()
