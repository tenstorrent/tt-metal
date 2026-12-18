# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Supplement synthetic controls with exact prompts and outputs from our served SWE run."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from ..reference.goldens import run
from ..serving.launch import CHECKPOINT
from .replay import select


def points(records):
    # Select before scoring. Require enough consecutive model output to
    # fill four bins in both long-prefix tests.
    yield "agent_first", 0, records[0]
    for threshold, tag in ((8192, "agent10k"), (32768, "agent32k")):
        for i, row in enumerate(records):
            if len(row["prompt_token_ids"]) >= threshold and len(row["token_ids"]) >= 512:
                yield tag, i, row
                break
        else:
            raise ValueError(f"No 512-token reply after {threshold} prompt tokens")


def fixture(tag, row):
    prompt = row["prompt_token_ids"]
    continuation = row["token_ids"][:512]
    # The last available logit predicts the final captured token. No
    # next-token probability from beyond the reply is included.
    ids = torch.tensor(prompt + continuation[:-1], dtype=torch.long)
    start = 0 if tag == "agent_first" else len(prompt) - 1
    positions = torch.arange(start, len(ids))
    assert len(positions) == (len(ids) if tag == "agent_first" else 512)
    return ids, positions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replies", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=("agent_first", "agent10k", "agent32k"),
        default=("agent_first", "agent10k", "agent32k"),
    )
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    records = select(SimpleNamespace(replies=args.replies, task=None, context=1048576))
    for tag, i, row in points(records):
        if tag not in args.datasets:
            continue
        ids, positions = fixture(tag, row)
        stats = dict(
            dataset=tag,
            reply_index=i,
            prompt=len(row["prompt_token_ids"]),
            model_tokens=min(512, len(row["token_ids"])),
            positions=len(positions),
        )
        print("agent sample", stats, flush=True)
        if not args.plan:
            dest = args.directory / tag
            run(CHECKPOINT, dest, ids, positions, False)
            mask = torch.load(dest / "mask.pt", weights_only=True, map_location="cpu")
            assert mask[-stats["model_tokens"] :].all()
            (dest / "origin.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
