# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Reconstruct a fixed generated SWE-bench turn from the local relay's exact IDs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

if __package__:
    from .trajectory import generate
else:
    from trajectory import generate


# First completed response to contain at least 384 IDs in the d6654d01b53
# two-task relay. The log also contains unrelated unscored readiness calls.
REPLY = 9
DIGESTS = {
    "full": "88a3deb219efbf888fedc1d2c7ddd6d9ebd0254ab941891ef791d4d7a52ece57",
    "turn": "df6afc5f96a66bb0995dc3a31c19efa0096be60af6156bcb0d2e621cbd7efe30",
    "generated": "cc4704e0c1e8540fb764aed1e5f79527720b813f8fa31febe06fd052e81b80db",
}


def turn_ids(path):
    previous = {}
    with path.open() as replies:
        for index, line in enumerate(replies):
            item = json.loads(line)
            if "prompt_suffix_ids" not in item:
                continue
            prior = previous.get(item["task"], [])
            shared = item["prompt_prefix_length"]
            turn = item["prompt_suffix_ids"]
            generated = item["token_ids"]
            prompt = prior[:shared] + turn
            if not 0 <= shared <= len(prior) or len(prompt) != item["usage"]["prompt_tokens"]:
                raise ValueError(f"Prompt length mismatch on reply {index}")
            if len(generated) != item["usage"]["completion_tokens"]:
                raise ValueError(f"Generated length mismatch on reply {index}")
            previous[item["task"]] = prompt
            if index < REPLY and len(generated) >= 384:
                raise ValueError("A different reply qualifies first")
            if index == REPLY:
                if item["finish_reason"] != "tool_calls" or not item["message"]["reasoning"]:
                    raise ValueError("Expected a completed reasoning and tool call turn")
                groups = dict(full=prompt, turn=turn, generated=generated)
                for key, ids in groups.items():
                    encoded = json.dumps(ids, separators=(",", ":")).encode()
                    if hashlib.sha256(encoded).hexdigest() != DIGESTS[key]:
                        raise ValueError(f"Unexpected {key} IDs in frozen fixture")
                return groups
    raise ValueError("Missing the fixed SWE-bench response")


def fixture(prompt, generated):
    # Input i predicts token i+1. Include the model's whole response for
    # exact replay. Exclude the final logit, which predicts a new turn.
    tokens = torch.tensor(prompt + generated, dtype=torch.int64)
    positions = torch.arange(len(prompt) - 1, len(tokens))
    mask = torch.zeros(tokens.numel(), dtype=torch.bool)
    mask[len(prompt) - 1 : -1] = True
    if not torch.equal(tokens[mask.nonzero().flatten() + 1], torch.tensor(generated)):
        raise AssertionError("Scores must cover precisely the generated response")
    return tokens, mask, positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("replies", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--case", choices=("turn", "full"), nargs="+", default=["turn", "full"])
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.directory.mkdir(parents=True, exist_ok=True)
    ids = turn_ids(args.replies)
    for case in args.case:
        tokens, mask, positions = fixture(ids[case], ids["generated"])
        destination = args.directory / f"swe-{case}.pt"
        print(f"{case} tokens={len(tokens)} first={int(positions[0])} scored={int(mask.sum())}", flush=True)
        generate(args.weights, destination, tokens, mask, positions)


if __name__ == "__main__":
    main()
