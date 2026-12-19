# SPDX-License-Identifier: Apache-2.0
"""Regenerate the supplemental teacher-forced fp32 controls from pinned IDs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .fp32 import HERE, LOCAL, Checkpoint, generate, snapshot_path

FIXTURE = "df43648bd85b45e1015119fb80bb81d270eb6fdc9598db546a9ca5c1cd9f70d5"


def controls():
    raw = (HERE / "fixed_tools.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIXTURE:
        raise ValueError("unexpected control tokens")
    examples = json.loads(raw)
    if examples["tool-reply"]["prompt"] != examples["tool-control"]["prompt"]:
        raise ValueError("tools must compare answers to the same prompt")
    for name, lengths in (("stagger-0", (127, 514)), ("tool-control", (197, 128)), ("tool-reply", (197, 720))):
        prompt, reply = (examples[name][field] for field in ("prompt", "outputs"))
        if lengths != (len(prompt), len(reply)) or any(
            type(i) is not int or not 0 <= i < 262144 for i in prompt + reply
        ):
            raise ValueError(name)
        first = len(prompt) - 1
        ids = torch.tensor(prompt + reply[:-1])
        # The original stagger replay selects positions via logits.pt only.
        data = dict(input_ids=ids, score_mask=torch.ones_like(ids, dtype=torch.bool))
        if name != "stagger-0":
            data["score_mask"][:first] = False
            data["targets"] = torch.tensor(reply)
        yield name, first, data


def verify(path, first, data):
    actual = torch.load(path / "tokens.pt", map_location="cpu", weights_only=True)
    torch.testing.assert_close(actual, data, rtol=0, atol=0)
    saved = torch.load(path / "logits.pt", map_location="cpu", weights_only=True)
    positions = torch.arange(first, len(data["input_ids"]))
    torch.testing.assert_close(saved["positions"], positions, rtol=0, atol=0)
    logits = saved["logits"]
    if logits.dtype != torch.float32 or logits.shape != (len(positions), 262144):
        raise ValueError(f"{path}: expected fp32 scores for every token")
    if not all(rows.isfinite().all() for rows in logits.split(32)):
        raise FloatingPointError(path)
    print(f"{path.name} verified {len(positions)} rows beginning at {first}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=LOCAL)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=4)
    parser.add_argument(
        "--verify", action="store_true", help="Only check stored token tensors, positions and finite scores"
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if not args.verify:
        ckpt = Checkpoint(args.snapshot or snapshot_path())
    for name, first, data in controls():
        path = args.output / name
        if not args.verify:
            generate(ckpt, data, path, first)
        verify(path, first, data)


if __name__ == "__main__":
    main()
