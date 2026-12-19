# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Additional populations for teacher scoring, leaving the full mask unchanged."""

import json

import torch


def continuation(short, long, short_mask, long_mask):
    """Pair logits predicting the same suffix. Its first preceding input can differ."""
    n = len(long_mask)
    if n < 2 or n > min(len(short), len(long)) or len(short_mask) != len(short):
        raise ValueError("Invalid suffix sizes")
    if not torch.equal(short[1 - n :], long[1 - n :]) or not torch.equal(short_mask[-n:], long_mask):
        raise ValueError("Continuation tokens or score mask differ")
    return slice(-n, None)


def generated(origin, ids, positions, mask):
    n = origin["model_tokens"]
    prompt = origin["prompt"]
    if not 0 < n <= len(mask) or prompt < 1 or len(ids) != prompt + n - 1 or origin["positions"] != len(positions):
        raise ValueError("Invalid reply length or number of captured logits")
    if not torch.equal(positions[-n:], torch.arange(prompt - 1, len(ids))) or not mask[-n:].all():
        raise ValueError("Scored positions must predict all captured reply tokens")
    return slice(-n, None)


def population(directory, ids, positions, mask):
    name = directory.name
    if name.startswith("agent"):
        origin = json.loads((directory / "origin.json").read_text())
        if origin["dataset"] != name:
            raise ValueError("Wrong reply metadata")
        return "generated", generated(origin, ids, positions, mask)

    def read(dataset, key):
        return torch.load(directory.parent / dataset / (key + ".pt"), map_location="cpu", weights_only=True)

    if name == "short":
        section = continuation(ids, read("long", "ids"), mask, read("long", "mask"))
    elif name.startswith("long"):
        section = continuation(read("short", "ids"), ids, read("short", "mask"), mask)
    else:
        raise ValueError(f"Unknown control {name}")
    if not torch.equal(positions, torch.arange(len(ids) - len(mask), len(ids))):
        raise ValueError("Positions must cover the complete suffix")
    return "matched", section
