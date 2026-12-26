# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline GLM-5.4 still-image reference. Input spans are in physical prompt slots.

The full prompt is constructed before chunk slicing so an SC4 implementation can
be tested independently of its streaming offsets and sharded table layout.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Image:
    start: int
    end: int  # exclusive
    height: int  # after the 2x2 patch merge
    width: int


# Pair labels for the released 64 rotary dimensions. The T budget runs out first.
PAIR_AXES = torch.tensor([0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2])


def position_ids(length: int, images: list[Image]) -> tuple[torch.Tensor, int]:
    """Return [3, length] int64 coordinates and the signed final text offset."""
    if length < 1:
        raise ValueError("Expected a nonempty prompt")
    ids = torch.empty((3, length), dtype=torch.long)
    cursor = logical = 0
    for im in images:
        if not (cursor <= im.start < im.end <= length):
            raise ValueError("Image spans must be ordered, disjoint and within the prompt")
        if min(im.height, im.width) < 1 or im.height * im.width != im.end - im.start:
            raise ValueError("Invalid merged image grid or span length")
        base = logical + im.start - cursor
        ids[:, cursor : im.start] = torch.arange(logical, base)
        j = torch.arange(im.end - im.start)
        ids[0, im.start : im.end] = base
        ids[1, im.start : im.end] = base + j // im.width
        ids[2, im.start : im.end] = base + j % im.width
        cursor = im.end
        logical = base + max(im.height, im.width)
    ids[:, cursor:] = torch.arange(logical, logical + length - cursor)
    return ids, logical - cursor


def frequencies(ids: torch.Tensor) -> torch.Tensor:
    """One complex64 phase per physical row and rotary pair, in sequence order."""
    inv = 1.0 / (8_000_000.0 ** (torch.arange(32, dtype=torch.float32) / 32))
    angle = ids[PAIR_AXES].T.float() * inv
    return torch.polar(torch.ones_like(angle), angle)
