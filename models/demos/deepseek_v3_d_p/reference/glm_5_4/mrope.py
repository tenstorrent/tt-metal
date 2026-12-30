# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline GLM-5.4 still-image reference. Input spans are in physical prompt slots.

The full prompt is constructed before chunk slicing so an SC4 implementation can
be tested independently of its streaming offsets and sharded table layout.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MediaSpan:
    start: int
    end: int  # exclusive
    height: int  # after the 2x2 patch merge
    width: int


# Pair labels for the released 64 rotary dimensions. The T budget runs out first.
PAIR_AXES = torch.tensor([0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2])


def position_ids(length: int, media: list[MediaSpan]) -> tuple[torch.Tensor, int]:
    """Return [3, length] int64 coordinates and the signed final text offset."""
    if length < 1:
        raise ValueError("Expected a nonempty prompt")
    ids = torch.empty((3, length), dtype=torch.long)
    cursor = logical = 0
    for span in media:
        if not (cursor <= span.start < span.end <= length):
            raise ValueError("Media spans must be ordered, disjoint and within the prompt")
        if min(span.height, span.width) < 1 or span.height * span.width != span.end - span.start:
            raise ValueError("Invalid merged media grid or span length")
        base = logical + span.start - cursor
        ids[:, cursor : span.start] = torch.arange(logical, base)
        j = torch.arange(span.end - span.start)
        ids[0, span.start : span.end] = base
        ids[1, span.start : span.end] = base + j // span.width
        ids[2, span.start : span.end] = base + j % span.width
        cursor = span.end
        logical = base + max(span.height, span.width)
    ids[:, cursor:] = torch.arange(logical, logical + length - cursor)
    return ids, logical - cursor


def frequencies(ids: torch.Tensor) -> torch.Tensor:
    """One complex64 phase per physical row and rotary pair, in sequence order."""
    inv = 1.0 / (8_000_000.0 ** (torch.arange(32, dtype=torch.float32) / 32))
    angle = ids[PAIR_AXES].T.float() * inv
    return torch.polar(torch.ones_like(angle), angle)
