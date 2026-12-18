# SPDX-License-Identifier: Apache-2.0
"""CPU reference for interleaving contiguous BF16 index key reads across banks."""

import torch

WIDTHS = (1, 2, 4, 8)


def burst_slots(rows, width):
    """Storage row of each token. Full 32-token pages retain bank-major order at the consumer."""
    assert rows % 32 == 0 and width in WIDTHS
    logical = torch.arange(rows)
    page = logical >> 5
    bank = logical & 7
    sequence = (logical >> 3) & 3
    # Inside a width-page group a page owns one bank per width, with
    # 4*width contiguous keys per bank. Rotate in units of 128 pages to
    # desynchronize simultaneous requests on 64 contiguous stripes.
    lane = (page ^ (page >> 7)) & (width - 1)
    tile = (bank & (width - 1)) * 4 + sequence
    base = (page & -width) * 32
    physical = base + 8 * tile + (bank & -width) + lane
    end = rows // (32 * width) * (32 * width)
    return torch.where(logical < end, physical, logical)


def pack(keys, width):
    if width == 1:
        return keys
    return torch.empty_like(keys).index_copy_(0, burst_slots(len(keys), width), keys)


def unpack(keys, width):
    if width == 1:
        return keys
    return keys.index_select(0, burst_slots(len(keys), width))
