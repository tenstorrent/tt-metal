# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Plan independent cold prompts, each starting at a page boundary."""

import torch

from ..hybrid_layout import BLOCK, GROUPS


def capacity(n):
    if n <= 0:
        raise ValueError("Empty prompt")
    return (n + BLOCK - 1) // BLOCK * BLOCK


def controls(lengths, width, table):
    """Four words of pad counts followed by a bit per new request."""
    if not 1 <= width <= 2048 or len(lengths) < 2 or sum(map(capacity, lengths)) != width:
        raise ValueError("Expected multiple requests that exactly fill a supported trace after padding")
    if table.ndim not in (1, 2) or (table.ndim == 2 and len(table) != GROUPS) or table.shape[-1] != width // BLOCK:
        raise ValueError("Pass just the physical pages in use by the packed trace")
    if table.min() <= 0 or table.unique().numel() != table.numel():
        raise ValueError("Every page must belong to just one request and group")
    words = [0] * 5
    page = 0
    for n in lengths:
        words[4] |= 1 << page
        page += capacity(n) // BLOCK
        words[(page - 1) // 4] |= ((-n) % BLOCK) << (8 * ((page - 1) % 4))
    return torch.tensor(words, dtype=torch.int32)


def concatenate(tokens, lengths, table):
    """Only use this on disjoint, page-aligned cold requests."""
    if len(lengths) != len(tokens) or len(lengths) != len(table):
        raise ValueError("Unequal request counts")
    width = sum(map(capacity, lengths))
    pages = torch.cat([row[..., : capacity(n) // BLOCK] for n, row in zip(lengths, table)], dim=-1)
    controls(lengths, width, pages)
    flat = tokens.new_zeros(width)
    indices = []
    at = 0
    for row, n in zip(tokens, lengths):
        flat[at : at + n] = row[:n]
        indices.append(at + n - 1)
        at += capacity(n)
    return flat, pages, indices


def batches(starts, ends, table, widths):
    """Return contiguous [begin, end) ranges without reordering shared-page updates."""
    size = len(ends)
    if size != len(starts) or size != len(table):
        raise ValueError("Unequal request counts")
    # The measured 128 and 2048 traces take 116 and 830 ms. Estimate the
    # value of avoiding a separate trace at 185 rows of padding. Use a
    # lower bound on the solo cost (any extra launch would increase it).
    best = [0] * (size + 1)
    next_row = list(range(1, size + 1))
    usable = {w for w in widths if w % BLOCK == 0 and w <= 2048}
    limit = max(usable, default=0)
    for i in reversed(range(size)):
        best[i] = best[i + 1] + 185 + ends[i] - starts[i]
        if i + 1 == size or starts[i] or starts[i + 1]:
            continue
        used = set()
        total = 0
        for j in range(i, size):
            if starts[j]:
                break
            padded = capacity(ends[j])
            total += padded
            if total > limit or table.shape[-1] < padded // BLOCK:
                break
            ids = table[j, ..., : padded // BLOCK].flatten().tolist()
            used.update(ids)
            if len(used) != total // BLOCK * (table.shape[1] if table.ndim == 3 else 1) or min(ids) <= 0:
                break
            if j > i and total in usable:
                cost = 185 + total + best[j + 1]
                if cost < best[i]:
                    best[i] = cost
                    next_row[i] = j + 1

    i = 0
    while i < size:
        yield i, next_row[i]
        i = next_row[i]
