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
