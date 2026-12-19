# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Minimum launch count for a dynamic prefill tail."""

from functools import lru_cache

EXTRA_WIDTHS = (96, 160, 192, 224, 736)
LIVE_STATES = 7


@lru_cache(maxsize=32)
def first_width(widths):
    """One optimal first choice per 32-row unit, preferring longer first chunks."""
    if not widths or min(widths) != 32 or max(widths) > 2048 or any(w % 32 for w in widths):
        raise ValueError("Expected 32-row traces including the smallest width")
    counts = [0]
    choices = [0]
    for n in range(1, max(widths) // 32 + 1):
        count, negative = min((1 + counts[n - w // 32], -w) for w in widths if w <= 32 * n)
        counts.append(count)
        choices.append(-negative)
    return tuple(choices)


def select(remaining, widths):
    if remaining < 1:
        raise ValueError(remaining)
    choices = first_width(widths)
    width = choices[min((remaining + 31) // 32, len(choices) - 1)]
    return width, min(width, remaining)
