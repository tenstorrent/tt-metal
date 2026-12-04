# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Live L1 room for static circular buffers.

A program's static CBs start at the L1 base and must end below the lowest live L1 buffer. L1 buffers are allocated
top-down, so the free bytes below them are the largest contiguous free block per bank. On grids smaller than 12x10 the
core-local residual stream holds more rows per bank, so plans sized against a fixed budget can clash with it;
cb_budget() = min(fixed, free) keeps every plan that fits.
"""

from __future__ import annotations

import ttnn


def free_bottom(device) -> int | None:
    """Largest contiguous free L1 bytes per bank (= the room below the lowest live L1 buffer), None if unknown."""
    f = getattr(ttnn, "get_memory_view", None) or getattr(ttnn.device, "get_memory_view", None) or getattr(
        ttnn.device, "GetMemoryView", None)
    if f is None:
        return None
    try:
        return int(f(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank)
    except Exception:  # noqa: BLE001
        return None


def cb_budget(device, static: int) -> int:
    free = free_bottom(device)
    return static if free is None else min(static, free)
