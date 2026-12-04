# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
""" live L1 room for static circular buffers.

A program's static CBs start at the L1 base and must end below the lowest live L1 buffer (else TT_THROW "Statically
allocated circular buffers... clash with L1 buffers"). L1 buffers are allocated top-down, so the free bytes below them
are the largest contiguous free block per bank. On grids smaller than 12x10 (other host firmware, or the stress
sub-grids) the core-local residual / n / d tensors hold more rows per bank, so plans sized against a static budget
clash. cb_budget = min(static, free) keeps every plan that fits.
"""

from __future__ import annotations

import os

import ttnn

ENABLED = os.environ.get("PPLX_ATTN_L1_FIT", "1") == "1"


def free_bottom(device) -> int | None:
    """largest contiguous free L1 bytes per bank (= the room below the lowest live L1 buffer), None if unknown."""
    f = getattr(ttnn, "get_memory_view", None) or getattr(ttnn.device, "get_memory_view", None) or getattr(
        ttnn.device, "GetMemoryView", None)
    if f is None:
        return None
    try:
        return int(f(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank)
    except Exception:  # noqa: BLE001
        return None


def cb_budget(device, static: int) -> int:
    if not ENABLED:
        return static
    free = free_bottom(device)
    return static if free is None else min(static, free)
