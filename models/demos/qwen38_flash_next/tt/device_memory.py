# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device memory for log lines: the DRAM a mesh has allocated per chip (the prefix-cache pool, the warm-up, the
decode trace capture log it)."""

import ttnn


def dram_per_chip(mesh):
    """(allocated, total, largest free block) bytes of DRAM per chip (the mesh allocates in lockstep, so every chip
    holds the same), or None where the device does not report it."""
    if mesh is None:
        return None
    try:
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        return (
            v.num_banks * v.total_bytes_allocated_per_bank,
            v.num_banks * v.total_bytes_per_bank,
            v.num_banks * v.largest_contiguous_bytes_free_per_bank,
        )
    except Exception:  # noqa: BLE001 - a log line only
        return None


def dram_line(mesh):
    """'DRAM a of t MiB allocated per chip, largest free block f MiB', or '' where the device does not report it."""
    d = dram_per_chip(mesh)
    if d is None:
        return ""
    allocated, total, free = (x / 2**20 for x in d)
    return f"DRAM {allocated:.0f} of {total:.0f} MiB allocated per chip, largest free block {free:.0f} MiB"
