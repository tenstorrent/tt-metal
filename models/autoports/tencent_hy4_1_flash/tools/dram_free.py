# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""How much DRAM is left, from any job that has the mesh open:  from ...tools.dram_free import report; report(m, "served build")

A buffer lies at the same address in every bank of every chip (one allocator for all), so one number holds for all of them, and a tensor
needs its share of a bank in one piece. The trace region is a pool of its own, taken out of DRAM when the mesh is opened."""


def report(m, label="", need=100_000_000):
    """prints free bytes per bank, the largest piece and the trace region -> whether `need` bytes per chip are left in one piece per bank"""
    import ttnn

    d, t = (ttnn.get_memory_view(m, b) for b in (ttnn.BufferType.DRAM, ttnn.BufferType.TRACE))
    n, free, piece = d.num_banks, d.total_bytes_free_per_bank, d.largest_contiguous_bytes_free_per_bank
    ok = piece * n >= need
    print(f"RES DRAM {label}: {n} banks a chip; per bank {d.total_bytes_per_bank} bytes, taken {d.total_bytes_allocated_per_bank}, free {free}, largest free piece {piece}; "
          f"per chip free {free * n / 1e6:.1f} MB, in one piece per bank {piece * n / 1e6:.1f} MB (at least {need / 1e6:.0f}: {'yes' if ok else 'FAIL'}); "
          f"traces per bank {t.total_bytes_allocated_per_bank} of {t.total_bytes_per_bank}, {t.total_bytes_allocated_per_bank * t.num_banks / 1e6:.1f} MB a chip", flush=True)
    return ok
