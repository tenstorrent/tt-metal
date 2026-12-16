# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Fused routed experts on the busiest chip. See experts.md for evidence and limits."""

from models.demos.deepseek_v3_d_p.analysis.dsv41.ops import ROW, H, I, Work, _check, _tiles


def traffic_skew(lanes: int, prefix: int) -> float:
    """MB.1 chip rows max/mean, nearest sampled lane count and history (ties lower)."""
    _check(lanes)
    _check(prefix, minimum=0)
    ratios = {1: (2.26, 2.25), 4: (2.11, 2.14), 8: (2.05, 2.07)}
    packing = min(ratios, key=lambda n: abs(lanes - n))
    return ratios[packing][prefix > (131072 + 1024000) // 2]


def routed_ns(rows: int, devices: int = 32, skew: float = 1.0) -> float:
    """Estimate one routed_experts_combine call. rows counts home tokens per chip.

    skew scales assignments relative to their mean, independent of dense TP.
    Even at unit skew, retain typical per-expert tile fragmentation.
    """
    _check(rows, devices)
    if devices not in (16, 32) or type(skew) not in (int, float) or not 1 <= skew <= devices:
        raise ValueError("expected EP16 or EP32 and a feasible hot-chip multiplier")
    assigned = 6 * rows * skew
    active = min(384 // devices, assigned)
    # Expected row tiles at roughly half a tile of slack per active expert.
    tiles = min(assigned, max(active, assigned / 32 + active / 2))
    flat_us = 64.8 + 30.7 * active + 4.22 * tiles
    # Guard extrapolation outside MB.1. The 48 gate/up workers have the
    # tighter matrix budget. Charge a single weight stream and a two-link cut.
    gate = Work(flops=4 * 32 * H * I).bounds(cores=48).fpu_ns * tiles
    weights = Work(read_bytes=3 * _tiles(H, I, "bfp4")).bounds().dram_ns * active
    remote = assigned * (devices - 1) / devices
    link = Work(fabric_bytes=ROW + 32).bounds().fabric_ns * remote
    return max(1000 * flat_us, gate, weights, link) + 86500
