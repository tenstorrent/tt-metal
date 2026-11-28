# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf tournament round 2, idea `h_spread_placement`: where the 'flat' split's cores sit on the grid.

The real op is untouched: `g1_matmul_program_descriptor._logical_cores` is monkeypatched for the run so a 'flat'
split (fewer cores than the grid) is laid out by HSP_PLACE instead of the row-wise prefix. Everything else (work
split, blocking, kernels, write split) is the op's own code path.

Environment:
  HSP_PLACE          flat (baseline, the op's own function) | colmajor | stride | stride_pair | west | hop1 | ...
                     (see spread_cores below)
  G1_MATMUL_KNOBS    as in test_g1_matmul_perf_upsample.py (program-descriptor module knobs)
  G1_MATMUL_NOCHECK  =1 skips the accuracy check (ablations)
"""

from __future__ import annotations

import ast
import math
import os

import pytest
import torch
import ttnn

from eval.golden_tests.g1_matmul.helpers import (
    LOW_FIDELITY_TOLERANCES,
    TOLERANCES,
    check_output,
    create_ttnn_input_tensor,
    quantize,
)
from ttnn.operations.g1_matmul import g1_matmul
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd

BF16, BF8 = ttnn.bfloat16, ttnn.bfloat8_b
HIFI4, HIFI2, LOFI = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG

_ORIG_LOGICAL_CORES = pd._logical_cores


# ---------------------------------------------------------------------------------------------------------------
# Placement variants: an ordered list of n logical (x, y) slots on a gx x gy grid; region p (the flat index
# (b * grid_m + i) * grid_n + j, so a batch's 2 cores are consecutive) goes to slot p.
# ---------------------------------------------------------------------------------------------------------------


def spread_cores(mode, n, gx, gy):
    C = gx * gy
    if mode == "colmajor":  # fill columns top->bottom, west first: the 64 cores on logical x 0..6, all 10 rows
        return [(p // gy, p % gy) for p in range(n)]
    if mode == "stride":  # evenly spaced over all C cores in row-major order
        return [((p * C // n) % gx, (p * C // n) // gx) for p in range(n)]
    if mode == "stride_pair":  # batch pairs evenly spaced (pair members row-adjacent)
        pairs = (n + 1) // 2
        slots = []
        for q in range(pairs):
            s = q * (C // 2) // pairs * 2  # even start in row-major order
            slots += [(s % gx, s // gx), ((s + 1) % gx, (s + 1) // gx)]
        return slots[:n]
    if mode == "rowstride":  # every row used: rows filled round robin, columns west first
        per_row = [n // gy + (1 if y < n % gy else 0) for y in range(gy)]
        slots = []
        for y in range(gy):
            slots += [(x, y) for x in range(per_row[y])]
        # interleave so consecutive p (a batch pair) share a row
        return slots
    if mode == "rowstride_e":  # every row used, columns spread over the full width
        per_row = [n // gy + (1 if y < n % gy else 0) for y in range(gy)]
        slots = []
        for y in range(gy):
            k = per_row[y]
            slots += [(x * gx // k, y) for x in range(k)]
        return slots
    if mode == "colmajor_e":  # fill columns top->bottom, EAST first (control for the west-heavy variant)
        return [(gx - 1 - p // gy, p % gy) for p in range(n)]
    if mode == "colstride":  # columns spread over the full width, all rows
        ncols = math.ceil(n / gy)
        cols = [c * gx // ncols for c in range(ncols)]
        return [(cols[p // gy], p % gy) for p in range(n)]
    if mode == "balfav":  # every column n // gx cores; the n % gx extras on the columns that are NOT a DRAM bank's
        # optimal NoC1 worker column (logical 0 / 6 on this Blackhole), top rows first, regions in row-major order
        fav = {0, 6}
        extra = [x for x in range(gx) if x not in fav] + sorted(fav)
        counts = [n // gx + (1 if x in extra[: n % gx] else 0) for x in range(gx)]
        return sorted(((x, y) for x in range(gx) for y in range(counts[x])), key=lambda c: (c[1], c[0]))
    if mode.startswith("cols:"):  # per-logical-column core counts (top rows first), regions in row-major slot order
        counts = [int(v) for v in mode[5:].split(",")]
        assert sum(counts) == n and len(counts) == gx, (counts, n)
        return sorted(((x, y) for x in range(gx) for y in range(counts[x])), key=lambda c: (c[1], c[0]))
    if mode.startswith("rows:"):  # the listed logical rows, filled row-major in list order (the flat order)
        ys = [int(v) for v in mode[5:].split(",")]
        return [(p % gx, ys[p // gx]) for p in range(n)]
    if mode.startswith("order:"):  # explicit row-major linear indices, e.g. from a solver
        lin = [int(v) for v in mode[6:].split(",")]
        return [(v % gx, v // gx) for v in lin[:n]]
    raise ValueError(mode)


def spread_logical_cores(mode, gy):
    def _logical_cores(grid, gx):
        if grid.placement != "flat":
            return _ORIG_LOGICAL_CORES(grid, gx)
        n = grid.grid_b * grid.grid_m * grid.grid_n
        if n >= gx * gy:
            return _ORIG_LOGICAL_CORES(grid, gx)
        slots = spread_cores(mode, n, gx, gy)
        assert len(set(slots)) == n and all(0 <= x < gx and 0 <= y < gy for x, y in slots), slots
        out = []
        for b in range(grid.grid_b):
            for i in range(grid.grid_m):
                for j in range(grid.grid_n):
                    p = (b * grid.grid_m + i) * grid.grid_n + j
                    x, y = slots[p]
                    out.append((b, i, j, ttnn.CoreCoord(x, y)))
        # Exactly the used cores: one range per maximal x-run of each row.
        ranges = []
        by_row = {}
        for x, y in slots:
            by_row.setdefault(y, []).append(x)
        for y, xs in sorted(by_row.items()):
            xs.sort()
            x0 = prev = xs[0]
            for x in xs[1:] + [None]:
                if x is None or x != prev + 1:
                    ranges.append(ttnn.CoreRange(ttnn.CoreCoord(x0, y), ttnn.CoreCoord(prev, y)))
                    x0 = x
                prev = x
        return out, ttnn.CoreRangeSet(ranges)

    return _logical_cores


def _knobs():
    out = {}
    for item in filter(None, os.environ.get("G1_MATMUL_KNOBS", "").split(";")):
        name, _, value = item.partition("=")
        try:
            out[name.strip()] = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            out[name.strip()] = value.strip()
    return out


@pytest.fixture(autouse=True)
def _apply(monkeypatch, device):
    for name, value in _knobs().items():
        assert hasattr(pd, name), f"unknown knob {name}"
        monkeypatch.setattr(pd, name, value)
    mode = os.environ.get("HSP_PLACE", "flat")
    if mode != "flat":
        gy = device.compute_with_storage_grid_size().y
        monkeypatch.setattr(pd, "_logical_cores", spread_logical_cores(mode, gy))


# (id, A shape, B shape, dtype, fidelity, A / B / out memory) -- test_g1_matmul_perf_upsample.py's H-pass family
CASES = [
    ("h_pass", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, DRAM),
    ("h_pass_19ch", (1, 19, 512, 128), (1, 19, 128, 1024), BF8, LOFI, DRAM, DRAM, DRAM),
    ("h_pass_l1_out", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, L1),
    ("h_pass_bf16", (1, 32, 512, 128), (1, 32, 128, 1024), BF16, HIFI2, DRAM, DRAM, DRAM),
    ("h_pass_bf16_l1w", (1, 32, 512, 128), (1, 32, 128, 1024), BF16, HIFI2, DRAM, L1, DRAM),
    ("w_pass", (1, 32, 128, 256), (1, 1, 256, 1024), BF8, LOFI, L1, DRAM, L1),
    # non-H flat shapes from test_g1_matmul.py (HiFi4, bf16 / acc on, as its PRECISION_CELLS[0]) -- picked by the plan
    # dump below; tolerance from TOLERANCES
    ("deep_k", (1, 64, 8192), (8192, 256), BF16, HIFI4, DRAM, DRAM, DRAM),
    ("batched_b", (4, 64, 128), (4, 128, 64), BF16, HIFI4, DRAM, DRAM, DRAM),
    ("m32_n1536", (32, 2048), (2048, 1536), BF16, HIFI4, DRAM, DRAM, DRAM),
    ("multi_batch_a", (2, 3, 64, 128), (128, 96), BF16, HIFI4, DRAM, DRAM, DRAM),
    ("non_aligned_m", (3, 50, 128), (128, 256), BF16, HIFI4, DRAM, DRAM, DRAM),
    ("mtile_2d", (1, 1, 512, 1024), (1024, 1024), BF16, HIFI4, DRAM, DRAM, DRAM),
    ("ragged_batched", (1, 7, 300, 128), (1, 7, 128, 320), BF16, HIFI4, DRAM, DRAM, DRAM),
    ("multi_kblock", (1, 4, 64, 1024), (1, 4, 1024, 64), BF8, HIFI4, DRAM, DRAM, DRAM),
]
_HIFI4_ACC = {"deep_k", "batched_b", "m32_n1536", "multi_batch_a", "non_aligned_m", "mtile_2d", "ragged_batched"}


def _tensors(device, a_shape, b_shape, dtype, a_mc, b_mc):
    torch.manual_seed(42)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-1])
    ta = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=a_mc)
    tb = create_ttnn_input_tensor(B, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=b_mc)
    return A, B, ta, tb


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=[c[0] for c in CASES])
def test_perf(device, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc):
    A, B, ta, tb = _tensors(device, a_shape, b_shape, dtype, a_mc, b_mc)
    acc = name in _HIFI4_ACC
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=acc, math_approx_mode=not acc)
    out = g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg)
    if os.environ.get("G1_MATMUL_NOCHECK"):
        return
    expected = torch.matmul(quantize(A, dtype), quantize(B, dtype))
    tol = TOLERANCES[(dtype, acc)] if fidelity == HIFI4 else LOW_FIDELITY_TOLERANCES[(dtype, acc)]
    pcc = torch.corrcoef(torch.stack([ttnn.to_torch(out).float().flatten(), expected.float().flatten()]))[0, 1]
    print(f"HSP_PCC {name} {os.environ.get('HSP_PLACE', 'flat')} pcc={pcc.item():.6f}")
    check_output(
        out, expected, shape=list(expected.shape), dtype=dtype, expected_layout=ttnn.TILE_LAYOUT, tolerance=tol
    )


def test_plan_dump(device):
    """Print every case's plan and the device geometry (logical -> virtual, DRAM bank optimal workers)."""
    g = device.compute_with_storage_grid_size()
    print(f"HSP grid {g.x}x{g.y} arch={device.arch()}")
    row = []
    for y in range(g.y):
        row.append(
            " ".join(
                f"{v.x:2d},{v.y:2d}"
                for v in (device.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x in range(g.x))
            )
        )
    print("HSP virtual map (rows = logical y, cols = logical x):\n" + "\n".join(row))
    for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
        try:
            w = device.get_optimal_dram_bank_to_logical_worker_assignment(noc)
            print(f"HSP optimal dram workers {noc}: {[(c.x, c.y) for c in w]}")
        except Exception as exc:  # noqa: BLE001
            print(f"HSP optimal dram workers {noc}: n/a {exc}")
    for name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc in CASES:
        _, _, ta, tb = _tensors(device, a_shape, b_shape, dtype, a_mc, b_mc)
        oshape = list(torch.broadcast_shapes(tuple(a_shape[:-2]), tuple(b_shape[:-2]))) + [a_shape[-2], b_shape[-1]]
        O = ttnn.allocate_tensor_on_device(ttnn.Shape(oshape), dtype, ttnn.TILE_LAYOUT, device, o_mc)
        acc = name in _HIFI4_ACC
        geom, grid, blk, _ = pd.plan(ta, tb, O, acc, device, math_fidelity=fidelity)
        n = grid.grid_b * grid.grid_m * grid.grid_n
        print(
            f"HSP plan {name}: {grid} cores={n} mode={pd.operand_mode(geom, grid, blk)} "
            f"b_mcast={pd.r1_b_mcast(geom, grid, blk)} split_all={pd.out_split_all(geom, grid, blk, O)}"
        )
