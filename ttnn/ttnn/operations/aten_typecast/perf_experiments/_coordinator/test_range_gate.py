# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf 2 coordinator A/B: the range_group gate. Variants patch op_pd.range_group's lower gate on tiles_per_core:
  op    the op's current range_group, unchanged
  gN    the DRAM-column page order applies from N tiles per core (N = 1, 2, ...), otherwise unchanged
  r5    Refinement 5's gate: the grouped order only when tiles_per_core > group (the pre-Perf-2 op)
DEVICE KERNEL DURATION in-process (ReadDeviceProfiler), every run exact vs torch on a sentinel-prefilled output.
Env: RG_VARIANTS=op,g2,g1  RG_ROUNDS=3 (alternating order)  RG_CASES=name,...  RG_TAG=<tag>
Run: scripts/run_safe_pytest.sh <this file> --import-mode=prepend
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import json
import statistics
import sys
from pathlib import Path

import ttnn
from loguru import logger

import ttnn.operations.aten_typecast.aten_typecast_program_descriptor as op_pd

sys.path.insert(0, str(Path(__file__).parent.parent / "latency_chain"))
import lc_bench  # noqa: E402  (prefilled_output)

_KEY = "DEVICE KERNEL DURATION [ns]"
CASES = [
    ("3x50x200_i32_bf16", (3, 50, 200), "int32", "bfloat16"),  # 1 tile / core
    ("3x50x200_bf16_f8", (3, 50, 200), "bfloat16", "float8_e4m3fn"),  # 1 tile / core
    ("1x1x32x3200_bf16_f32", (1, 1, 32, 3200), "bfloat16", "float32"),  # 100 tiles, 1 / core
    ("grid_f32_bf16", (2, 3, 64, 512), "float32", "bfloat16"),  # 2 / core
    ("grid_f32_f8", (2, 3, 64, 512), "float32", "float8_e4m3fn"),  # 2 / core
    ("grid_i64_bool", (2, 3, 64, 512), "int64", "bool"),  # 2 / core
    ("grid_i32_bf16", (2, 3, 64, 512), "int32", "bfloat16"),  # 2 / core
    ("grid_i32_f8", (2, 3, 64, 512), "int32", "float8_e4m3fn"),  # 2 / core
    ("grid_bf16_i32", (2, 3, 64, 512), "bfloat16", "int32"),  # 2 / core
    ("grid_f8_f32", (2, 3, 64, 512), "float8_e4m3fn", "float32"),  # 2 / core
    ("64x4096_f32_f32", (64, 4096), "float32", "float32"),  # 3 / core
    ("1x128x3072_bf16_f32", (1, 128, 3072), "bfloat16", "float32"),  # 4 / core
]
_sel = os.environ.get("RG_CASES")
if _sel:
    CASES = [c for c in CASES if c[0] in _sel.split(",")]
_ORIG = op_pd.range_group


def _gate_from(n):
    def range_group(order, anchor_xs, num_tiles, tiles_per_core, dram_input):
        nb = len(anchor_xs)
        if order == "page" or not dram_input or (n > 0 and tiles_per_core < n):
            return nb
        group = next((i for i in range(1, nb) if anchor_xs[i] != anchor_xs[0]), nb)
        if nb % group or any(anchor_xs[b] != anchor_xs[b - b % group] for b in range(nb)):
            return nb
        base, _ = divmod(num_tiles, nb)
        if tiles_per_core > group * base or (n == 0 and tiles_per_core <= group):
            return nb
        return group

    return range_group


def _read_ns(device):
    ttnn.ReadDeviceProfiler(device)
    total, found = 0.0, False
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for program in programs:
            entry = (getattr(program, "program_analyses_results", None) or {}).get(_KEY)
            if entry is not None:
                total += float(entry.duration)
                found = True
    return total if found else None


def test_range_gate(device):
    from eval.golden_tests.aten_typecast.helpers import (
        HOLDER,
        check_exact,
        create_ttnn_input_tensor,
        make_input,
        pytorch_aten_typecast,
        to_holder,
    )

    variants = os.environ.get("RG_VARIANTS", "op,g2,g1").split(",")
    rounds = int(os.environ.get("RG_ROUNDS", "3"))
    rows, failures = [], []
    for name, shape, src, dst in CASES:
        x = make_input(shape, src, dst, seed=0)
        expected = pytorch_aten_typecast(x, dst)
        tx = create_ttnn_input_tensor(to_holder(x), device, dtype=HOLDER[src], layout=ttnn.TILE_LAYOUT)
        for r in range(rounds):
            for v in variants if r % 2 == 0 else variants[::-1]:
                op_pd.range_group = _ORIG if v == "op" else _gate_from(0 if v == "r5" else int(v[1:]))
                op_pd.core_segments.cache_clear()
                op_pd.affinity_cores.cache_clear()
                try:
                    out = lc_bench.prefilled_output(shape, dst, device)
                    desc = op_pd.create_program_descriptor(tx, out, op_pd.select_recipe(src, dst))
                    ttnn.synchronize_device(device)
                    _read_ns(device)
                    out = ttnn.generic_op([tx, out], desc)
                    ttnn.synchronize_device(device)
                    ns = _read_ns(device)
                finally:
                    op_pd.range_group = _ORIG
                ok = True
                try:
                    check_exact(
                        out, expected, x=x, shape=list(shape), dtype=HOLDER[dst], expected_layout=ttnn.TILE_LAYOUT
                    )
                except Exception as e:  # noqa: BLE001
                    ok = False
                    failures.append(f"{name} {v}: {str(e)[:200]}")
                rows.append({"case": name, "variant": v, "round": r, "ns": ns, "exact": ok})
                ttnn.deallocate(out)
        ttnn.deallocate(tx)
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"range_gate_{os.environ.get('RG_TAG', 'run')}.json").write_text(json.dumps(rows, indent=1) + "\n")
    for name, *_ in CASES:
        meds = {
            v: statistics.median(r["ns"] for r in rows if r["case"] == name and r["variant"] == v) for v in variants
        }
        base = meds[variants[0]]
        logger.info(
            f"{name:24s} " + "  ".join(f"{v}={meds[v]:8.0f} ({100 * (meds[v] - base) / base:+5.1f}%)" for v in variants)
        )
    assert not failures, failures
