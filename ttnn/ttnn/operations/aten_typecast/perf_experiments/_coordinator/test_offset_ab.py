# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf 2 coordinator: whole-op A/B across DRAM placements. DRAM-bound cells of a few tiles per core are set by one
straggler core's reads, which depends on where the buffers sit in DRAM; a single allocation layout (the driver's)
can show a +-10% swing that another layout does not. This test runs each cell at several DRAM base offsets (a dummy
interleaved buffer of k pages per bank allocated first) and alternates the variants at every offset:
  A   the Perf 1 op (perf1_kernels/ = kernels at f22d0a26410, R5's range_group gate)
  B   the op as it is (HEAD)
  C   HEAD kernels with R5's range_group gate
  G1  HEAD with the DRAM-column order from 1 tile per core (the carve-out removed)
DEVICE KERNEL DURATION in-process (ReadDeviceProfiler); every run exact vs torch on a sentinel-prefilled output.
Env: OA_VARIANTS=A,B,C  OA_OFFSETS=0,1,2,3,5,8  OA_CASES=name,...  OA_TAG=<tag>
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
sys.path.insert(0, str(Path(__file__).parent))
import lc_bench  # noqa: E402  (prefilled_output)
from test_range_gate import _gate_from, _read_ns  # noqa: E402

PERF1 = Path(__file__).parent / "perf1_kernels"
CASES = [
    ("grid_f32_f8", (2, 3, 64, 512), "float32", "float8_e4m3fn"),
    ("grid_i64_bool", (2, 3, 64, 512), "int64", "bool"),
    ("grid_i32_f8", (2, 3, 64, 512), "int32", "float8_e4m3fn"),
    ("grid_i32_bf16", (2, 3, 64, 512), "int32", "bfloat16"),
    ("grid_f32_bf16", (2, 3, 64, 512), "float32", "bfloat16"),
    ("grid_bf16_i32", (2, 3, 64, 512), "bfloat16", "int32"),
    ("grid_i16_i8", (2, 3, 64, 512), "int16", "int8"),
    ("64x4096_f32_f32", (64, 4096), "float32", "float32"),
    ("3x50x200_i32_bf16", (3, 50, 200), "int32", "bfloat16"),  # 1 tile / core
    ("3x50x200_bf16_f8", (3, 50, 200), "bfloat16", "float8_e4m3fn"),  # 1 tile / core
    ("1x1x32x3200_bf16_f32", (1, 1, 32, 3200), "bfloat16", "float32"),  # 100 tiles, 1 / core
]
_sel = os.environ.get("OA_CASES")
if _sel:
    CASES = [c for c in CASES if c[0] in _sel.split(",")]
_ORIG = op_pd.range_group


def _descriptor(tx, out, src, dst, variant):
    op_pd.range_group = {"B": _ORIG, "G1": _gate_from(1)}.get(variant, _gate_from(0))
    op_pd.core_segments.cache_clear()
    op_pd.affinity_cores.cache_clear()
    try:
        desc = op_pd.create_program_descriptor(tx, out, op_pd.select_recipe(src, dst))
    finally:
        op_pd.range_group = _ORIG
    if variant == "A":
        kernels = list(desc.kernels)
        for k in kernels:
            k.kernel_source = str(PERF1 / Path(str(k.kernel_source)).name)
        desc.kernels = kernels
    return desc


def test_offset_ab(device):
    from eval.golden_tests.aten_typecast.helpers import (
        HOLDER,
        check_exact,
        create_ttnn_input_tensor,
        make_input,
        pytorch_aten_typecast,
        to_holder,
    )
    import torch

    variants = os.environ.get("OA_VARIANTS", "A,B,C").split(",")
    offsets = [int(o) for o in os.environ.get("OA_OFFSETS", "0,1,2,3,5,8").split(",")]
    rows, failures = [], []
    for name, shape, src, dst in CASES:
        x = make_input(shape, src, dst, seed=0)
        expected = pytorch_aten_typecast(x, dst)
        for i, off in enumerate(offsets):
            # k pages of 4 KB per bank ahead of the cell's buffers (8 banks): shifts every bank's base by k pages.
            pad = None
            if off:
                pad = ttnn.from_torch(
                    torch.zeros((1, 1, 32, 32 * 8 * off), dtype=torch.float32),
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            tx = create_ttnn_input_tensor(to_holder(x), device, dtype=HOLDER[src], layout=ttnn.TILE_LAYOUT)
            for v in variants if i % 2 == 0 else variants[::-1]:
                out = lc_bench.prefilled_output(shape, dst, device)
                desc = _descriptor(tx, out, src, dst, v)
                ttnn.synchronize_device(device)
                _read_ns(device)
                out = ttnn.generic_op([tx, out], desc)
                ttnn.synchronize_device(device)
                ns = _read_ns(device)
                ok = True
                try:
                    check_exact(
                        out, expected, x=x, shape=list(shape), dtype=HOLDER[dst], expected_layout=ttnn.TILE_LAYOUT
                    )
                except Exception as e:  # noqa: BLE001
                    ok = False
                    failures.append(f"{name} off={off} {v}: {str(e)[:200]}")
                rows.append({"case": name, "offset": off, "variant": v, "ns": ns, "exact": ok})
                ttnn.deallocate(out)
            ttnn.deallocate(tx)
            if pad is not None:
                ttnn.deallocate(pad)
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"offset_ab_{os.environ.get('OA_TAG', 'run')}.json").write_text(json.dumps(rows, indent=1) + "\n")
    for name, *_ in CASES:
        per = {v: [r["ns"] for r in rows if r["case"] == name and r["variant"] == v] for v in variants}
        meds = {v: statistics.median(per[v]) for v in variants}
        base = meds[variants[0]]
        logger.info(
            f"{name:18s} "
            + "  ".join(
                f"{v}={meds[v]:7.0f} ({100 * (meds[v] - base) / base:+5.1f}%) {[int(n) for n in per[v]]}"
                for v in variants
            )
        )
    assert not failures, failures
