# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""skew_placement step 3 — trace-replay host time per call for each core-set variant (no profiler: plain mode).

Same method as tests/ttnn/unit_tests/operations/aten_typecast/test_aten_typecast_trace.py: CALLS_PER_TRACE calls
captured in one trace, replayed REPLAYS times, host wall time per call; the traced result is checked exactly. The
variant order alternates per cell and is reversed with SKEW_REVERSE=1.
Run: CHIP=N scripts/run_safe_pytest.sh <this file> --import-mode=prepend -s
"""

import os
import socket
import sys
import time
import json
from pathlib import Path

import pytest
import ttnn
from loguru import logger

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import placement  # noqa: E402

CALLS_PER_TRACE = 32
REPLAYS = 20
TAG = os.environ.get("SKEW_TAG", "run")
CELLS = [
    ("42_i32_bf16", (3, 50, 200), "int32", "bfloat16"),
    ("64_f32_bf16", (1, 128, 1024), "float32", "bfloat16"),
    ("86_f32_f32", (64, 4096), "float32", "float32"),
    ("96_f32_i32", (2, 3, 64, 512), "float32", "int32"),
    ("108_bf16_f32", (1, 1, 2048, 2048), "bfloat16", "float32"),
    ("32_f32_bf16", (1, 1, 1024), "float32", "bfloat16"),
]
_sel = os.environ.get("SKEW_CELLS")
CELLS = [c for c in CELLS if c[0] in _sel.split(",")] if _sel else CELLS[:3]
VARIANTS = [v for v in os.environ.get("SKEW_VARIANTS", "baseline,east,profiler_early").split(",") if v]
if os.environ.get("SKEW_REVERSE") == "1":
    VARIANTS = VARIANTS[::-1]


@pytest.mark.parametrize("device_params", [{"trace_region_size": 1 << 21}], indirect=True)
def test_trace(device):
    from eval.golden_tests.aten_typecast.helpers import (
        HOLDER,
        check_exact,
        create_ttnn_input_tensor,
        make_input,
        pytorch_aten_typecast,
        to_holder,
    )

    rows = []
    for name, shape, src, dst in CELLS:
        x = make_input(shape, src, dst, seed=0)
        expected = pytorch_aten_typecast(x, dst)
        tx = create_ttnn_input_tensor(to_holder(x), device, dtype=HOLDER[src], layout=ttnn.TILE_LAYOUT)
        for variant in VARIANTS:
            placement.run(tx, src, dst, variant)  # compile + program cache, outside the trace
            ttnn.synchronize_device(device)
            tid = ttnn.begin_trace_capture(device, cq_id=0)
            outs = [placement.run(tx, src, dst, variant)[0] for _ in range(CALLS_PER_TRACE)]
            ttnn.end_trace_capture(device, tid, cq_id=0)
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            t0 = time.perf_counter()
            for _ in range(REPLAYS):
                ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)
            us = (time.perf_counter() - t0) / (REPLAYS * CALLS_PER_TRACE) * 1e6
            check_exact(outs[-1], expected, x=x, shape=list(shape), dtype=HOLDER[dst], expected_layout=ttnn.TILE_LAYOUT)
            ttnn.release_trace(device, tid)
            rows.append({"cell": name, "variant": variant, "us_per_call": us})
        VARIANTS.reverse()  # alternate the order per cell
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"trace_{TAG}.json").write_text(
        json.dumps({"box": socket.gethostname(), "rows": rows}, indent=1)
    )
    logger.info(
        "\n" + "\n".join(f"TRACE {r['cell']:14s} {r['variant']:15s} {r['us_per_call']:7.3f} us/call" for r in rows)
    )
