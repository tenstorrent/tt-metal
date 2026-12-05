# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-ns bench for g6_ones (run with `scripts/run_safe_pytest.sh --profile --no-py-zones`).

Measures only the cells of more than 32 tiles (eval/prompts/perf_rules.txt): c2 (bf16 TILE,
1536 pages) and c3 (fp32 TILE, 160 pages; the flagged perf case). A cell outside SUPPORTED is
dispatched straight through the program descriptor (validate() bypassed) so a baseline exists
before the generality refinement that admits it; once it is in SUPPORTED the public entry point
is used. One call per case: device kernel time has no warm-up transient.
"""

import os

import pytest

import ttnn
from ttnn.operations.g6_ones import g6_ones
from ttnn.operations.g6_ones.g6_ones import SUPPORTED
import ttnn.operations.g6_ones.g6_ones_program_descriptor as g6_pd
from ttnn.operations.g6_ones.g6_ones_program_descriptor import get_program_descriptor

# Knob sweep without editing the op: G6_KNOBS="MIN_PAGES_PER_CORE=4,POSTED_WRITES=1,ROW_WISE=0"
for _kv in filter(None, os.environ.get("G6_KNOBS", "").split(",")):
    _k, _v = _kv.split("=")
    _cur = getattr(g6_pd, _k)
    setattr(g6_pd, _k, (_v not in ("0", "False")) if isinstance(_cur, bool) else (None if _v == "None" else int(_v)))

CASES = [
    ((1, 512, 3072), ttnn.bfloat16, ttnn.TILE_LAYOUT),  # c2
    ((1, 1, 1, 5120), ttnn.float32, ttnn.TILE_LAYOUT),  # c3 (PERF FOCUS)
]


@pytest.mark.parametrize("shape, dtype, layout", CASES, ids=["c2_bf16_tile", "c3_fp32_tile_h1"])
def test_bench(device, shape, dtype, layout):
    if dtype in SUPPORTED["dtype"] and layout in SUPPORTED["layout"]:
        out = g6_ones(list(shape), dtype=dtype, layout=layout, device=device)
    else:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG)
        out = ttnn.generic_op([out], get_program_descriptor(device, out))
    ttnn.synchronize_device(device)
    ttnn.deallocate(out)
