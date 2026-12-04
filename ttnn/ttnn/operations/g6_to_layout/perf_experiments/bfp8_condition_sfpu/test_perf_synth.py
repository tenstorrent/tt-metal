# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""bfp8_condition_sfpu domain sweep: the op's current kernels and the candidate folder on one synthetic R6
shape, LAUNCHES each, in one process (base first, then candidate; device synchronized after every launch).
Run one shape per process under the profiler and read the two GenericOp groups (base = first hash):

    PERF_SHAPE=1,1,1024,1024 scripts/run_safe_pytest.sh --profile --no-py-zones <this file> --import-mode=prepend
    python3 .claude/skills/tooling/scripts/ops_csv.py summary <csv> --skip-first 1
"""

import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

import ttnn.operations.g6_to_layout  # noqa: F401

PD = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor"]
OP = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
HERE = Path(__file__).resolve().parent
BASE_KERNELS = Path(PD.__file__).resolve().parent / "kernels"
CAND_KERNELS = Path(os.environ.get("G6_CAND_KERNELS", HERE / "kernels"))
CAND_DEFINES = [
    tuple(d.split("=", 1)) if "=" in d else (d, "1")
    for d in filter(None, os.environ.get("G6_CAND_DEFINES", "").split(";"))
]
LAUNCHES = int(os.environ.get("PERF_LAUNCHES", "6"))
_BASE_DEFINES = PD._kernel_defines


def test_perf_synth(device):
    shape = tuple(int(v) for v in os.environ.get("PERF_SHAPE", "1,1,32,256").split(","))
    g = torch.Generator()
    g.manual_seed(7)
    x = torch.randn(shape, generator=g).to(torch.bfloat16)
    inp = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    plan = ttnn.operations.g6_to_layout.select_plan(inp, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    print(
        f"PERF_PLAN shape={shape} cores={plan['num_cores']} block={plan['block_rows_tiles']}x{plan['block_cols_tiles']}"
    )
    results = []
    for kdir, defines in ((BASE_KERNELS, []), (CAND_KERNELS, CAND_DEFINES)):
        PD.KERNEL_DIR = kdir
        PD._kernel_defines = lambda d=defines: _BASE_DEFINES() + d
        OP._PROGRAM_CACHE.clear()
        out = None
        for _ in range(LAUNCHES):
            if out is not None:
                ttnn.deallocate(out)
            out = ttnn.operations.g6_to_layout.g6_to_layout(inp, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
            ttnn.synchronize_device(device)
        results.append(ttnn.to_torch(out).float().view(torch.int32))
        ttnn.deallocate(out)
    PD.KERNEL_DIR = BASE_KERNELS
    PD._kernel_defines = _BASE_DEFINES
    OP._PROGRAM_CACHE.clear()
    same = bool(torch.equal(results[0], results[1]))
    print(f"PERF_BITIDENT shape={shape} {'OK' if same else 'MISMATCH'}")
    assert same
