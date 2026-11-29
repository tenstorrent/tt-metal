# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""bfp8_condition_sfpu: ROW_SPLIT trade for packer_tilize once conditioning is cheap. Both variants run the
candidate kernels (./kernels); A = the op's current host (tile split for R6), B = host_whole_rows/ (R6 from
DRAM takes R5's whole-row split, ROW_SPLIT_IMBALANCE bands). LAUNCHES each, one process, bit identity A vs B.

    PERF_SHAPE=1,1,32,256 scripts/run_safe_pytest.sh --profile --no-py-zones <this file> --import-mode=prepend
"""

import importlib.util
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
CAND_KERNELS = HERE / "kernels"
LAUNCHES = int(os.environ.get("PERF_LAUNCHES", "6"))


def _load_whole_rows():
    spec = importlib.util.spec_from_file_location(
        "g6_wr_pd", HERE / "host_whole_rows" / "g6_to_layout_program_descriptor.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g6_wr_pd"] = mod
    spec.loader.exec_module(mod)
    mod.KERNEL_DIR = CAND_KERNELS
    return mod


def test_whole_rows(device):
    shape = tuple(int(v) for v in os.environ.get("PERF_SHAPE", "1,1,32,256").split(","))
    g = torch.Generator()
    g.manual_seed(7)
    x = torch.randn(shape, generator=g).to(torch.bfloat16)
    inp = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    wr = _load_whole_rows()
    orig = (OP.compute_plan, OP.G6ToLayoutProgram, PD.KERNEL_DIR)
    results = []
    try:
        for name, (plan_fn, prog_cls) in (
            ("tile_split", (orig[0], orig[1])),
            ("whole_rows", (wr.compute_plan, wr.G6ToLayoutProgram)),
        ):
            PD.KERNEL_DIR = CAND_KERNELS
            OP.compute_plan, OP.G6ToLayoutProgram = plan_fn, prog_cls
            OP._PROGRAM_CACHE.clear()
            OP._PLAN_CACHE.clear()
            plan = ttnn.operations.g6_to_layout.select_plan(inp, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
            print(
                f"WR_PLAN {name} shape={shape} cores={plan['num_cores']} block={plan['block_rows_tiles']}x{plan['block_cols_tiles']}"
            )
            out = None
            for _ in range(LAUNCHES):
                if out is not None:
                    ttnn.deallocate(out)
                out = ttnn.operations.g6_to_layout.g6_to_layout(inp, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
                ttnn.synchronize_device(device)
            results.append(ttnn.to_torch(out).float().view(torch.int32))
            ttnn.deallocate(out)
    finally:
        OP.compute_plan, OP.G6ToLayoutProgram, PD.KERNEL_DIR = orig
        OP._PROGRAM_CACHE.clear()
        OP._PLAN_CACHE.clear()
    same = bool(torch.equal(results[0], results[1]))
    print(f"WR_BITIDENT shape={shape} {'OK' if same else 'MISMATCH'}")
    assert same
