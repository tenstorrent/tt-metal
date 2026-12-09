# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""rm_continuous_inflight bake-off: R2 (ROW_MAJOR) reader/writer pipelining.

Builds the op's own R2 program descriptor (the real `_create_rm_program_descriptor`, knobs overridden in THIS
process only) and swaps only the kernel directory:
  VAR=base -> the op's kernels (baseline: plain read barrier / writes_flushed per block, 1 block in flight)
  VAR=cand -> ./kernels (trid per staging slot, retire only the oldest block, S-1 blocks in flight per direction)
Env: CASE (shape id below), S (STAGING_DEPTH), BT (RM_BLOCK_TILES), LAUNCHES (default 12).
Every launch's output of launch 1 is checked bit-exact against torch.Tensor.to (the suite's oracle).
Run: scripts/run_safe_pytest.sh --profile --no-py-zones <this file>  (see run.sh)
"""

import os
from pathlib import Path

import pytest
import importlib as _importlib_t

torch = _importlib_t.import_module("torch")  # experiment bench, not ttnn package code
import ttnn

import ttnn.operations.gen_typecast.gen_typecast_program_descriptor as pd

HERE = Path(__file__).parent

CASES = {
    "F322": ((1, 2048, 2048, 3), ttnn.bfloat16, ttnn.uint8),
    "F317": ((1, 1024, 1024, 3), ttnn.bfloat16, ttnn.uint8),
    # domain sweep regimes (synthetic R2 cells): wider rows, other dtype pairs
    "W64": ((1, 1024, 1024, 64), ttnn.bfloat16, ttnn.uint8),
    "W1024F": ((1, 4096, 1024), ttnn.bfloat16, ttnn.float32),
    "W3F": ((1, 1024, 1024, 3), ttnn.float32, ttnn.bfloat16),
}


@pytest.fixture
def device():
    dev = ttnn.open_device(device_id=0)
    yield dev
    ttnn.close_device(dev)


_TORCH = {ttnn.uint8: torch.uint8, ttnn.float32: torch.float32, ttnn.bfloat16: torch.bfloat16}


def test_bench(device):
    case = os.environ.get("CASE", "F322")
    var = os.environ.get("VAR", "base")
    launches = int(os.environ.get("LAUNCHES", "12"))
    shape, src, dst = CASES[case]
    pd.STAGING_DEPTH = int(os.environ.get("S", "2"))
    bt = os.environ.get("BT", "2")
    pd.RM_BLOCK_TILES = None if bt == "None" else int(bt)
    if var == "cand":
        pd.KERNEL_DIR = HERE / "kernels"
    else:
        assert var == "base"

    torch.manual_seed(0)
    n = 1
    for d in shape:
        n *= d
    if dst == ttnn.uint8:
        x = (torch.rand(n) * 255).to(torch.bfloat16).reshape(shape)
    else:
        x = torch.randn(n).to(_TORCH[src]).reshape(shape)
    expected = x.to(_TORCH[dst])

    tin = ttnn.from_torch(
        x, dtype=src, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    first = None
    desc = None
    for i in range(launches):
        tout = ttnn.allocate_tensor_on_device(
            ttnn.Shape(shape), dst, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        if desc is None:
            desc, plan = pd.create_program_descriptor(tin, tout)
            print(f"BENCH_PLAN {case} {var} {plan}")
        else:
            pd.patch_buffer_addresses(desc, tin, tout, plan)
        out = ttnn.generic_op([tin, tout], desc)
        if first is None:
            first = out
        else:
            ttnn.deallocate(out)
    ttnn.synchronize_device(device)
    actual = ttnn.to_torch(first)
    if dst == ttnn.float32 or dst == ttnn.bfloat16:
        ok = torch.equal(
            actual.view(torch.int16 if dst == ttnn.bfloat16 else torch.int32),
            expected.view(torch.int16 if dst == ttnn.bfloat16 else torch.int32),
        )
    else:
        ok = torch.equal(actual, expected)
    nbad = int((actual != expected).sum())
    print(f"BENCH_EXACT {case} {var} S={pd.STAGING_DEPTH} BT={bt} exact={ok} mismatches={nbad}")
    assert ok, f"{nbad} mismatches"
