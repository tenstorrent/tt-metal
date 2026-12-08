# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""lean_compute_startup bake-off: the op end to end with its compute kernel swapped for a variant.

Only the compute kernel source changes (the op's descriptor reads COMPUTE_SOURCE at build time); reader,
writer, CBs and the compute config are the op's own, so the delta is the compute start-up alone.

    LEAN_VARIANT  baseline | lean_a | lean_b          (default baseline)
    LEAN_LAUNCHES dispatches per case (default 6; launch 1 is the cold/compile one, skip it in the CSV)

Run one case per process for timing:
    LEAN_VARIANT=lean_b scripts/run_safe_pytest.sh --profile --no-py-zones <this file> -k ws_256x1024
Correctness of every variant: every case checks launch 1 bit-exactly (same dtype: against the zero-padded
input; output_dtype conversions: against ttnn.tilize_with_zero_padding, used as a black box).
"""

import os
from pathlib import Path

import pytest
import importlib

torch = importlib.import_module("torch")  # experiment bench under ttnn/: no global torch import (pre-commit rule)
import ttnn

import ttnn.operations.g6_tilize_with_zero_padding.g6_tilize_with_zero_padding_program_descriptor as pd
from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding

HERE = Path(__file__).parent
VARIANT = os.environ.get("LEAN_VARIANT", "baseline")
LAUNCHES = int(os.environ.get("LEAN_LAUNCHES", "6"))
SOURCES = {
    "baseline": HERE / "compute_baseline.cpp",
    "lean_a": HERE / "compute_lean_a.cpp",
    "lean_b": HERE / "compute_lean_b.cpp",
}


def _crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _ws(grid, shape):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR),
    )


def _hs(grid, shape):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR),
    )


DRAM = ttnn.DRAM_MEMORY_CONFIG
# id -> (shape, in dtype, memory config, output_dtype or None)
CASES = {
    # focus shapes
    "ws_256x1024": ((1, 1, 256, 1024), ttnn.bfloat16, _ws(_crs(0, 0, 7, 0), (256, 128)), None),
    "c1": ((1, 1, 1000, 512), ttnn.bfloat16, DRAM, None),
    # domain sweep (timing + correctness)
    "hs_1024x512": ((1, 1, 1024, 512), ttnn.bfloat16, _hs(_crs(0, 0, 7, 3), (32, 512)), None),
    "ws_fp32_256x1024": ((1, 1, 256, 1024), ttnn.float32, _ws(_crs(0, 0, 7, 0), (256, 128)), None),
    "dram_fp32_1000x512": ((1, 1, 1000, 512), ttnn.float32, DRAM, None),
    "dram_bf16_4096x1024": ((1, 1, 4096, 1024), ttnn.bfloat16, DRAM, None),
    # dtype paths (correctness)
    "int32_100x256": ((1, 1, 100, 256), ttnn.int32, DRAM, None),
    "uint16_100x256": ((1, 1, 100, 256), ttnn.uint16, DRAM, None),
    "bf16_to_bfp8_1000x512": ((1, 1, 1000, 512), ttnn.bfloat16, DRAM, ttnn.bfloat8_b),
    "fp32_to_bf16_1000x512": ((1, 1, 1000, 512), ttnn.float32, DRAM, ttnn.bfloat16),
    "bf16_to_fp32_100x256": ((1, 1, 100, 256), ttnn.bfloat16, DRAM, ttnn.float32),
}

_TORCH = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.int32: torch.int32,
    ttnn.uint16: torch.int16,
    ttnn.uint32: torch.int32,
}
_VIEW = {torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.int32: torch.int32, torch.int16: torch.int16}


def _input(shape, dtype):
    tdt = _TORCH[dtype]
    if tdt in (torch.bfloat16, torch.float32):
        x = torch.randn(shape).to(tdt)
        flat = x.view(-1)
        # Bit-exactness probes: NaN payloads, -0, subnormals, inf.
        bits = flat.view(_VIEW[tdt])
        if tdt == torch.bfloat16:
            specials = [0x7FC1, 0x7F81, -32768, 0x0001, 0x8001 - 65536, 0x7F80]
        else:
            specials = [0x7FC00001, 0x7F800003, -(2**31), 0x00000001, 0x00400000, 0x7F800000]
        for i, v in enumerate(specials):
            bits[7 + 97 * i] = v
        return x
    if tdt == torch.int16:
        return torch.randint(-32768, 32767, shape, dtype=torch.int16)
    return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)


@pytest.mark.parametrize("case_id", list(CASES))
def test_lean(case_id, device):
    shape, dtype, mc, out_dtype = CASES[case_id]
    pd.COMPUTE_SOURCE = str(SOURCES[VARIANT])
    torch.manual_seed(1234)
    x = _input(shape, dtype)
    tt_in = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
    kwargs = dict(use_multicore=True)
    if out_dtype is not None:
        kwargs["output_dtype"] = out_dtype

    kept = g6_tilize_with_zero_padding(tt_in, **kwargs)
    ttnn.synchronize_device(device)
    for _ in range(LAUNCHES - 1):
        r = g6_tilize_with_zero_padding(tt_in, **kwargs)
        ttnn.synchronize_device(device)
        ttnn.deallocate(r)

    got = kept.cpu().to_torch_with_padded_shape()
    if out_dtype is None:
        *lead, h, w = shape
        ref = torch.zeros(tuple(lead) + (-(-h // 32) * 32, -(-w // 32) * 32), dtype=x.dtype)
        ref[..., :h, :w] = x
        view = _VIEW[x.dtype]
        assert tuple(got.shape) == tuple(ref.shape)
        assert torch.equal(got.contiguous().view(view), ref.view(view)), f"{VARIANT}/{case_id}: not bit-exact"
    else:
        stock = ttnn.tilize_with_zero_padding(tt_in, output_dtype=out_dtype, use_multicore=True)
        ref = stock.cpu().to_torch_with_padded_shape()
        assert tuple(got.shape) == tuple(ref.shape)
        g, r = got.contiguous(), ref.contiguous()
        if g.dtype in _VIEW:
            assert torch.equal(
                g.view(_VIEW[g.dtype]), r.view(_VIEW[r.dtype])
            ), f"{VARIANT}/{case_id}: differs from stock"
        else:
            assert torch.equal(g, r)
    print(f"LEAN_OK variant={VARIANT} case={case_id} bit-exact", flush=True)
