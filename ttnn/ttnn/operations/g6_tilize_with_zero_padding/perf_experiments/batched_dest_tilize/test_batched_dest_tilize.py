# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolated bake-off: per-tile DEST handshake of the tilize loop (baseline) vs N tiles per DEST section.

The op's host plumbing is reused as is; only the compute kernel source is swapped (monkeypatched
COMPUTE_SOURCE) so the delta is the compute loop alone.

Env:
  VARIANT   baseline | batched | grouped | packfloor (packfloor = measurement-only probe, output not checked)
  BATCH     tiles per DEST section for 'batched' (capped in-kernel at 8 / 4 for fp32 DEST)
  LAUNCHES  dispatches per case (default 3; take --skip-first 1)
Run: VARIANT=batched scripts/run_safe_pytest.sh --profile --no-py-zones <this file> -k <case>
"""
import os
from pathlib import Path

import pytest
import importlib

torch = importlib.import_module("torch")  # experiment bench under ttnn/: no global torch import (pre-commit rule)
import ttnn

import ttnn.operations.g6_tilize_with_zero_padding.g6_tilize_with_zero_padding_program_descriptor as pd
from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding

HERE = Path(__file__).parent / "kernels"
VARIANT = os.environ.get("VARIANT", "baseline")
BATCH = os.environ.get("BATCH")
LAUNCHES = int(os.environ.get("LAUNCHES", "3"))


def _crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _shard(layout, grid, shape):
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR))


WS = _shard(ttnn.TensorMemoryLayout.WIDTH_SHARDED, _crs(0, 0, 7, 0), (256, 128))
HS = _shard(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, _crs(0, 0, 7, 3), (32, 512))
DRAM = ttnn.DRAM_MEMORY_CONFIG
# id -> (shape, in dtype, out dtype or None, memory config)
CASES = {
    "ws256x1024_bf16": ((1, 1, 256, 1024), ttnn.bfloat16, None, WS),
    "hs1024x512_bf16": ((1, 1, 1024, 512), ttnn.bfloat16, None, HS),
    "c1_bf16": ((1, 1, 1000, 512), ttnn.bfloat16, None, DRAM),
    "ws256x1024_fp32": ((1, 1, 256, 1024), ttnn.float32, None, WS),
    "c1_fp32": ((1, 1, 1000, 512), ttnn.float32, None, DRAM),
    "c1_int32": ((1, 1, 1000, 512), ttnn.int32, None, DRAM),
    "c1_uint16": ((1, 1, 1000, 512), ttnn.uint16, None, DRAM),
    "c1_bf16_to_fp32": ((1, 1, 1000, 512), ttnn.bfloat16, ttnn.float32, DRAM),
    "c1_bf16_to_bfp8": ((1, 1, 1000, 512), ttnn.bfloat16, ttnn.bfloat8_b, DRAM),
    "c1_fp32_to_bf16": ((1, 1, 1000, 512), ttnn.float32, ttnn.bfloat16, DRAM),
    "dram_2048x2048_bf16": ((1, 1, 2048, 2048), ttnn.bfloat16, None, DRAM),
    "dram_2048x2048_fp32": ((1, 1, 2048, 2048), ttnn.float32, None, DRAM),
    "dram_1000x128_bf16": ((1, 1, 1000, 128), ttnn.bfloat16, None, DRAM),
    "dram_4096x128_bf16": ((1, 1, 4096, 128), ttnn.bfloat16, None, DRAM),
    "dram_4096x64_bf16": ((1, 1, 4096, 64), ttnn.bfloat16, None, DRAM),
    "dram_4096x128_fp32": ((1, 1, 4096, 128), ttnn.float32, None, DRAM),
    "ws256x1024_bf16_to_fp32": ((1, 1, 256, 1024), ttnn.bfloat16, ttnn.float32, WS),
    "hs1024x512_fp32": ((1, 1, 1024, 512), ttnn.float32, None, HS),
}

_BITS = {ttnn.bfloat16: torch.int16, ttnn.uint16: torch.int16, ttnn.float32: torch.int32, ttnn.int32: torch.int32}
_TORCH = {ttnn.bfloat16: torch.bfloat16, ttnn.uint16: torch.int16, ttnn.float32: torch.float32, ttnn.int32: torch.int32}


def _input(shape, dtype, converting):
    if converting:  # finite values: the conversion path's result is compared against stock
        return torch.randn(shape).to(_TORCH[dtype])
    lim = 2**15 if _BITS[dtype] == torch.int16 else 2**31
    bits = torch.randint(-lim, lim - 1, shape, dtype=torch.int64).to(_BITS[dtype])  # NaN payloads, -0, subnormals
    if dtype in (ttnn.uint16,):
        return bits.to(torch.int32).bitwise_and(0xFFFF)
    return bits.view(_TORCH[dtype]) if dtype in (ttnn.bfloat16, ttnn.float32) else bits


@pytest.mark.parametrize("case", list(CASES))
def test_bench(case, device, monkeypatch):
    shape, dtype, out_dtype, mc = CASES[case]
    if VARIANT != "baseline":
        monkeypatch.setattr(pd, "COMPUTE_SOURCE", str(HERE / f"compute_{VARIANT}.cpp"))
        if VARIANT in ("batched", "grouped") and (BATCH or os.environ.get("GROUP")):
            orig = pd._defines
            extra = [(k, os.environ[k]) for k in ("BATCH", "GROUP") if os.environ.get(k)]
            monkeypatch.setattr(pd, "_defines", lambda: orig() + extra)
    else:
        monkeypatch.setattr(pd, "COMPUTE_SOURCE", str(HERE / "compute_baseline.cpp"))
    x = _input(shape, dtype, out_dtype is not None)
    tt_in = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
    kw = {} if out_dtype is None else {"output_dtype": out_dtype}
    first = g6_tilize_with_zero_padding(tt_in, use_multicore=True, **kw)
    ttnn.synchronize_device(device)
    for _ in range(LAUNCHES - 1):
        r = g6_tilize_with_zero_padding(tt_in, use_multicore=True, **kw)
        ttnn.synchronize_device(device)
        ttnn.deallocate(r)
    print(f"\nBENCH variant={VARIANT} batch={BATCH} case={case}", flush=True)
    if VARIANT == "packfloor":
        return
    got = first.cpu().to_torch_with_padded_shape()
    if out_dtype is None:
        src = tt_in.cpu().to_torch()  # device-side bits of the input
        *lead, h, w = shape
        ref = torch.zeros(tuple(lead) + (-(-h // 32) * 32, -(-w // 32) * 32), dtype=src.dtype)
        ref[..., :h, :w] = src
        view = torch.int16 if src.element_size() == 2 else torch.int32
        a, b = got.contiguous(), ref
        if a.dtype in (torch.bfloat16, torch.float32):
            a, b = a.view(view), b.view(view)
        assert tuple(a.shape) == tuple(b.shape)
        mism = (a != b).sum().item()
        assert mism == 0, f"{case}: {mism} mismatching elements"
    else:
        stock = ttnn.tilize_with_zero_padding(tt_in, output_dtype=out_dtype, use_multicore=True)
        ref = stock.cpu().to_torch_with_padded_shape()
        view = torch.int16 if ref.element_size() == 2 else torch.int32
        mism = (got.contiguous().view(view) != ref.contiguous().view(view)).sum().item()
        assert mism == 0, f"{case}: {mism} mismatching elements vs stock"
    print(f"BENCH_OK {case} bit-exact", flush=True)
