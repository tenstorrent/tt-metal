# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""rshard_fewer_kernels: R-shard regime of g6_tilize_with_zero_padding with fewer kernels per core.

Variants (opcopy/ = the op at HEAD + a switch RSF_VARIANT in _build_local_shard):
  baseline     NCRISC announce + BRISC wait + compute(WaitBlock)       (HEAD)
  compute_only compute(NoWait) alone: no dataflow kernel at all
  no_writer    NCRISC announce + compute(WaitBlock)
  no_reader    BRISC wait + compute(NoWait)

test_correct: every variant, back-to-back launches with no host sync between them; each output is
consumed at once by a device copy (to DRAM) enqueued right behind the tilize, and the last output is
also read back directly. Bit-exact vs the input (same dtype) or vs stock ttnn.tilize_with_zero_padding
(output_dtype conversion; black box). Inputs carry NaN payloads, +-inf, -0 and subnormals.

test_bench: RSF_VARIANT=<v> RSF_CASE=<id>, BENCH_LAUNCHES launches (profile with --profile; skip 1).
"""

import os

import pytest
import importlib

torch = importlib.import_module("torch")  # experiment bench under ttnn/: no global torch import (pre-commit rule)
import ttnn

import importlib

_PKG = "ttnn.operations.g6_tilize_with_zero_padding.perf_experiments.rshard_fewer_kernels.opcopy"
pd = importlib.import_module(_PKG + ".g6_tilize_with_zero_padding_program_descriptor")
op = importlib.import_module(_PKG + ".g6_tilize_with_zero_padding")

VARIANTS = ["baseline", "compute_only", "no_writer", "no_reader"]


def _crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _shard(layout, grid, shape):
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR))


_HS, _WS, _BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
CASES = {
    "ws_64x128": ((1, 1, 64, 128), _shard(_WS, _crs(0, 0, 3, 0), (64, 32))),
    "ws_256x1024": ((1, 1, 256, 1024), _shard(_WS, _crs(0, 0, 7, 0), (256, 128))),
    "hs_1024x512": ((1, 1, 1024, 512), _shard(_HS, _crs(0, 0, 7, 3), (32, 512))),
    "bs_1024x512": ((1, 1, 1024, 512), _shard(_BS, _crs(0, 0, 7, 7), (128, 64))),
    "hs_2x3x64x96": ((2, 3, 64, 96), _shard(_HS, _crs(0, 0, 3, 2), (32, 96))),
}

TORCH = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.int32: torch.int32,
    ttnn.uint32: torch.int32,
    ttnn.uint16: torch.int16,
}
SPECIAL16 = [0x7FC1, 0xFFFF, 0x7F81, 0x8000, 0x0001, 0x807F, 0x7F80, 0xFF80, 0x0000, 0x3F80]
SPECIAL32 = [0x7FC00001, 0xFFFFFFFF, 0x7F800001, 0x80000000, 0x00000001, 0x807FFFFF, 0x7F800000, 0xFF800000]


def _input(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    n = 1
    for s in shape:
        n *= s
    if dtype in (ttnn.bfloat16, ttnn.uint16):
        bits = torch.randint(0, 1 << 16, (n,), generator=g, dtype=torch.int32)
        if dtype == ttnn.bfloat16:
            bits[: len(SPECIAL16) * 7 : 7] = torch.tensor(SPECIAL16, dtype=torch.int32)
        bits = bits.to(torch.int16)  # wraps to the same 16 bits
        if dtype == ttnn.bfloat16:
            return bits.view(torch.bfloat16).reshape(shape)
        return bits.reshape(shape)
    if dtype == ttnn.float32:
        bits = torch.randint(-(1 << 31), (1 << 31) - 1, (n,), generator=g, dtype=torch.int64).to(torch.int32)
        bits[: len(SPECIAL32) * 5 : 5] = torch.tensor(
            [b - (1 << 32) if b >= 1 << 31 else b for b in SPECIAL32], dtype=torch.int32
        )
        return bits.view(torch.float32).reshape(shape)
    if dtype == ttnn.uint32:
        return torch.randint(0, (1 << 31) - 1, (n,), generator=g, dtype=torch.int64).to(torch.int32).reshape(shape)
    return torch.randint(-(1 << 31), (1 << 31) - 1, (n,), generator=g, dtype=torch.int64).to(torch.int32).reshape(shape)


def _bits(t):
    t = t.contiguous()
    if t.dtype in (torch.bfloat16, torch.int16, torch.uint16):
        return t.view(torch.int16)
    if t.dtype in (torch.float32, torch.int32, torch.uint32):
        return t.view(torch.int32)
    return t


# (input dtype, output_dtype or None)
DTYPE_CELLS = [
    (ttnn.bfloat16, None),
    (ttnn.float32, None),
    (ttnn.int32, None),
    (ttnn.uint32, None),
    (ttnn.uint16, None),
    (ttnn.bfloat16, ttnn.float32),
    (ttnn.bfloat16, ttnn.bfloat8_b),
    (ttnn.float32, ttnn.bfloat16),
]
CORRECT_CASES = ["ws_64x128", "ws_256x1024", "hs_1024x512", "bs_1024x512", "hs_2x3x64x96"]
BACK_TO_BACK = int(os.environ.get("RSF_B2B", "8"))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("cell", DTYPE_CELLS, ids=lambda c: f"{c[0]}-{c[1]}".replace("DataType.", ""))
@pytest.mark.parametrize("case", CORRECT_CASES)
def test_correct(case, cell, variant, device, monkeypatch):
    in_dtype, out_dtype = cell
    if out_dtype is not None and case not in ("ws_256x1024", "ws_64x128", "bs_1024x512"):
        pytest.skip("conversion cells on the WS / BS cases only (one domain sweep)")
    monkeypatch.setattr(pd, "RSF_VARIANT", variant)
    shape, mc = CASES[case]
    kwargs = {"use_multicore": True}
    if out_dtype is not None:
        kwargs["output_dtype"] = out_dtype
    xs = [_input(shape, in_dtype, 1000 + i) for i in range(BACK_TO_BACK)]
    if out_dtype is None:
        refs = list(xs)
    else:
        refs = []
        for x in xs:  # stock (black box) is the reference of a conversion
            t = ttnn.from_torch(x, dtype=in_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
            r = ttnn.tilize_with_zero_padding(t, use_multicore=True, output_dtype=out_dtype)
            refs.append(r.cpu().to_torch_with_padded_shape())
            ttnn.deallocate(r)
            ttnn.deallocate(t)
    ttnn.synchronize_device(device)
    # Back to back, no host sync: input write, tilize, a device copy of its output enqueued right
    # behind it; the output buffer freed at once so the next launch re-allocates (usually) the same
    # L1 address, i.e. the next tilize overwrites what the copy just read.
    copies = []
    for i, x in enumerate(xs):
        t = ttnn.from_torch(x, dtype=in_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
        y = op.g6_tilize_with_zero_padding(t, **kwargs)
        copies.append(ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(t)
        if i < len(xs) - 1:
            ttnn.deallocate(y)
    # The last output read back directly as well (the readback is the next command after the copy).
    direct = y.cpu().to_torch_with_padded_shape()
    bad = []
    for i, (c, ref) in enumerate(zip(copies, refs)):
        got = c.cpu().to_torch_with_padded_shape()
        if tuple(got.shape) != tuple(ref.shape) or not torch.equal(_bits(got), _bits(ref)):
            nd = (_bits(got) != _bits(ref)).sum().item() if tuple(got.shape) == tuple(ref.shape) else -1
            bad.append((i, nd))
    if not torch.equal(_bits(direct), _bits(refs[-1])):
        bad.append(("direct", (_bits(direct) != _bits(refs[-1])).sum().item()))
    assert not bad, f"{variant} {case} {cell}: mismatching launches (index, differing elements): {bad}"


BENCH_LAUNCHES = int(os.environ.get("BENCH_LAUNCHES", "12"))


def test_bench(device):
    variant = os.environ.get("RSF_VARIANT", "baseline")
    case = os.environ.get("RSF_CASE", "ws_256x1024")
    assert pd.RSF_VARIANT == variant
    shape, mc = CASES[case]
    x = _input(shape, ttnn.bfloat16, 7)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
    kept = op.g6_tilize_with_zero_padding(t, use_multicore=True)
    ttnn.synchronize_device(device)
    for _ in range(BENCH_LAUNCHES - 1):
        y = op.g6_tilize_with_zero_padding(t, use_multicore=True)
        ttnn.synchronize_device(device)
        ttnn.deallocate(y)
    got = kept.cpu().to_torch_with_padded_shape()
    assert torch.equal(_bits(got), _bits(x)), f"{variant} {case}: bench output not bit-exact"
    print(f"RSF_BENCH variant={variant} case={case} launches={BENCH_LAUNCHES} OK", flush=True)
