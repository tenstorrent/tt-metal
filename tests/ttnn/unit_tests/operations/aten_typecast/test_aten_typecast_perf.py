# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf-measurement driver for aten_typecast (run under scripts/run_safe_pytest.sh --profile; this
checkout's script does not accept --no-py-zones).

One call per (shape, direction): device kernel time has no warm-up transient. Correctness is still asserted
(exact), so a profiled run cannot report a number for a wrong kernel; but the --profile wrapper masks the exit code,
so correctness is gated by the plain acceptance run, not this file.

A/B a knob over every case: ATEN_TYPECAST_PERF_KNOBS="RANGE_ORDER='page'" scripts/run_safe_pytest.sh --profile <this>.
"""

import ast
import os

import pytest
import torch
import ttnn

import ttnn.operations.aten_typecast.aten_typecast_program_descriptor as pd
from ttnn.operations.aten_typecast import aten_typecast


@pytest.fixture(autouse=True)
def _knob_overrides(monkeypatch):
    """Opt-in A/B of the program-descriptor knobs over this whole driver: ATEN_TYPECAST_PERF_KNOBS="NAME=value,..."
    (values are Python literals, e.g. RANGE_ORDER='page' or BANK_AFFINITY=False). Unset: the shipped knobs."""
    for item in filter(None, os.environ.get("ATEN_TYPECAST_PERF_KNOBS", "").split(",")):
        name, value = item.split("=", 1)
        assert hasattr(pd, name), f"unknown knob {name}"
        monkeypatch.setattr(pd, name, ast.literal_eval(value))


_TORCH = {"float32": torch.float32, "bfloat16": torch.bfloat16, "int32": torch.int32}
_TTNN = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16, "int32": ttnn.int32}

# Only cells of more than 32 tiles are measured (eval/prompts/perf_rules.txt); the decode calls (1, 1, 1024) and
# (1, 1, 16, 128) are 32 and 4 tiles, so they only have to pass the golden suite and are not timed here.
PERF_SHAPES = [
    pytest.param((1, 128, 3072), id="prefill_3072"),  # 384 tiles
    pytest.param((1, 128, 1024), id="prefill_1024"),  # 128 tiles
    pytest.param((1, 1, 2048, 2048), id="large_4096_tiles"),  # 4096 tiles, multi-block cores
]
DIRECTIONS = [("bfloat16", "float32"), ("float32", "bfloat16")]


@pytest.mark.parametrize("src,dst", DIRECTIONS, ids=[f"{s}-{d}" for s, d in DIRECTIONS])
@pytest.mark.parametrize("shape", PERF_SHAPES)
def test_aten_typecast_perf(device, shape, src, dst):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(_TORCH[src])
    tx = ttnn.from_torch(
        x, dtype=_TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = aten_typecast(tx, src=src, dst=dst)
    ttnn.synchronize_device(device)
    assert torch.equal(ttnn.to_torch(out).reshape(shape), x.to(_TORCH[dst]))


# Refinement 1 recipes (trunc, i2f, i2f + rne_bf16, int32 copy) at the golden pair-grid shape (2, 3, 64, 512), 192 tiles:
# the "one R1 recipe" entry of the R3 / R5 no-regression guard set.
R1_SHAPE = (2, 3, 64, 512)
R1_DIRECTIONS = [
    ("float32", "int32"),
    ("bfloat16", "int32"),
    ("int32", "float32"),
    ("int32", "bfloat16"),
    ("int32", "int32"),
]


@pytest.mark.parametrize("src,dst", R1_DIRECTIONS, ids=[f"{s}-{d}" for s, d in R1_DIRECTIONS])
def test_aten_typecast_perf_int32(device, src, dst):
    torch.manual_seed(0)
    if src == "int32":
        x = torch.randint(-(2**31), 2**31 - 1, R1_SHAPE, dtype=torch.int32)
    else:
        x = (torch.randn(R1_SHAPE, dtype=torch.float32) * 1000).to(_TORCH[src])
    tx = ttnn.from_torch(
        x, dtype=_TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = aten_typecast(tx, src=src, dst=dst)
    ttnn.synchronize_device(device)
    assert torch.equal(ttnn.to_torch(out).reshape(R1_SHAPE), x.to(_TORCH[dst]))


# Refinement 2 recipes at the same shape: one pair per new element (wrap*, trunc + wrap*, nonzero_f, nonzero_i) — the
# "one R2 recipe" entry of the R3 / R5 guard set. Holders: bool in BFLOAT16, the narrow integers and int64 in INT32.
R2_DIRECTIONS = [
    ("int32", "int16"),  # wrap16
    ("uint8", "int8"),  # wrap8
    ("float32", "int8"),  # trunc + wrap8
    ("bfloat16", "uint8"),  # trunc + wrapu8
    ("bfloat16", "bool"),  # nonzero_f
    ("int64", "bool"),  # nonzero_i
]
_R2_TORCH = {
    **_TORCH,
    "bool": torch.bool,
    "int64": torch.int64,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
}
_R2_HOLDER = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bool": torch.bfloat16,
    "int64": torch.int32,
    "int32": torch.int32,
    "int16": torch.int32,
    "int8": torch.int32,
    "uint8": torch.int32,
}
_R2_TTNN = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16, "bool": ttnn.bfloat16}


@pytest.mark.parametrize("src,dst", R2_DIRECTIONS, ids=[f"{s}-{d}" for s, d in R2_DIRECTIONS])
def test_aten_typecast_perf_r2(device, src, dst):
    torch.manual_seed(0)
    if src in ("int32", "int64"):
        x = torch.randint(-(2**31), 2**31 - 1, R1_SHAPE, dtype=torch.int64).to(_R2_TORCH[src])
    elif src == "uint8":
        x = torch.randint(0, 256, R1_SHAPE, dtype=torch.int64).to(torch.uint8)
    else:  # float -> narrow int stays inside the truncation's defined range; -> bool needs some zeros
        lo = -128 if dst == "int8" else 0
        x = (torch.rand(R1_SHAPE, dtype=torch.float32) * 255 + lo).to(_TORCH[src])
        if dst == "bool":
            x = torch.where(torch.rand(R1_SHAPE) < 0.25, torch.zeros_like(x), x)
    tx = ttnn.from_torch(
        x.to(_R2_HOLDER[src]),
        dtype=_R2_TTNN.get(src, ttnn.int32),
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = aten_typecast(tx, src=src, dst=dst)
    ttnn.synchronize_device(device)
    assert torch.equal(ttnn.to_torch(out).reshape(R1_SHAPE), x.to(_R2_TORCH[dst]).to(_R2_HOLDER[dst]))


# R3 guard set, the cells not covered above: the non-aligned (3, 50, 200) golden cell (42 tiles, one per core) and an
# L1-interleaved output at the prefill shape (writes to L1 banks instead of DRAM).
GUARD_CASES = [
    pytest.param((3, 50, 200), "int32", "bfloat16", ttnn.DRAM_MEMORY_CONFIG, id="non_aligned-int32-bfloat16"),
    pytest.param((3, 50, 200), "bfloat16", "float32", ttnn.DRAM_MEMORY_CONFIG, id="non_aligned-bfloat16-float32"),
    pytest.param((1, 128, 3072), "bfloat16", "float32", ttnn.L1_MEMORY_CONFIG, id="l1_out-bfloat16-float32"),
    pytest.param((1, 128, 3072), "float32", "bfloat16", ttnn.L1_MEMORY_CONFIG, id="l1_out-float32-bfloat16"),
]


@pytest.mark.parametrize("shape,src,dst,out_mem", GUARD_CASES)
def test_aten_typecast_perf_guard(device, shape, src, dst, out_mem):
    torch.manual_seed(0)
    if src == "int32":
        x = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    else:
        x = torch.randn(shape, dtype=torch.float32).to(_TORCH[src])
    tx = ttnn.from_torch(
        x, dtype=_TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = aten_typecast(tx, src=src, dst=dst, memory_config=out_mem)
    ttnn.synchronize_device(device)
    assert torch.equal(ttnn.to_torch(out).reshape(shape), x.to(_TORCH[dst]))


# Refinement 4 recipes (e4m3 on Float32 / Float16_b input, i2f + e4m3, and float8 as a bfloat16-holder source) at the
# pair-grid shape and the prefill width; compare with f32 -> bf16 (rne_bf16) at the same shapes.
R4_SHAPES = [pytest.param(R1_SHAPE, id="pair_grid_192"), pytest.param((1, 128, 3072), id="prefill_3072")]
R4_DIRECTIONS = [
    ("float32", "float8_e4m3fn"),
    ("bfloat16", "float8_e4m3fn"),
    ("int32", "float8_e4m3fn"),
    ("float8_e4m3fn", "float32"),
    ("float32", "bfloat16"),
]


@pytest.mark.parametrize("src,dst", R4_DIRECTIONS, ids=[f"{s}-{d}" for s, d in R4_DIRECTIONS])
@pytest.mark.parametrize("shape", R4_SHAPES)
def test_aten_typecast_perf_r4(device, shape, src, dst):
    torch.manual_seed(0)
    if src == "int32":
        x = torch.randint(-464, 465, shape, dtype=torch.int32)
    elif src == "float8_e4m3fn":
        x = torch.randn(shape).mul(64).to(torch.float8_e4m3fn)
    else:
        x = (torch.randn(shape) * 64).clamp(-464, 464).to(_TORCH[src])
    holder = torch.bfloat16 if src == "float8_e4m3fn" else _TORCH[src]
    tx = ttnn.from_torch(
        x.to(holder),
        dtype=ttnn.bfloat16 if src == "float8_e4m3fn" else _TTNN[src],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = aten_typecast(tx, src=src, dst=dst)
    ttnn.synchronize_device(device)
    expected = x.to(torch.float8_e4m3fn if dst == "float8_e4m3fn" else _TORCH[dst])
    expected = expected.to(torch.bfloat16) if dst == "float8_e4m3fn" else expected
    assert torch.equal(ttnn.to_torch(out).reshape(shape), expected)
