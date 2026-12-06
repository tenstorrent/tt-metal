# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Profiling driver for g6_zeros_like on the production cases (run with run_safe_pytest.sh --profile).

Correctness lives in test_g6_zeros_like.py; this file only issues the calls the profiler measures.
"""

import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_zeros_like.g6_zeros_like import _device_zeros_like
from ttnn.operations.g6_zeros_like import g6_zeros_like
from ttnn.operations.g6_zeros_like import g6_zeros_like_program_descriptor as pd

PROFILE_CALLS = 12


@pytest.mark.parametrize("with_optional_tensor", [False, True], ids=["new_output", "into_optional"])
@pytest.mark.parametrize(
    "shape,dtype,torch_dtype",
    [
        pytest.param((1, 12, 128, 128), ttnn.float32, torch.float32, id="float32"),
        pytest.param((5, 1, 32, 256), ttnn.bfloat8_b, torch.bfloat16, id="bfloat8_b"),
    ],
)
def test_profile(device, shape, dtype, torch_dtype, with_optional_tensor):
    """Production calls at the shipped knob values; PROFILE_CALLS samples per case."""
    x = ttnn.from_torch(
        torch.zeros(shape, dtype=torch_dtype),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    target = ttnn.allocate_tensor_on_device(x.spec, device) if with_optional_tensor else None
    for _ in range(PROFILE_CALLS):
        out = g6_zeros_like(x, optional_tensor=target)
        ttnn.synchronize_device(device)
        if target is None:
            ttnn.deallocate(out)
    ttnn.ReadDeviceProfiler(device)


@pytest.mark.parametrize("row_wise", [False, True], ids=["col", "row"])
@pytest.mark.parametrize("num_cores_cap", [None, 96, 64, 48, 32, 24, 16, 8], ids=lambda c: f"cap{c}")
def test_profile_core_knobs_fp32(device, monkeypatch, num_cores_cap, row_wise):
    """Grid-synchronization and placement lamps: same kernel, host knobs only."""
    monkeypatch.setattr(pd, "NUM_CORES_CAP", num_cores_cap)
    monkeypatch.setattr(pd, "ROW_WISE", row_wise)
    shape = (1, 12, 128, 128)
    x = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for _ in range(3):
        out = g6_zeros_like(x)
        ttnn.synchronize_device(device)
        ttnn.deallocate(out)
    ttnn.ReadDeviceProfiler(device)


@pytest.mark.parametrize("noc", [ttnn.NOC.NOC_1, ttnn.NOC.NOC_0], ids=["noc1", "noc0"])
def test_profile_writer_noc_fp32(device, monkeypatch, noc):
    """Placement lamp: the same writer on either NoC."""
    monkeypatch.setattr(pd, "WRITER_NOC", noc)
    shape = (1, 12, 128, 128)
    x = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for _ in range(5):
        out = g6_zeros_like(x)
        ttnn.synchronize_device(device)
        ttnn.deallocate(out)
    ttnn.ReadDeviceProfiler(device)


@pytest.mark.parametrize("row_wise", [False, True], ids=["col", "row"])
@pytest.mark.parametrize("num_cores_cap", [None, 20, 8], ids=lambda c: f"cap{c}")
def test_profile_core_knobs_bf8(device, monkeypatch, num_cores_cap, row_wise):
    """Grid-synchronization and placement lamps on the bfloat8_b production case (P = 40)."""
    monkeypatch.setattr(pd, "NUM_CORES_CAP", num_cores_cap)
    monkeypatch.setattr(pd, "ROW_WISE", row_wise)
    shape = (5, 1, 32, 256)
    x = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for _ in range(5):
        out = g6_zeros_like(x)
        ttnn.synchronize_device(device)
        ttnn.deallocate(out)
    ttnn.ReadDeviceProfiler(device)


SWEEP_CALLS = PROFILE_CALLS
SWEEP_ORDER_FILE = "generated/g6_zeros_like_sweep_order.txt"


def _sweep(device, request, shape, dtype, torch_dtype):
    x = ttnn.from_torch(
        torch.zeros(shape, dtype=torch_dtype),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for _ in range(SWEEP_CALLS):
        out = g6_zeros_like(x)
        ttnn.synchronize_device(device)
        ttnn.deallocate(out)
    ttnn.ReadDeviceProfiler(device)
    # Profiler rows come out in call order; this file maps each block of SWEEP_CALLS rows to its config.
    os.makedirs(os.path.dirname(SWEEP_ORDER_FILE), exist_ok=True)
    with open(SWEEP_ORDER_FILE, "a") as f:
        f.write(f"{request.node.callspec.id} {SWEEP_CALLS}\n")


@pytest.mark.parametrize("scratch_pages", [1, 4], ids=lambda s: f"scratch{s}")
@pytest.mark.parametrize("row_wise", [False, True], ids=["col", "row"])
@pytest.mark.parametrize("num_cores_cap", [None, 90, 80, 70, 64, 16], ids=lambda c: f"cap{c}")
@pytest.mark.parametrize(
    "regime,assignment",
    [
        ("page_split_local_zero", "bank_major"),
        ("bank_run_coalesced", "bank_major"),
        ("bank_run_coalesced", "stagger"),
        ("bank_run_coalesced", "nearest"),
        ("bank_run_coalesced", "segment_rows"),
    ],
    ids=["page_split", "bank_major", "stagger", "nearest", "segment_rows"],
)
def test_profile_write_stream_fp32(
    device, monkeypatch, request, regime, assignment, num_cores_cap, row_wise, scratch_pages
):
    """Write-stream lamps on the perf-flagged shape: regime, bank assignment, core count, placement, transfer size."""
    monkeypatch.setattr(pd, "REGIME", regime)
    monkeypatch.setattr(pd, "BANK_ASSIGNMENT", assignment)
    monkeypatch.setattr(pd, "NUM_CORES_CAP", num_cores_cap)
    monkeypatch.setattr(pd, "ROW_WISE", row_wise)
    monkeypatch.setattr(pd, "ZERO_SCRATCH_PAGES", scratch_pages)
    _sweep(device, request, (1, 12, 128, 128), ttnn.float32, torch.float32)


@pytest.mark.parametrize("row_wise", [False, True], ids=["col", "row"])
@pytest.mark.parametrize("num_cores_cap", [None, 20, 8], ids=lambda c: f"cap{c}")
@pytest.mark.parametrize(
    "regime,assignment",
    [
        ("page_split_local_zero", "segment_rows"),
        ("bank_run_coalesced", "bank_major"),
        ("bank_run_coalesced", "segment_rows"),
    ],
    ids=["page_split", "bank_major", "segment_rows"],
)
def test_profile_write_stream_bf8(device, monkeypatch, request, regime, assignment, num_cores_cap, row_wise):
    """Guard for the write-stream knobs on the bfloat8_b production case (P = 40 < grid)."""
    monkeypatch.setattr(pd, "REGIME", regime)
    monkeypatch.setattr(pd, "BANK_ASSIGNMENT", assignment)
    monkeypatch.setattr(pd, "NUM_CORES_CAP", num_cores_cap)
    monkeypatch.setattr(pd, "ROW_WISE", row_wise)
    _sweep(device, request, (5, 1, 32, 256), ttnn.bfloat8_b, torch.bfloat16)


@pytest.mark.parametrize("num_cores_cap", [80, 64, 48, 32, 110], ids=lambda c: f"cap{c}")
@pytest.mark.parametrize("head_pages", [0, 1, 2, None], ids=lambda h: f"head{h}")
def test_profile_fixed_cost_fp32(device, monkeypatch, request, head_pages, num_cores_cap):
    """Per-core fixed-cost lamps on the perf-flagged shape: MEM_ZEROS head size x core count."""
    monkeypatch.setattr(pd, "MEM_ZEROS_HEAD_PAGES", head_pages)
    monkeypatch.setattr(pd, "NUM_CORES_CAP", num_cores_cap)
    _sweep(device, request, (1, 12, 128, 128), ttnn.float32, torch.float32)


@pytest.mark.parametrize("head_pages", [0, None], ids=lambda h: f"head{h}")
def test_profile_fixed_cost_bf8(device, monkeypatch, request, head_pages):
    """Guard for the MEM_ZEROS head on the bfloat8_b production case (page split, 1 page per core)."""
    monkeypatch.setattr(pd, "MEM_ZEROS_HEAD_PAGES", head_pages)
    _sweep(device, request, (5, 1, 32, 256), ttnn.bfloat8_b, torch.bfloat16)


@pytest.mark.parametrize("head_pages", [0, 2, None], ids=lambda h: f"head{h}")
@pytest.mark.parametrize("shape", [(1, 48, 128, 128), (4, 48, 128, 128)], ids=["p768", "p3072"])
def test_profile_head_long_runs_fp32(device, monkeypatch, request, shape, head_pages):
    """MEM_ZEROS head on ranges longer than the production ones (10 and 38 pages per core)."""
    monkeypatch.setattr(pd, "MEM_ZEROS_HEAD_PAGES", head_pages)
    _sweep(device, request, shape, ttnn.float32, torch.float32)


# Refinement 4: the forms the TILE-only gate refused, each timed against stock ttnn.zeros_like in the same
# profiler session. Per form the calls alternate ours / stock, so the CSV rows pair up by OP CODE.
_VS_STOCK_FORMS = {
    # Qwen cases 2244 / 2246: the model's ROW_MAJOR form.
    "rm_bf16_1x3x2560_dram": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    "rm_bf16_1x3x2560_l1": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    "rm_fp32_1x12x128x128_dram": ((1, 12, 128, 128), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    "rm_bf16_1x12x128x128_l1": ((1, 12, 128, 128), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    "tile_fp32_1x12x128x128_l1": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    "tile_fp32_1x12x128x128_dram": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
}


@pytest.mark.parametrize("form", list(_VS_STOCK_FORMS))
def test_profile_vs_stock(device, form):
    shape, dtype, layout, memory_config = _VS_STOCK_FORMS[form]
    x = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.float32), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )
    for _ in range(PROFILE_CALLS):
        for fn in (g6_zeros_like, ttnn.zeros_like):
            out = fn(x)
            ttnn.synchronize_device(device)
            ttnn.deallocate(out)
    ttnn.ReadDeviceProfiler(device)


@pytest.mark.parametrize("head_pages", [2, 8, 16], ids=lambda h: f"head{h}")
@pytest.mark.parametrize("chunk_floor", [0, 4096, 8192], ids=lambda c: f"floor{c}")
def test_profile_rm_bank_run_chunks(device, monkeypatch, chunk_floor, head_pages):
    """Refinement 4 lamp: bank-run chunk floor x MEM_ZEROS head on ROW_MAJOR float32 (512 B row pages)."""
    monkeypatch.setattr(pd, "MIN_BANK_RUN_CHUNK_BYTES", chunk_floor)
    monkeypatch.setattr(pd, "MEM_ZEROS_HEAD_PAGES", head_pages)
    x = ttnn.from_torch(
        torch.zeros((1, 12, 128, 128), dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for _ in range(PROFILE_CALLS):
        out = _device_zeros_like(x)  # ROW_MAJOR: public entry is host-written since R5
        ttnn.synchronize_device(device)
        ttnn.deallocate(out)
    ttnn.ReadDeviceProfiler(device)


# Refinement 6: the ttnn unit-test call forms on which native launches a device program (so does this op), each
# timed against stock in the same session, calls alternating ours / stock.
_TTNN_CALL_PROGRAM_FORMS = [
    "rank0_fp32",
    "rank1_fp32",
    "rank7_bf16",
    "unaligned_1x1x20x16_bf16",
    "unaligned_33x35x37_fp32",
    "unaligned_7x13x129x33_fp32",
    "unaligned_2x3x5x33x128_fp32",
    "unaligned_5x2x3x5x33x128_bf16",
    "unaligned_1x4736_fp32",
    "unaligned_1x2048x1x64_bf16",
    "bf16_to_bf8b",
    "tile_to_l1",
]


@pytest.mark.parametrize("case", _TTNN_CALL_PROGRAM_FORMS)
def test_profile_ttnn_calls_vs_stock(device, case):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "_g6zl_ttnn_calls", Path(__file__).with_name("test_g6_zeros_like_ttnn_calls.py")
    )
    calls_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(calls_module)
    CALLS = calls_module.CALLS

    shape, dtype, layout, kwargs = CALLS[case]
    torch_dtype = torch.int32 if dtype in (ttnn.uint16, ttnn.uint32, ttnn.int32) else torch.float32
    x = ttnn.from_torch(torch.zeros(shape, dtype=torch_dtype), dtype=dtype, layout=layout, device=device)
    for _ in range(PROFILE_CALLS):
        for fn in (g6_zeros_like, ttnn.zeros_like):
            out = fn(x, **kwargs)
            ttnn.synchronize_device(device)
            ttnn.deallocate(out)
    ttnn.ReadDeviceProfiler(device)


# Refinement 7: the forms stock fills on the host (no program) and this op now writes with one device program.
# Host time per call (median of AB_CALLS, sync after each call, i.e. call-to-done) and programs per call for
# ours and stock; under --profile the device kernel duration of ours lands in the ops CSV (stock has none).
AB_CALLS = 50
_HS8 = lambda shape: ttnn.create_sharded_memory_config(  # noqa: E731
    shape, core_grid=ttnn.CoreGrid(y=1, x=8), strategy=ttnn.ShardStrategy.HEIGHT
)
HOST_WRITTEN_FORMS = {
    # Qwen 2244 / 2246.
    "qwen_rm_bf16_1x3x2560_dram": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}),
    "rm_fp32_1x12x128x128_dram": ((1, 12, 128, 128), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}),
    "tile_bf16_to_uint16_1x1x32x64": (
        (1, 1, 32, 64),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        ttnn.DRAM_MEMORY_CONFIG,
        dict(dtype=ttnn.uint16),
    ),
    "tile_bf16_to_bf4b_64x64": (
        (64, 64),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        ttnn.DRAM_MEMORY_CONFIG,
        dict(dtype=ttnn.bfloat4_b),
    ),
    "tile_fp32_hs_l1_1x12x128x128": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, _HS8((1, 12, 128, 128)), {}),
}


def _host_us_per_call(device, fn):
    import time

    out = fn()  # compile / warm caches
    ttnn.synchronize_device(device)
    samples = []
    for _ in range(AB_CALLS):
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(device)
        samples.append((time.perf_counter() - t0) * 1e6)
    samples.sort()
    return samples[len(samples) // 2]


@pytest.mark.parametrize("with_optional_tensor", [False, True], ids=["new_output", "into_optional"])
@pytest.mark.parametrize("form", list(HOST_WRITTEN_FORMS))
def test_ab_host_written_forms_vs_stock(device, form, with_optional_tensor):
    shape, dtype, layout, memory_config, kwargs = HOST_WRITTEN_FORMS[form]
    x = ttnn.from_torch(torch.ones(shape), dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    out_dtype = kwargs.get("dtype", dtype)
    target = (
        ttnn.from_torch(torch.ones(shape), dtype=out_dtype, layout=layout, device=device, memory_config=memory_config)
        if with_optional_tensor
        else None
    )
    results = {}
    for side, fn in (("ours", g6_zeros_like), ("stock", ttnn.zeros_like)):
        call = lambda: fn(x, optional_tensor=target, **kwargs)  # noqa: E731
        ttnn.synchronize_device(device)
        device.clear_program_cache()
        call()
        ttnn.synchronize_device(device)
        programs = device.num_program_cache_entries()
        results[side] = (programs, _host_us_per_call(device, call))
    line = (
        f"AB {form} {'optional' if with_optional_tensor else 'new'}: "
        f"ours {results['ours'][0]} prog {results['ours'][1]:.1f} us | stock {results['stock'][0]} prog {results['stock'][1]:.1f} us"
    )
    print(line)
    os.makedirs("generated", exist_ok=True)
    with open("generated/g6_zeros_like_r7_ab.txt", "a") as f:
        f.write(line + "\n")
    ttnn.ReadDeviceProfiler(device)
