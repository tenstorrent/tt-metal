# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1.8 (OWNER 2026-12-01; brought to model_bringup by MB.P9): the last Python-built program that ran through the
prepared-program mechanism on model_bringup's shipped path (the load-time zero fill), against its Python program. Op
level on the resident runner's held mesh (no model load). (The batching branch's stamp cases, tt/gather_hide.Stamps,
have no counterpart here: no gather-hide regions on model_bringup.)

    zero_<geo>           tt/served.zero_fill (alloc_served's ND-sharded served slabs, uint8 fp8 index rows, bf16 rows):
                         native side = main's DRAMZeroFill.op (the whole grid, the Galaxy default since P1.4), the
                         Python program = the capped-form descriptor of the route before (served._zero_fill_capped on
                         the whole grid) through ttnn.generic_op / ttnn.bringup.prepared_program.generic_op (the route
                         before) while that exists. Every page of every chip zero, both routes, from random bytes.

Per case: p18_mismatch_<case> (0 = the checks above hold / the bytes equal), p18_repeat_<case> (0: the native route
again on fresh buffers gives the same result), p18_cache_growth_<case> (program-cache entries added by native calls
after warm-up with new values / on fresh buffers), p18_host_us_<route>_<case> (a warm call, median of rounds).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/native/test_native_p18.py"
"""

from __future__ import annotations

import statistics
import time

import pytest
import torch

import ttnn
from models.demos.common.bringup.core.metrics import record
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh, 0 model loads)
BATCH_LAYERS = "none"  # (F309: no model)
HOST_ITERS = 40
HOST_ROUNDS = 5
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _host_us(mesh, fn, iters=HOST_ITERS) -> float:
    fn()
    ttnn.synchronize_device(mesh)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    ttnn.synchronize_device(mesh)
    return (t1 - t0) / iters * 1e6


def _rounds(mesh, routes: dict) -> dict:
    us = {k: [] for k in routes}
    for _ in range(HOST_ROUNDS):
        for k, fn in routes.items():
            us[k].append(_host_us(mesh, fn))
    return {k: round(statistics.median(v), 1) for k, v in us.items()}


def _chips(t) -> list:
    return [ttnn.to_torch(d).contiguous().view(torch.uint8).reshape(-1) for d in ttnn.get_device_tensors(t)]


def _has_prepared() -> bool:
    try:
        ttnn.bringup.prepare_program  # noqa: B018
    except AttributeError:
        return False
    return "removed" not in (getattr(ttnn.bringup.prepare_program, "__doc__", "") or "")


# ------------------------------------------------------------------------------------------------------- zero fill
def _served(mesh, width, rows, shard_rows, dtype, gen=None):
    """alloc_served's layout ([1, 1, rows, width] ROW_MAJOR, DRAM ND-sharded round-robin over the banks); ``gen``:
    filled with random non-zero bytes (each chip its own), else allocated only."""
    from models.demos.common.prefill.runners.migration import get_num_dram_banks

    banks = get_num_dram_banks(mesh)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(b, 0), ttnn.CoreCoord(b, 0)) for b in range(banks)])
    spec = ttnn.NdShardSpec(
        shard_shape=[1, 1, shard_rows, width],
        grid=grid,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    )
    mc = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM, nd_shard_spec=spec)
    if gen is None:
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, width]), dtype, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)
    n = mesh.get_num_devices()
    if dtype == ttnn.uint8:
        h = torch.randint(1, 256, (n, 1, rows, width), generator=gen, dtype=torch.int64).to(torch.uint8)
    else:
        h = (torch.rand(n, 1, rows, width, generator=gen) + 0.5).to(torch.bfloat16)
    return ttnn.from_torch(
        h,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=mc,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def _zero_case(mesh, width, rows, shard_rows, dtype) -> dict:
    from models.demos.deepseek_v41_flash_d_p.tt import served

    gen = torch.Generator().manual_seed(18)
    grid = mesh.compute_with_storage_grid_size()

    def capped_md(t):  # the route before: served._zero_fill_capped's descriptor on the whole grid
        captured = {}
        real = ttnn.generic_op

        def grab(io, md):
            captured["md"] = md

        ttnn.generic_op = grab
        try:
            served._zero_fill_capped(t, grid)
        finally:
            ttnn.generic_op = real
        return captured["md"]

    def native(t):
        served.zero_fill(t)

    bad = 0
    outs = {}
    for route in ("native", "python_generic"):
        t = _served(mesh, width, rows, shard_rows, dtype, gen)
        if route == "native":
            native(t)
        else:
            ttnn.generic_op([t, t], capped_md(t))
        outs[route] = _chips(t)
        bad += sum(int(c.count_nonzero()) for c in outs[route])
        ttnn.deallocate(t)
    # repeat: native again on a fresh buffer
    t = _served(mesh, width, rows, shard_rows, dtype, gen)
    native(t)
    rep = sum(int(c.count_nonzero()) for c in _chips(t))
    ttnn.deallocate(t)
    # cache growth on fresh buffers (an allocation shifted in between)
    keep = []
    t = _served(mesh, width, rows, shard_rows, dtype)
    native(t)
    ttnn.synchronize_device(mesh)
    e0 = mesh.num_program_cache_entries()
    for _ in range(4):
        keep.append(
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 1024]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mesh, DRAM)
        )
        t2 = _served(mesh, width, rows, shard_rows, dtype)
        native(t2)
        keep.append(t2)
    ttnn.synchronize_device(mesh)
    growth = mesh.num_program_cache_entries() - e0
    md = capped_md(t)
    routes = {"native": lambda: native(t), "python_generic": lambda: ttnn.generic_op([t, t], md)}
    if _has_prepared():
        from ttnn.bringup.prepared_program import generic_op as prepared_generic_op

        routes["python_prepared"] = lambda: prepared_generic_op([t, t], md)
    host = _rounds(mesh, routes)
    for x in keep + [t]:
        ttnn.deallocate(x)
    return {"mismatch": float(bad), "repeat": float(rep), "growth": growth, "host": host}


@mesh_parametrize(timeout_s=1200)
def test_native_p18(mesh_device):
    mesh = mesh_device
    if mesh is None or mesh.get_num_devices() < 2:
        pytest.skip("device test on a mesh of at least two chips")
    cases = {
        # alloc_served's slabs (tt/attention.py window snapshot 128 x 512 bf16, tt/compressor.py 192-byte fp8 rows)
        "zero_snap_bf16": lambda: _zero_case(mesh, 512, 128, 32, ttnn.bfloat16),
        "zero_rows_u8": lambda: _zero_case(mesh, 192, 4096, 16, ttnn.uint8),
    }
    res = {}
    for name, fn in cases.items():
        r = res[name] = fn()
        record(f"p18_mismatch_{name}", r["mismatch"])
        record(f"p18_repeat_{name}", r["repeat"])
        record(f"p18_cache_growth_{name}", r["growth"])
        for route, us in r["host"].items():
            record(f"p18_host_us_{route}_{name}", us)
        print(f"[p18] {name}: {r}", flush=True)
    bad = {
        c: (r["mismatch"], r["repeat"], r["growth"])
        for c, r in res.items()
        if (r["mismatch"], r["repeat"], r["growth"]) != (0.0, 0.0, 0)
    }
    assert not bad, f"(mismatch, repeat, cache growth) off: {bad}"
