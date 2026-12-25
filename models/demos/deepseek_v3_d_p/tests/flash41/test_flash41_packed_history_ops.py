# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Native packed-history operations at the Flash SC1 serving geometry."""

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.realtime import dispatch_median_ns
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from tt_py_test_utils_common.flash_sdpa_fixture import flash_step
from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler
from tt_py_test_utils_common.utility_functions import skip_with_llk_assert, skip_with_watcher

# One module-scoped Galaxy. Each SPMD dispatch must report all 32 chips.
pytestmark = pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4")
ROWS = 2560
PACKED_BYTES = 320
BF16_BYTES = 1024
DRAM_BYTES_PER_NS = 512  # Blackhole per-chip decimal bandwidth (ttnn/core/operation.cpp).
MARGIN = 0.05
# Blackhole Galaxy, b06u08, 2026-12-24. Median of ten per-dispatch maxima over 32 chips
# after a same-session warmup. Each gate retains a two-sided ±5% band.
REFERENCE_NS = {"pack": 202_369, "stage": 3_218, "direct": 388_865, "staged": 365_888}


@pytest.fixture(scope="module")
def mesh():
    if ttnn.get_num_devices() != 32:
        pytest.skip("Flash packed-history qualification requires a Blackhole Galaxy")
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
    try:
        device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(8, 4))
        try:
            yield device
        finally:
            ttnn.close_mesh_device(device)
    finally:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _check_time(name, measured_ns, floors_ns):
    resource = max(floors_ns, key=floors_ns.get)
    logger.info(
        "{}: measured {:.0f} ns, floors ns {}, fractions of peak {}, modeled full-overlap limit {}, actual bottleneck unverified, CCL 0 B",
        name,
        measured_ns,
        floors_ns,
        {k: round(v / measured_ns, 3) for k, v in floors_ns.items()},
        resource,
    )
    expected = REFERENCE_NS[name]
    lower, upper = expected * (1 - MARGIN), expected * (1 + MARGIN)
    assert lower <= measured_ns <= upper, f"{name}: measured {measured_ns:.0f} ns outside [{lower:.0f}, {upper:.0f}] ns"


def _tiled_bytes(tensor):
    # BF16 represents every UINT8 exactly; the shared comparison operates on tiled tensors.
    return ttnn.to_layout(ttnn.typecast(tensor, ttnn.bfloat16), ttnn.TILE_LAYOUT)


def _determinism(mesh, step):
    # The trace checker copies captured results into preallocated buffers.
    result = step()
    for tensor in result if isinstance(result, tuple) else (result,):
        ttnn.copy(tensor, ttnn.empty_like(tensor))
    return check_determinism(mesh, step, lambda: TracedStep(mesh, step))


@pytest.fixture
def pack(mesh):
    values = torch.randn(1, 1, ROWS, 512, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(41))
    source = ttnn.from_torch(values, device=mesh)
    return lambda: ttnn.experimental.deepseek_prefill.pack_flash_bfp4_rows(source)


def test_pack_flash_bfp4_rows_is_deterministic(mesh, pack):
    error = _determinism(mesh, lambda: _tiled_bytes(pack()))
    assert error is None, error


@pytest.mark.requires_host_iommu
@skip_with_watcher("Watcher changes device timing")
@skip_with_llk_assert("LLK asserts change device timing")
def test_pack_flash_bfp4_rows_performance(mesh, pack):
    require_realtime_profiler("Flash row packing")
    measured = dispatch_median_ns(mesh, pack, "dataflow/pack_flash_bfp4_rows.cpp", batch_size=10)
    grid = mesh.compute_with_storage_grid_size()
    workers = min((ROWS + 1) // 2, grid.x * grid.y)
    # Two RV processors/core split the rows. Scalar pack_row reads each BF16 element twice
    # (exponent max and quantization). At most one scalar load per processor per 1.35 GHz cycle.
    # Omit bit operations, stores, barriers and DRAM stalls from the RV lower bound.
    _check_time(
        "pack",
        measured,
        {
            "DRAM": ROWS * (BF16_BYTES + PACKED_BYTES) / DRAM_BYTES_PER_NS,
            "RV scalar loads": 2 * ROWS * 512 / (2 * workers * 1.35),
        },
    )


@pytest.fixture
def history_stage(mesh):
    # Resume after 512 old pairs and stage the next full 2560. All 32 chips own 96 rows.
    cap = 3072
    record = ttnn.from_torch(torch.tensor([0, 1024, 6144]).reshape(1, 1, 1, 3), device=mesh, dtype=ttnn.uint32)
    data = torch.randint(
        0, 256, (1, 1, ROWS, PACKED_BYTES), dtype=torch.uint8, generator=torch.Generator().manual_seed(42)
    )
    incoming = ttnn.from_torch(data, device=mesh)
    seed = ttnn.from_torch(torch.full((1, 1, 96, PACKED_BYTES), 25, dtype=torch.uint8), device=mesh)
    prefix_seed = ttnn.from_torch(torch.zeros(1, 1, 1, 1, dtype=torch.int32), device=mesh, dtype=ttnn.uint32)

    def outputs():
        return ttnn.clone(seed), ttnn.clone(seed), ttnn.clone(prefix_seed)

    def run(storage, live, prefix):
        return ttnn.experimental.deepseek_prefill.stage_flash_history(record, incoming, storage, live, prefix, cap)

    return run, outputs


def test_stage_flash_history_is_deterministic(mesh, history_stage):
    run, outputs = history_stage

    def snapshot():
        storage, live, prefix = outputs()
        run(storage, live, prefix)
        # FP32 represents every valid pair bound exactly (the API caps capacity at 2**24).
        bound = ttnn.to_layout(ttnn.typecast(prefix, ttnn.float32), ttnn.TILE_LAYOUT)
        return _tiled_bytes(storage), _tiled_bytes(live), bound

    error = _determinism(mesh, snapshot)
    assert error is None, error


@pytest.mark.requires_host_iommu
@skip_with_watcher("Watcher changes device timing")
@skip_with_llk_assert("LLK asserts change device timing")
def test_stage_flash_history_performance(mesh, history_stage):
    require_realtime_profiler("Flash packed history staging")
    run, outputs = history_stage
    dest = outputs()
    measured = dispatch_median_ns(
        mesh, lambda: run(*dest), "flash_cache/device/kernels/dataflow/history.cpp", batch_size=10
    )
    # The busiest chips have 96 new rows. Read each once, write both live and persistent
    # destinations. All 32 workers read the 12-byte record and one writes the 4-byte prefix.
    dram_bytes = 96 * 3 * PACKED_BYTES + 32 * 12 + 4
    _check_time("stage", measured, {"DRAM": dram_bytes / DRAM_BYTES_PER_NS})


@pytest.fixture(params=[False, True], ids=["direct", "staged"])
def attention(mesh, request):
    return request.param, flash_step(mesh, packed=True, stage=request.param)


def test_sparse_sdpa_two_source_packed_is_deterministic(mesh, attention):
    _, (run, _, _) = attention
    error = _determinism(mesh, lambda: ttnn.to_layout(run(), ttnn.TILE_LAYOUT))
    assert error is None, error


@pytest.mark.requires_host_iommu
@skip_with_watcher("Watcher changes device timing")
@skip_with_llk_assert("LLK asserts change device timing")
def test_sparse_sdpa_two_source_packed_performance(mesh, attention):
    require_realtime_profiler("Flash packed two-source SDPA")
    staged, (run, shape, ids) = attention
    measured = dispatch_median_ns(mesh, run, "compute/sparse_sdpa_compute.cpp", batch_size=10)
    _, heads, queries, width = shape
    windows, history = ids[:, :128], ids[:, 128:]
    grid = mesh.compute_with_storage_grid_size()
    flops = 4 * heads * ids.numel() * width  # QK and PV, K/V share the same row.
    fixed = 2 * queries * heads * BF16_BYTES + 4 * ids.numel() + 2 * heads
    minimum = fixed + windows.unique().numel() * BF16_BYTES + history.unique().numel() * PACKED_BYTES
    gather = fixed + windows.numel() * BF16_BYTES + history.numel() * PACKED_BYTES
    logger.info(
        "Packed SDPA: {} FLOP, compulsory {} B; no-inter-query-reuse gather scenario {} B", flops, minimum, gather
    )
    # Optimistic HiFi4 matrix peak at 1.35 GHz with perfect overlap. Excludes softmax,
    # unpack, L1 staging/NoC and reductions; their throughputs are unmeasured.
    _check_time(
        "staged" if staged else "direct",
        measured,
        {
            "DRAM unique KV": minimum / DRAM_BYTES_PER_NS,
            "HiFi4 matrix": flops / (grid.x * grid.y * 1024 * 1.35),
        },
    )
