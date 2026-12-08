# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Realtime-profiler coverage for the fused DSA ring indexer.

This is a per-TP-lane proxy for GLM-5.3: the production 8x4 Galaxy mesh has an
8-rank SP ring and TP=4. Its 5120-token chunk makes a 640-row SP slab, which
the model splits over TP before the fused op, yielding 160 query rows and all
32 indexer heads on every physical chip. QuietBox (4x1) and LoudBox (8x1)
cannot represent the TP dimension, so this test retains their complete physical
SP rings and measures one such post-TP lane per chip. The 55K and 512K
key-cache lengths cover the normal production prefix and the long-context
transport/score regime.

Run (requires an IOMMU-enabled Blackhole runner):
    scripts/run_safe_pytest.sh \\
        tests/ttnn/nightly/unit_tests/operations/experimental/indexer_score/test_ring_indexer_score_dsa_perf.py -s
"""

import math
import statistics

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tt.mla.mla_config import get_indexer_key_chunk
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache
from tests.ttnn.nightly.unit_tests.operations.experimental.indexer_score.test_indexer_score import to_device
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program_merged, require_realtime_profiler
from tests.ttnn.nightly.unit_tests.operations.experimental.indexer_score.test_indexer_score import (
    _global_inputs,
    _to_slab,
    glx_config,
)

# 55 Ki tokens is the GLM chunked-prefill width (50 Ki history + 5 Ki chunk).
# 512 Ki is the long-context target; both are tile-aligned.
GLM53_GLOBAL_CHUNK = 5120
GLM53_SP = 8
GLM53_TP = 4
GLM53_Q_PER_SP_RANK = GLM53_GLOBAL_CHUNK // GLM53_SP
GLM53_Q_PER_CHIP = GLM53_Q_PER_SP_RANK // GLM53_TP
GLM53_KV_55K = 56320
GLM53_KV_512K = 512 * 1024
GLM53_INDEX_HEADS = GLM53Config.INDEX_N_HEADS
GLM53_INDEX_DIM = GLM53Config.INDEX_HEAD_DIM
# The runtime requires a whole 5120-token global chunk. Keep the largest legal
# cache no greater than GLM-5.3's advertised 1 Mi position limit.
GLM53_K_CACHE_CAPACITY = GLM53Config.MAX_POSITION_EMBEDDINGS // GLM53_GLOBAL_CHUNK * GLM53_GLOBAL_CHUNK
GLM53_INDEX_CACHE_SLOTS = sum(indexer_type == "full" for indexer_type in GLM53Config.indexer_types())
GLM53_INDEX_CACHE_SLOT = GLM53_INDEX_CACHE_SLOTS - 1

RING_PERF_CASES = (
    pytest.param(GLM53_KV_55K, "scalar", id="scalar-55k"),
    pytest.param(GLM53_KV_512K, "scalar", id="scalar-512k"),
    pytest.param(GLM53_KV_512K, "metadata", id="metadata-512k"),
)
GLM53_K_CHUNK = get_indexer_key_chunk(GLM53_INDEX_HEADS)

# Do not measure a logical subset of another box: bandwidth and torus routing are
# properties of the complete physical box.  The unmatched shape skips, leaving
# 4x1 on QuietBox and 8x1 on LoudBox.
RING_PERF_MESHES = ((4, 1), (8, 1))
RING_PERF_MESH_IDS = ("quietbox_4x1", "loudbox_8x1")
# The 14 KiB router limit carries 13 complete 1088-byte BFP8 tile pages
# (14144 bytes); the remaining 192 bytes cannot hold another complete page.
RING_INDEXER_FABRIC_PAYLOAD_BYTES = 14 * 1024


def _ring_indexer_fabric_router_config():
    config = ttnn.FabricRouterConfig()
    config.max_packet_payload_size_bytes = RING_INDEXER_FABRIC_PAYLOAD_BYTES
    return config


# Match the indexer_score perf gate: expected FPU utilization is compared with
# a symmetric relative band. These are warm trace-replay realtime-profiler
# baselines taken on the complete physical boxes.  A value is deliberately per
# SKU: the proxy retains the box's actual fabric path rather than treating a 4x1
# subset of an 8x1 box as equivalent. The current values are those box baselines
# scaled by the Galaxy packer-gate gain; re-measure them on the boxes.
RING_INDEXER_PERF_MARGIN = 0.02
RING_INDEXER_PERF_REPLAYS = 3
RING_INDEXER_EXPECTED_FPU_UTIL = {
    # (SP ranks, KV prefix): expected fused-program FPU utilization, percent.
    (4, GLM53_KV_55K): 59.2,
    (4, GLM53_KV_512K): 72.7,
    (8, GLM53_KV_55K): 64.0,
    (8, GLM53_KV_512K): 69.7,
}

_FABRIC_2D_TORUS_DEVICE_PARAMS = {
    "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    "reliability_mode": ttnn.FabricReliabilityMode.STRICT_INIT,
    "fabric_tensix_config": ttnn.FabricTensixConfig.DISABLED,
    "fabric_router_config": _ring_indexer_fabric_router_config(),
    "require_exact_physical_num_devices": True,
}

# Keep this in lockstep with IndexerScoreDeviceOperation's Blackhole perf
# model. The profiler duration is measured in ns; its device clock is 1.35
# cycles/ns. LoFi is the deployed bfp8 Q/K path used by GLM-5.3.
_BH_CLOCK_GHZ = 1.35
_LOFI_MUL_ADDS_PER_CYCLE_PER_CORE = 4096


def _make_ccl_context(mesh_device):
    """Create the two ring-direction semaphores on the mesh's worker sub-device."""
    grid = mesh_device.compute_with_storage_grid_size()
    worker_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    worker_subdevice_id = ttnn.SubDeviceId(0)
    manager = mesh_device.create_sub_device_manager([ttnn.SubDevice([worker_cores])], 0)
    mesh_device.load_sub_device_manager(manager)
    mesh_device.set_sub_device_stall_group([worker_subdevice_id])
    semaphores = [ttnn.create_global_semaphore(mesh_device, worker_cores, 0) for _ in range(2)]
    return semaphores, worker_subdevice_id


def _clear_ccl_context(mesh_device):
    mesh_device.reset_sub_device_stall_group()
    mesh_device.clear_loaded_sub_device_manager()


def _ring_indexer_duration_ns(programs):
    """Return the critical path of the one fused program, identified by its defining kernels."""
    fused = [
        info["duration_ns"]
        for info in programs.values()
        if any("/experimental/indexer_score/" in source.replace("\\", "/") for source in info["kernel_sources"])
    ]
    assert len(fused) == 1, f"expected one fused ring-indexer program, found {len(fused)} in {list(programs)}"
    return fused[0]


def _largest_divisor_leq(value, cap):
    return max(divisor for divisor in range(1, min(value, cap) + 1) if value % divisor == 0)


def _ring_indexer_ideal_compute_cycles(mesh_device, kv_len, chunk_start):
    """Mirror the fused op's Blackhole ideal-compute-cycle performance model.

    This is intentionally test-local until the op-performance-model fields
    are directly exposed to Python. The calculation is fusion-aware: two
    links reserve four all-gather worker cores, so score math is credited
    only to the remaining compute rectangle.
    """
    q_tiles = GLM53_Q_PER_CHIP // 32
    k_tiles = GLM53_K_CACHE_CAPACITY // 32
    kv_tiles = kv_len // 32
    chunk_start_tiles = chunk_start // 32
    valid_tiles = sum(min(kv_tiles, chunk_start_tiles + row + 1) for row in range(q_tiles))

    # IndexerScoreProgramConfig(q_chunk=32, k_chunk=GLM53_K_CHUNK) maps q groups by
    # grid rows and K bands by columns. This is the same banded_core_count()
    # arithmetic as the C++ program factory/perf model.
    q_groups = q_tiles
    k_bands = math.ceil(k_tiles / (GLM53_K_CHUNK // 32))
    grid = mesh_device.compute_with_storage_grid_size()
    ag_worker_cores = 2 * 2  # two directions for each of the two links
    compute_grid_x = grid.x - math.ceil(ag_worker_cores / grid.y)
    assert compute_grid_x > 0
    group_rows = _largest_divisor_leq(q_groups, grid.y)
    band_columns = min(k_bands, compute_grid_x)
    row_blocks = max(1, min(grid.y // group_rows, k_bands // band_columns))
    core_count = group_rows * row_blocks * band_columns

    num_mul_adds = 2 * valid_tiles * GLM53_INDEX_HEADS * (32 * 32) * GLM53_INDEX_DIM
    return math.ceil(num_mul_adds / (core_count * _LOFI_MUL_ADDS_PER_CYCLE_PER_CORE))


def _ring_perf_config():
    """The resident-head GLM-5.3 indexer-score program configuration."""
    return ttnn.IndexerScoreProgramConfig(
        # indexer.py chooses 32 when the 160-row TP shard is not divisible by 64.
        q_chunk_size=32,
        k_chunk_size=GLM53_K_CHUNK,
        head_group_size=0,
    )


@run_for_blackhole("ring_indexer_score_dsa requires Blackhole fabric")
@pytest.mark.parametrize("mesh_device", RING_PERF_MESHES, ids=RING_PERF_MESH_IDS, indirect=True)
@pytest.mark.parametrize("device_params", [_FABRIC_2D_TORUS_DEVICE_PARAMS], indirect=True)
def test_ring_indexer_score_dsa_metadata_trace_full_box(mesh_device, expect_error):
    """Replay changing chunk starts on a complete QuietBox or LoudBox ring."""
    sp, tp = mesh_device.shape
    assert (sp, tp) in RING_PERF_MESHES
    assert ttnn.get_num_devices() == sp * tp
    chunk_local = 128
    chunk = sp * chunk_local
    # Divisible by both the 4-rank and 8-rank global slab widths.
    cache_width = 32768
    heads = 16
    chunk_starts = (0, chunk_local // 2, chunk_local, chunk)
    q_host, k_host, w_host = _global_inputs(heads, chunk, cache_width, seed=42)
    slab_k_host = _to_slab(k_host, sp, chunk)
    shard = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(sp, tp), dims=(2, None))
    q_dev = ttnn.from_torch(q_host, device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, mesh_mapper=shard)
    w_dev = ttnn.from_torch(w_host, device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, mesh_mapper=shard)
    k_local = ttnn.from_torch(
        slab_k_host, device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, mesh_mapper=shard
    )
    k_gathered = ttnn.from_torch(
        torch.zeros_like(k_host),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )

    def make_metadata(value, *, on_device):
        kwargs = {
            "dtype": ttnn.uint32,
            "layout": ttnn.ROW_MAJOR_LAYOUT,
            "mesh_mapper": ttnn.ReplicateTensorToMesh(mesh_device),
        }
        if on_device:
            kwargs.update(device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.from_torch(torch.tensor([[[[value]]]], dtype=torch.int64), **kwargs)

    semaphores, subdevice_id = _make_ccl_context(mesh_device)
    trace_id = None
    trace_capture_ended = False
    try:

        def run_once(*, chunk_start=None, metadata=None):
            return ttnn.experimental.ring_indexer_score_dsa(
                q_dev,
                k_gathered,
                w_dev,
                k_local,
                semaphores,
                cluster_axis=0,
                topology=ttnn.Topology.Ring,
                num_links=2,
                ag_sub_device_id=subdevice_id,
                chunk_start_idx=chunk_start,
                chunk_start_idx_tensor=metadata,
                block_cyclic_sp_axis=0,
                block_cyclic_chunk_local=chunk_local,
                program_config=glx_config(heads),
            )

        validation_metadata = make_metadata(chunk_starts[0], on_device=True)
        with expect_error(RuntimeError, "chunk_start_idx and chunk_start_idx_tensor are mutually exclusive"):
            run_once(chunk_start=chunk_starts[0], metadata=validation_metadata)

        references = {}
        for chunk_start in chunk_starts:
            output = run_once(chunk_start=chunk_start)
            ttnn.synchronize_device(mesh_device, sub_device_ids=[subdevice_id])
            references[chunk_start] = ttnn.to_torch(output, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))

        metadata = make_metadata(chunk_starts[0], on_device=True)
        host_metadata = {value: make_metadata(value, on_device=False) for value in chunk_starts}
        run_once(metadata=metadata)
        ttnn.synchronize_device(mesh_device, sub_device_ids=[subdevice_id])

        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        traced_output = run_once(metadata=metadata)
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        trace_capture_ended = True
        for chunk_start in chunk_starts + chunk_starts[::-1]:
            ttnn.copy_host_to_device_tensor(host_metadata[chunk_start], metadata)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            actual = ttnn.to_torch(traced_output, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))
            valid_width = min(chunk_start + chunk, cache_width)
            assert torch.equal(actual[..., :valid_width], references[chunk_start][..., :valid_width])
    finally:
        if trace_id is not None:
            try:
                if not trace_capture_ended:
                    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
            finally:
                ttnn.release_trace(mesh_device, trace_id)
        _clear_ccl_context(mesh_device)


@run_for_blackhole("ring_indexer_score_dsa perf requires Blackhole fabric")
@pytest.mark.requires_host_iommu
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
@pytest.mark.parametrize("mesh_device", RING_PERF_MESHES, ids=RING_PERF_MESH_IDS, indirect=True)
@pytest.mark.parametrize("device_params", [_FABRIC_2D_TORUS_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("kv_len,bounds_source", RING_PERF_CASES)
@pytest.mark.timeout(0)
def test_ring_indexer_score_dsa_perf(mesh_device, kv_len, bounds_source):
    """Profile the median warm fused ring score at a 55K or 512K KV prefix.

    The realtime profiler's fused-program critical path is converted to FPU
    utilization using a test-local mirror of the op's fusion-aware
    ideal-compute-cycle model. Each physical box has its own expected
    utilization and a +/-2% relative CI band, matching the existing
    single-chip indexer perf gate.
    """
    require_realtime_profiler("ring_indexer_score_dsa perf checks")

    sp, tp = mesh_device.shape
    assert (sp, tp) in RING_PERF_MESHES
    assert ttnn.get_num_devices() == sp * tp, "perf proxy must use the complete physical box"
    assert ttnn.get_fabric_config(mesh_device) == ttnn.FabricConfig.FABRIC_2D_TORUS_XY
    assert kv_len % 32 == 0
    assert GLM53_Q_PER_SP_RANK == GLM53_Q_PER_CHIP * GLM53_TP

    # Match the GLM-5.3 fused-op inputs: 128-d BFP8 Q/K, BF16 gates, 32
    # resident index heads, and 160 post-TP query rows per physical chip. A
    # TP-free box runs one TP lane on every SP rank. The physical proxy has no
    # TP axis, so its cache uses the corresponding 160-row lane slab; the
    # production 640-row SP slab needs its real TP=4 mesh axis for the op's
    # exact 2-D block-cyclic geometry.
    q_rows = sp * GLM53_Q_PER_CHIP
    chunk_start = kv_len - q_rows
    q_host = torch.randn((1, GLM53_INDEX_HEADS, q_rows, GLM53_INDEX_DIM), dtype=torch.bfloat16)
    w_host = torch.randn((1, 1, q_rows, GLM53_INDEX_HEADS), dtype=torch.bfloat16)

    sp_shard = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(sp, tp), dims=(2, None))
    q_dev = ttnn.from_torch(
        q_host, device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b, mesh_mapper=sp_shard
    )
    w_dev = to_device(w_host, mesh_device, mesh_mapper=sp_shard)
    # The production GLM-5.3 cache is 1 Mi tokens wide, ND-sharded in DRAM,
    # and has one slot per full indexer layer. The fused program is compiled
    # from this *capacity* (not kv_len): kv_len bounds the populated prefix,
    # but leaves the capacity-sized K-band schedule intact. Selecting slot 20
    # matches the final full GLM-5.3 indexer layer.
    k_local = init_kvpe_cache(
        kvpe_cache_head_dim=GLM53_INDEX_DIM,
        mesh_device=mesh_device,
        seq_len=GLM53_K_CACHE_CAPACITY,
        mesh_shape=(sp, tp),
        sp_axis=0,
        num_kvpe_cache_layers=GLM53_INDEX_CACHE_SLOTS,
        num_users=1,
        dtype=ttnn.bfloat8_b,
    )
    # The all-gather output is persistent and full-width on every rank.  It is
    # zero-seeded because only shape/route/device timing matters here.
    k_gathered = ttnn.from_torch(
        torch.zeros((1, 1, GLM53_K_CACHE_CAPACITY, GLM53_INDEX_DIM), dtype=torch.bfloat16),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat8_b,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    chunk_start_metadata = ttnn.from_torch(
        torch.tensor([[[[chunk_start]]]], dtype=torch.int64),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )

    semaphores, subdevice_id = _make_ccl_context(mesh_device)
    trace_id = None
    trace_capture_ended = False
    trace_out = None
    try:

        def run_once():
            bounds_kwargs = (
                {"chunk_start_idx": chunk_start, "kv_len": kv_len}
                if bounds_source == "scalar"
                else {"chunk_start_idx_tensor": chunk_start_metadata}
            )
            return ttnn.experimental.ring_indexer_score_dsa(
                q_dev,
                k_gathered,
                w_dev,
                k_local,
                semaphores,
                cluster_axis=0,
                topology=ttnn.Topology.Ring,
                num_links=2,
                ag_sub_device_id=subdevice_id,
                cache_batch_idx=GLM53_INDEX_CACHE_SLOT,
                block_cyclic_sp_axis=0,
                block_cyclic_chunk_local=GLM53_Q_PER_CHIP,
                program_config=_ring_perf_config(),
                **bounds_kwargs,
            )

        # Compile/cache warm-up is deliberately outside the profiler window.
        warmup = run_once()
        ttnn.synchronize_device(mesh_device, sub_device_ids=[subdevice_id])
        ttnn.deallocate(warmup)

        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        trace_out = run_once()
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        trace_capture_ended = True
        ttnn.synchronize_device(mesh_device, sub_device_ids=[subdevice_id])

        def replay_once():
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)

        # Profile and discard the warm replay. Realtime-profiler records arrive asynchronously, so an
        # unprofiled warm replay can otherwise leak into the measured callback below. Trace replays reuse
        # their runtime ID, causing the merge helper to take the slower of the stale and measured records.
        _, warm_programs = profile_realtime_program_merged(mesh_device, replay_once, record_timeout_seconds=30.0)
        _ring_indexer_duration_ns(warm_programs)

        # Use separate profiler windows because captured trace replays share a runtime ID and would be merged
        # into one maximum if queued in a single window.
        measured_durations_ns = []
        for _ in range(RING_INDEXER_PERF_REPLAYS):
            _, programs = profile_realtime_program_merged(mesh_device, replay_once, record_timeout_seconds=30.0)
            measured_durations_ns.append(_ring_indexer_duration_ns(programs))
        duration_ns = statistics.median(measured_durations_ns)
        ideal_compute_cycles = _ring_indexer_ideal_compute_cycles(mesh_device, kv_len, chunk_start)
        fpu_utilization = ideal_compute_cycles / (duration_ns * _BH_CLOCK_GHZ) * 100
        expected_fpu_utilization = RING_INDEXER_EXPECTED_FPU_UTIL[(sp, kv_len)]
        lower = expected_fpu_utilization * (1 - RING_INDEXER_PERF_MARGIN)
        upper = expected_fpu_utilization * (1 + RING_INDEXER_PERF_MARGIN)
        logger.info(
            "ring_indexer_score_dsa perf: mesh={} bounds={} fabric={} topology=ring heads={} k_capacity={} kv_len={} "
            "q_per_chip={} duration={:.3f} ms, fpu_util={:.2f}% (expected {:.2f}%, band [{:.2f}, {:.2f}])".format(
                tuple(mesh_device.shape),
                bounds_source,
                ttnn.get_fabric_config(mesh_device),
                GLM53_INDEX_HEADS,
                GLM53_K_CACHE_CAPACITY,
                kv_len,
                GLM53_Q_PER_CHIP,
                duration_ns / 1e6,
                fpu_utilization,
                expected_fpu_utilization,
                lower,
                upper,
            )
        )
        assert duration_ns > 0, "fused ring-indexer profiler duration must be positive"
        assert lower <= fpu_utilization <= upper, (
            f"ring_indexer_score_dsa mesh={(sp, tp)} bounds={bounds_source} kv_len={kv_len}: FPU utilization "
            f"{fpu_utilization:.2f}% outside band [{lower:.2f}, {upper:.2f}] "
            f"(expected {expected_fpu_utilization:.2f}%, margin +/- {RING_INDEXER_PERF_MARGIN * 100:.1f}%)"
        )
    finally:
        if trace_id is not None:
            try:
                if not trace_capture_ended:
                    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
            finally:
                ttnn.release_trace(mesh_device, trace_id)
        if trace_out is not None:
            ttnn.deallocate(trace_out)
        _clear_ccl_context(mesh_device)
