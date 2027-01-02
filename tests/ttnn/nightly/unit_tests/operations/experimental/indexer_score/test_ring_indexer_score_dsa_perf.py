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

For a single Galaxy 4x4 prefill stage, run this file with -k 4x4 through
models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh --half top --
or models/demos/deepseek_v3_d_p/tests/run_subtorus_4x4_tests.sh.

Run (requires an IOMMU-enabled Blackhole runner):
    scripts/run_safe_pytest.sh \\
        tests/ttnn/nightly/unit_tests/operations/experimental/indexer_score/test_ring_indexer_score_dsa_perf.py -s
"""

import math
import statistics
from functools import partial

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.measure.trace import TracedStep
from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tt.mla.mla_config import get_indexer_key_chunk
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache
from tests.ttnn.nightly.unit_tests.operations.experimental.indexer_score.ring_indexer_score_test_utils import (
    STAGE_QUERIES,
    STAGE_ROWS,
    _replicated_u32,
    check_replay,
    ring_ccl,
    ring_stage_params,
    update_metadata,
    stage_score_options,
)
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program_merged, require_realtime_profiler
from tests.ttnn.nightly.unit_tests.operations.experimental.indexer_score.test_indexer_score import (
    _global_inputs,
    _to_slab,
    glx_config,
    to_device,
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
    (GLM53_KV_55K, "scalar", "scalar-55k"),
    (GLM53_KV_512K, "scalar", "scalar-512k"),
    (GLM53_KV_512K, "metadata", "metadata-512k"),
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
# subset of an 8x1 box as equivalent.
RING_INDEXER_PERF_MARGIN = 0.02
RING_INDEXER_PERF_REPLAYS = 3
RING_INDEXER_EXPECTED_FPU_UTIL = {
    # (SP ranks, KV prefix): expected fused-program FPU utilization, percent.
    (4, GLM53_KV_55K): 58.2,
    (4, GLM53_KV_512K): 70.6,
    (8, GLM53_KV_55K): 62.7,
    (8, GLM53_KV_512K): 60.1,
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


def _ring_indexer_duration_ns(programs, *, multi_ring=False):
    """Return the critical path of the one fused program, identified by its defining kernels."""
    fused = [
        info
        for info in programs.values()
        if any("/experimental/indexer_score/" in source.replace("\\", "/") for source in info["kernel_sources"])
    ]
    assert len(fused) == 1, f"expected one fused ring-indexer program, found {len(fused)} in {list(programs)}"
    if multi_ring:
        # A fallback to one ring can still pass a compute-bound latency threshold.
        sources = {s.replace("\\", "/").rsplit("/", 1)[-1] for s in fused[0]["kernel_sources"]}
        assert {
            "ring_indexer_gather_sender.cpp",
            "ring_indexer_gather_reader.cpp",
            "compute_indexer_score.cpp",
        } <= sources
    return fused[0]["duration_ns"]


def _profile_warm_trace(trace, *, multi_ring):
    # One warm-up and one window per timed replay. Replays share a runtime ID, so the profiler
    # would merge several samples in one window into a maximum. Short bands need more samples.
    replay = partial(trace.replay, sync=False)
    durations = []
    for _ in range(1 + (9 if multi_ring else RING_INDEXER_PERF_REPLAYS)):
        _, programs = profile_realtime_program_merged(trace.mesh_device, replay, record_timeout_seconds=30.0)
        durations.append(_ring_indexer_duration_ns(programs, multi_ring=multi_ring))
    return statistics.median(durations[1:])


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
    q_dev, w_dev, k_local = (to_device(t, mesh_device, mesh_mapper=shard) for t in (q_host, w_host, slab_k_host))
    k_gathered = to_device(torch.zeros_like(k_host), mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))

    with ring_ccl(mesh_device) as (semaphores, subdevice_id):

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

        metadata = _replicated_u32(mesh_device, chunk_starts[0])
        with expect_error(RuntimeError, "chunk_start_idx and chunk_start_idx_tensor are mutually exclusive"):
            run_once(chunk_start=chunk_starts[0], metadata=metadata)

        references = {}
        for start in chunk_starts:
            output = run_once(chunk_start=start)
            ttnn.synchronize_device(mesh_device, sub_device_ids=[subdevice_id])
            actual = ttnn.to_torch(output, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))
            references[start] = actual[..., : min(start + chunk, cache_width)]
            ttnn.deallocate(output)

        with TracedStep(mesh_device, partial(run_once, metadata=metadata)) as trace:
            trace.capture()
            for start in chunk_starts + chunk_starts[::-1]:
                check_replay(trace, references[start], (metadata, start))


# Full-mesh prefill, 2,560 tokens per chunk. Upper bounds on the median
# fused-program time, in microseconds. Lengths exclude the incoming chunk.
# Include half a band, one, two and three full bands per chip. Each replay
# uses its own profiler window, including at short lengths. Both fabrics
# must meet the same ceiling for each query shape.
_STAGE_PRIOR_TOKENS = (0, 2_560, 7_680, 12_800, 61_440, 158_720, 512_000, 1_044_480)
_STAGE_LIMITS_US = {
    8: (74, 82, 86, 92, 195, 415, 1220, 2460),
    32: (85, 92, 96, 126, 240, 480, 1510, 3020),
}


def _check_axis_utilization(mesh, kv_len, source, duration_ns):
    sp, tp = mesh.shape
    start = kv_len - sp * GLM53_Q_PER_CHIP
    ideal_cycles = _ring_indexer_ideal_compute_cycles(mesh, kv_len, start)
    utilization = ideal_cycles / (duration_ns * _BH_CLOCK_GHZ) * 100
    expected = RING_INDEXER_EXPECTED_FPU_UTIL[sp, kv_len]
    logger.info(
        "ring_indexer_score_dsa perf: mesh={} bounds={} kv_len={} duration={:.3f} ms, fpu_util={:.2f}% (expected {:.2f}%)",
        (sp, tp),
        source,
        kv_len,
        duration_ns / 1e6,
        utilization,
        expected,
    )
    lower = expected * (1 - RING_INDEXER_PERF_MARGIN)
    upper = expected * (1 + RING_INDEXER_PERF_MARGIN)
    assert lower <= utilization <= upper, (sp, kv_len, source, utilization, lower, upper)


def _axis_sweep(mesh, kv_len, source):
    """One GLM TP lane on the complete physical SP ring. Use its last indexer cache slot."""
    start = kv_len - mesh.get_num_devices() * GLM53_Q_PER_CHIP
    bounds = (
        dict(chunk_start_idx=start, kv_len=kv_len)
        if source == "scalar"
        else dict(chunk_start_idx_tensor=_replicated_u32(mesh, start))
    )
    options = dict(
        cluster_axis=0,
        topology=ttnn.Topology.Ring,
        cache_batch_idx=GLM53_INDEX_CACHE_SLOT,
        block_cyclic_sp_axis=0,
        block_cyclic_chunk_local=GLM53_Q_PER_CHIP,
        program_config=_ring_perf_config(),
        **bounds,
    )
    yield options, ((start, None),)


def _stage_sweeps(mesh, capacity, heads):
    """Each placement reuses a single captured program as the prefix grows."""
    options = stage_score_options(mesh, capacity)
    options.update(
        full_mesh_outer_axis=0,
        cache_batch_idx_tensor=_replicated_u32(mesh, 0),
        chunk_start_idx_tensor=_replicated_u32(mesh, 0),
        valid_end_tensor=_replicated_u32(mesh, STAGE_ROWS * mesh.get_num_devices()),
        block_max_from_length=176_640,
    )
    placement = ttnn.IndexerScoreProgramConfig.PortPlacement
    cases = tuple(zip(_STAGE_PRIOR_TOKENS, _STAGE_LIMITS_US[heads], strict=True))
    yield options, cases
    short = [(pos, limit) for pos, limit in cases if pos <= 61_440]
    options["program_config"].port_placement = placement.COLUMN
    yield options, short
    options["program_config"].port_placement = placement.AUTO
    options.update(block_max_output=None, block_max_from_length=0)
    yield options, short


@run_for_blackhole("ring_indexer_score_dsa perf requires Blackhole fabric")
@skip_with_llk_assert("LLK asserts perturb performance")
@skip_with_watcher("Watcher perturbs performance")
@pytest.mark.parametrize(
    "mesh_device,device_params,kv_len,bounds_source",
    [
        pytest.param(
            mesh,
            _FABRIC_2D_TORUS_DEVICE_PARAMS,
            length,
            source,
            id=f"{case}-{box}",
            marks=(pytest.mark.requires_host_iommu, pytest.mark.timeout(0)),
        )
        for mesh, box in zip(RING_PERF_MESHES, RING_PERF_MESH_IDS, strict=True)
        for length, source, case in RING_PERF_CASES
    ]
    + ring_stage_params(None, "metadata"),
    indirect=["mesh_device", "device_params"],
)
def test_ring_indexer_score_dsa_perf(mesh_device, device_params, kv_len, bounds_source):
    """Gate warm fused-program time on 4×4 stages and FPU utilization on 4×1 and 8×1 rings."""
    require_realtime_profiler("ring_indexer_score_dsa perf checks")
    mesh = mesh_device
    shape = tuple(mesh.shape)
    fabric = device_params["fabric_config"]
    assert ttnn.get_fabric_config(mesh) == fabric
    stage = shape == (4, 4)
    if stage:
        capacity, layers, queries = 1_064_960, 1, STAGE_QUERIES
        rows, mapper = STAGE_ROWS, ttnn.ReplicateTensorToMesh(mesh)
    else:
        assert shape in RING_PERF_MESHES and ttnn.get_num_devices() == mesh.get_num_devices()
        assert kv_len % 32 == 0 and GLM53_Q_PER_SP_RANK == GLM53_Q_PER_CHIP * GLM53_TP
        capacity, layers = GLM53_K_CACHE_CAPACITY, GLM53_INDEX_CACHE_SLOTS
        queries = ((GLM53_INDEX_HEADS, ttnn.bfloat8_b),)
        rows = shape[0] * GLM53_Q_PER_CHIP
        mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(2, None))

    # Capacity determines the compiled band schedule. Only the valid prefix changes during replay.
    dim = GLM53_INDEX_DIM
    k_local = init_kvpe_cache(
        dim, mesh, capacity, shape, sp_axis=0, tp_axis=1 if stage else None, num_kvpe_cache_layers=layers
    )
    k = ttnn.zeros([1, 1, capacity, dim], device=mesh, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    with ring_ccl(mesh) as (semaphores, subdevice):
        for heads, dtype in queries:
            q = to_device(torch.randn(1, heads, rows, dim, dtype=torch.bfloat16), mesh, dtype, mesh_mapper=mapper)
            w = to_device(torch.randn(1, 1, rows, heads, dtype=torch.bfloat16), mesh, mesh_mapper=mapper)
            sweeps = _stage_sweeps(mesh, capacity, heads) if stage else _axis_sweep(mesh, kv_len, bounds_source)
            for options, cases in sweeps:
                score = partial(
                    ttnn.experimental.ring_indexer_score_dsa,
                    q,
                    k,
                    w,
                    k_local,
                    semaphores,
                    num_links=2,
                    ag_sub_device_id=subdevice,
                    **options,
                )
                with TracedStep(mesh, score) as trace:
                    trace.capture()
                    programs = mesh.num_program_cache_entries()
                    for pos, limit in cases:
                        if stage:
                            update_metadata(
                                mesh,
                                (options["chunk_start_idx_tensor"], pos),
                                (options["valid_end_tensor"], pos + rows * mesh.get_num_devices()),
                            )
                        ttnn.synchronize_device(mesh)
                        duration_ns = _profile_warm_trace(trace, multi_ring=stage)
                        assert duration_ns > 0
                        if stage:
                            ports = options["program_config"].port_placement
                            us = duration_ns / 1000
                            logger.info(
                                "4x4 perf fabric={} ports={} heads={} maxima={} prior={} measured={:.2f} us limit={} us",
                                fabric,
                                ports.name,
                                heads,
                                options["block_max_output"] is not None,
                                pos,
                                us,
                                limit,
                            )
                            assert us <= limit, (fabric, ports, heads, pos, us, limit)
                        else:
                            _check_axis_utilization(mesh, kv_len, bounds_source, duration_ns)
                    assert programs == mesh.num_program_cache_entries()
