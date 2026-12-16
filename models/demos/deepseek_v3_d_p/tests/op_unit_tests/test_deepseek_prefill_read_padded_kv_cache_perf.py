# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device time of ttnn.experimental.deepseek_prefill.read_padded_kv_cache at GLM-5.4's loop handoff read.

The read is the G1 side of the loop handoff (``LoopHandoffSender.collect`` in tt/loop_handoff.py): on an 8x4 stage with
SP on mesh axis 0 and the cache TP-deduped on axis 1, each chip reads the 160 rows it stored for a 5120-token chunk
from each of the 28 loop layers of a scaled-FP8 cache, returned as their bytes. With fabric open, as on a production
stage, the op runs its whole-mesh chip-table program.

Gated: the median over ``_ITERATIONS`` reads of the slowest chip's real-time-profiler window for the op's program, in a
two-sided band around a reference measured for the host's power class, so a regression and an unrecorded speed-up both
fail. The functional contract (offsets, FP8 as bytes, program-cache hits, determinism, rejections) is
test_deepseek_prefill_read_padded_kv_cache.py's.
"""

import statistics
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.common.ci_failure import assert_perf_gate
from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.common.prefill.runners.ci.perf_gate import power_class
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import fabric2d_device_params
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_mla_kv_cache
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program_merged, require_realtime_profiler

CHUNK = 5120
KV_LAYERS = 28  # GLM-5.4's loop layers 27-54, G1's cache, all of it read
NUM_USERS = 2
SEQ_LEN = 8 * CHUNK  # a multiple of the chunk and of 8192 (bank-aligned slots)
SLOT, START = 1, CHUNK  # a chunk-aligned start in the second slot
KERNEL = "read_padded_kv_cache.cpp"
_WARMUP = 3
_ITERATIONS = 20
# Median device time (ns) of the 20 reads, per host power class (perf_gate.power_class: the TDP limit, which sets the
# chips' clocks). An unknown class fails rather than gate against the wrong reference.
#  8kw: CI run 46649552418, bh_sc1 runner (TDP limit 75 W, IOMMU on), one process: median 32797 ns over 20 reads
#       (min 32173, max 33072).
#  14kw: measured 2026-12-01 on one BH Galaxy off the CI pool (IOMMU on, TDP limit 130 W), this test at fixed code,
#       eight processes: medians 34560-34741 ns, single reads 33872-35702 ns.
# The band is wider than either spread (0.5% between 14kw medians, +/-3% per read) because each class has few runs.
_REFERENCE_NS = {"8kw": 32_800, "14kw": 34_700}
_MARGIN = 0.05


def _reference_ns(cls: str) -> int:
    """The reference median for a host power class; fails the test for a class with none (unknown included)."""
    if cls not in _REFERENCE_NS:
        pytest.fail(
            f"read_padded_kv_cache perf gate: no reference for host power class {cls!r} "
            f"(references exist for {sorted(_REFERENCE_NS)}); measure one on such a host before gating it"
        )
    return _REFERENCE_NS[cls]


def _scalar(mesh_device, value: int) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


@pytest.mark.requires_host_iommu
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
@pytest.mark.skipif(not is_blackhole(), reason="FP8_E4M3 caches are Blackhole-only")
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            fabric2d_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="fabric2d-8x4",
        ),
    ],
    indirect=True,
)
@pytest.mark.timeout(600)
def test_read_padded_kv_cache_handoff_performance(mesh_device, device_params):
    require_realtime_profiler("the read_padded_kv_cache perf gate")
    sp, tp = tuple(mesh_device.shape)
    cache = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.SCALED_FP8,
        hf_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
        mesh_device=mesh_device,
        seq_len=SEQ_LEN,
        mesh_shape=[sp, tp],
        sp_axis=0,
        num_kvpe_cache_layers=KV_LAYERS,
        num_users=NUM_USERS,
        tp_axis=1,
        bank_aligned=True,
    ).storage
    slot_idx, kv_actual_global = _scalar(mesh_device, SLOT), _scalar(mesh_device, START)

    def read():
        # As LoopHandoffSender.collect makes it: a fresh output per chunk, freed once packed.
        rows = ttnn.experimental.deepseek_prefill.read_padded_kv_cache(
            cache,
            slot_idx,
            kv_actual_global,
            first_layer=0,
            num_read_layers=KV_LAYERS,
            num_layers=KV_LAYERS,
            chunk_size_global=CHUNK,
            cluster_axis=0,
            tp_axis=1,
        )
        ttnn.deallocate(rows)

    def run():
        for _ in range(_ITERATIONS):
            read()

    for _ in range(_WARMUP):
        read()
    ttnn.synchronize_device(mesh_device)
    _, per_program = profile_realtime_program_merged(mesh_device, run)

    samples_ns = [
        entry["duration_ns"]
        for entry in per_program.values()
        if any(KERNEL in source.replace("\\", "/") for source in entry["kernel_sources"])
    ]
    assert (
        len(samples_ns) == _ITERATIONS
    ), f"expected {_ITERATIONS} {KERNEL} programs in the window, got {len(samples_ns)}"
    median_ns = statistics.median(samples_ns)
    cls = power_class()
    rows_per_chip = KV_LAYERS * CHUNK // (sp * tp)
    logger.info(
        f"read_padded_kv_cache handoff read, {sp}x{tp} {ttnn.get_fabric_config(mesh_device).name}, "
        f"{rows_per_chip} rows/chip of {int(cache.shape[-1])} B: median {median_ns:.0f} ns over {_ITERATIONS} "
        f"(min {min(samples_ns):.0f}, max {max(samples_ns):.0f}), host power class {cls}; "
        f"samples {[round(s) for s in samples_ns]}"
    )
    ttnn.deallocate(slot_idx)
    ttnn.deallocate(kv_actual_global)
    ttnn.deallocate(cache)

    reference_ns = _reference_ns(cls)
    lower, upper = reference_ns * (1 - _MARGIN), reference_ns * (1 + _MARGIN)
    assert_perf_gate(
        lower <= median_ns <= upper,
        f"read_padded_kv_cache handoff read {median_ns:.0f} ns outside [{lower:.0f}, {upper:.0f}] ns "
        f"(host power class {cls}: reference {reference_ns} ns +/- {_MARGIN:.0%})",
    )
