# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Blackhole realtime device timing of the two native FP32 Flash prefill mixers."""

from statistics import median

import pytest
import torch

import ttnn
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program, require_realtime_profiler
from tt_py_test_utils_common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher


pytestmark = pytest.mark.use_module_device


def traffic_bytes(tokens, channels, cores, pre):
    # Model the reader/writer page walk. Every worker reads coefficients for its first
    # position and again whenever it crosses into another token-tile row.
    columns = channels // 32
    positions = ((tokens + 31) // 32) * columns
    workers = min(positions, cores)
    per_worker, extra = divmod(positions, workers)
    first, coeff_reads = 0, 0
    for i in range(workers):
        last = first + per_worker + (i < extra)
        coeff_reads += 1 + (last - 1) // columns - first // columns
        first = last
    # Per position pre reads four streams and writes one. Post also reads the sublayer and
    # writes four streams. Coefficients occupy one (pre) or two (post) raw FP32 tiles per load.
    return 4096 * (positions * (5 if pre else 9) + coeff_reads * (1 if pre else 2))


@pytest.mark.requires_host_iommu
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole FP32 SFPU kernels")
@skip_with_llk_assert("LLK instrumentation changes kernel duration")
@skip_with_watcher("Watcher instrumentation changes kernel duration")
@pytest.mark.parametrize("mode", ["pre", "post"])
def test_mhc_mix_performance(device, mode):
    require_realtime_profiler("Flash residual mix")
    rng = torch.Generator().manual_seed(41)
    tokens, channels = 160, 5120
    pre = mode == "pre"
    widths = (4 * channels, 4) if pre else (4 * channels, channels, 4, 16)
    tensors = [
        ttnn.from_torch(torch.randn(1, 1, tokens, width, generator=rng), device=device, layout=ttnn.TILE_LAYOUT)
        for width in widths
    ]
    op = ttnn.experimental.deepseek_prefill.mhc_pre_mix if pre else ttnn.experimental.deepseek_prefill.mhc_post_mix

    # Capture the warmup too: its asynchronous record can otherwise arrive in the measured batch.
    def run():
        for _ in range(11):
            op(*tensors)

    _, records = profile_realtime_program(device, run, collect_all=True)
    samples = [
        record["duration_ns"]
        for record in sorted(records, key=lambda rec: rec["runtime_id"])
        if any("compute/mhc_mix.cpp" in source for source in record["kernel_sources"])
    ]
    assert len(samples) == 11, samples
    samples = samples[1:]
    measured = median(samples)
    grid = device.compute_with_storage_grid_size()
    moved = traffic_bytes(tokens, channels, grid.x * grid.y, pre)
    # Optimistic issue bound for stream_mix: 8 bands per output tile, 5 loads + 4 FMAs
    # (first term uses multiplies) per term and 4 stores per band. Assume one issue/cycle
    # at nominal 1.35 GHz, with the longest-running worker covering ceil(positions/cores).
    # This omits coefficient expansion, packing, synchronization and SFPU dependency stalls.
    positions = ((tokens + 31) // 32) * (channels // 32)
    cores = grid.x * grid.y
    most_positions = (positions + cores - 1) // cores
    issue_ns = most_positions * (1 if pre else 4) * 8 * (9 * (4 if pre else 5) + 4) / 1.35
    dram_ns = moved / 512  # Blackhole peak DRAM bandwidth in bytes/ns.
    print(
        f"mHC {mode}: {measured:.0f} ns median, samples {samples}, {moved} B, "
        f"{dram_ns:.0f} ns DRAM floor, {issue_ns:.0f} ns SFPU issue floor, "
        f"{dram_ns/measured:.1%} peak bandwidth, {issue_ns/measured:.1%} SFPU issue utilization, "
        f"full-overlap limit {max(dram_ns, issue_ns):.0f} ns ({'DRAM' if dram_ns >= issue_ns else 'SFPU'})"
    )
    # T=160, C=5120 on a Blackhole Galaxy chip: ten warm launches measured about
    # 48 us pre and 93 us post. Check both directions to surface regressions and stale targets.
    target_ns = 48_400 if pre else 93_000
    assert 0.90 * target_ns <= measured <= 1.10 * target_ns, (mode, measured, target_ns)
