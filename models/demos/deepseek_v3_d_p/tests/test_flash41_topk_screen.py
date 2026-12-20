# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Test main's top-k as a direct replacement for Flash pair selection.

Each row is pre-masked to its own causal boundary. Masking and restoring
window indices are outside this timing. Report tied index differences from
the old path separately from top-k correctness.
"""

import statistics
from time import perf_counter_ns

import pytest
import torch

import ttnn


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(trace_region_size=64 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_main_topk_screen(mesh_device):
    mesh = mesh_device
    width = 1049600 // 2 + 5120
    # The last chip holds the final 160 queries of each full chunk. Replicate
    # this worst-case length on every chip and vary the trace's live bound.
    values = torch.randint(0, 64, (160, width), generator=torch.Generator().manual_seed(41)).bfloat16()
    values[0].zero_()
    x = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 160, width]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    n = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, 1]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )

    def put(src, dst):
        host = ttnn.from_torch(src, dtype=dst.dtype, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        ttnn.copy_host_to_device_tensor(host, dst)

    def load(end):
        visible = (torch.arange(end - 160, end) + 1) // 2
        rows = values.clone()
        for row, length in zip(rows, visible):
            row[length : end // 2] = -torch.inf
        put(rows.view(1, 1, 160, width), x)
        put(torch.tensor([end // 2]).view(1, 1, 1, 1), n)
        ttnn.synchronize_device(mesh)
        return rows[:, : end // 2], visible

    def run():
        return ttnn.experimental.topk_large_indices(x, k=512, valid_length_tensor=n)

    load(5120)
    for _ in range(2):
        run()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        out = run()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        for end in (5120, 1044480, 5120):
            rows, visible = load(end)
            want = rows.topk(512, dim=1).values
            threshold = want[:, -1:]
            ties_needed = 512 - (rows > threshold).sum(1, keepdim=True)
            mask = rows == threshold
            chosen = (rows > threshold) | (mask & (mask.cumsum(1, dtype=torch.int32) <= ties_needed))
            earliest = chosen.nonzero()[:, 1].reshape(160, 512)
            samples = []
            for i in range(7):
                start = perf_counter_ns()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                if i >= 2:
                    samples.append((perf_counter_ns() - start) / 1e6)
                if i in (0, 6):
                    result = torch.stack(
                        [ttnn.to_torch(t).reshape(160, 512).long() for t in ttnn.get_device_tensors(out)]
                    )
                    assert result.shape == (32, 160, 512)
                    assert torch.equal(result, result[:1].expand_as(result))
                    if not i:
                        first = result[0]
                    else:
                        assert torch.equal(first, result[0])
            ordered = first.sort(dim=1).values
            assert (ordered[:, 0] >= 0).all() and (ordered[:, -1] < visible).all()
            assert (ordered.diff(dim=1) > 0).all()
            assert torch.equal(rows.gather(1, first), want)
            mismatch = int((~chosen.gather(1, first)).sum())
            assert (mismatch == 0) == torch.equal(ordered, earliest)
            print(
                f"[SC1] end={end} main topk median_ms={statistics.median(samples):.4f} samples_ms={samples} "
                f"tied replacements={mismatch}/81920 distinct causal exact scores",
                flush=True,
            )
    finally:
        ttnn.release_trace(mesh, trace)
