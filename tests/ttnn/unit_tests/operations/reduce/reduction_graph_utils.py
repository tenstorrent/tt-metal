# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from math import ceil, prod
import re

import pytest
import ttnn


def captured_graph(fn):
    """Graph nodes recorded while running `fn` with no device dispatch."""
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    try:
        fn()
    finally:
        captured = ttnn.graph.end_graph_capture()
    return captured


def core_count(core_range_set_str):
    """Worker count encoded in a graph-capture `core_range_set` (`{[x1-y1 - x2-y2]}`)."""
    total = 0
    for x1, y1, x2, y2 in re.findall(r"\[(\d+)-(\d+) - (\d+)-(\d+)\]", core_range_set_str):
        total += (int(x2) - int(x1) + 1) * (int(y2) - int(y1) + 1)
    return total


def assert_width_shard_placement(device, data, shards, op, *, sub_core_grids=None, correction=False):
    # Observe the selected program's worker count, independent of how its core ranges are partitioned.
    workers = prod(tuple(data.padded_shape)[:-1]) // 32 * shards
    grid = device.compute_with_storage_grid_size()
    if workers > grid.x * grid.y:
        pytest.skip(f"Need {workers} cores for the {shards}-shard regression")
    trace = captured_graph(lambda: op(data, dim=-1, keepdim=True, correction=correction, sub_core_grids=sub_core_grids))
    buffers = [n["params"] for n in trace if n["node_type"] == "dataflow_buffer_allocate"]
    counts = {core_count(buf["core_range_set"]) for buf in buffers}
    assert counts == {workers}, f"Expected {workers} workers for {shards} shards per tile row, got {counts}"
    if shards > 1:
        # Bound per-core L1 usage without depending on buffer order or a particular core grid.
        input_tiles = ceil(data.padded_shape[-1] / (32 * shards)) + 1  # Longest shard and common anchor.
        state_tiles = 1 + shards  # One local tile and one gathered tile per shard.
        max_bytes = (input_tiles + state_tiles + 1) * 32 * 32 * 4  # Includes the FP32 output.
        assert sum(int(buf["size"]) for buf in buffers) <= max_bytes
