# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from math import prod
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


def assert_width_shard_placement(device, data, shards, op):
    # Observe the selected program's worker count, independent of how its core ranges are partitioned.
    workers = prod(tuple(data.padded_shape)[:-1]) // 32 * shards
    grid = device.compute_with_storage_grid_size()
    if workers > grid.x * grid.y:
        pytest.skip(f"Need {workers} cores for the {shards}-shard regression")
    trace = captured_graph(lambda: op(data, dim=-1, keepdim=True, correction=False))
    counts = {core_count(n["params"]["core_range_set"]) for n in trace if n["node_type"] == "dataflow_buffer_allocate"}
    assert counts == {workers}, f"Expected {workers} workers for {shards} shards per tile row, got {counts}"
