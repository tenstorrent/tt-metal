# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Compile the full stage on a mock Galaxy without dispatch or numerical assertions.

Run in a dedicated Python process with the Blackhole Galaxy mock descriptor
and DSV41_HF set. The two huge Engram tables and sharded routed weights are
uninitialized allocations of the actual device shape. This checks graph wiring
and API constraints only. No serving throughput or allocator measurement.
"""

import math
import os
from pathlib import Path
from unittest.mock import patch


def _inventory(stage):
    """Sum padded per-chip shapes reachable at load time, once per tensor object.

    No allocator, bank alignment, temporary buffers, code or trace storage.
    """
    import ttnn

    seen = set()

    def visit(x):
        if id(x) in seen:
            return 0
        seen.add(id(x))
        if isinstance(x, ttnn.Tensor):
            n = math.prod(x.padded_shape)
            if x.dtype in (ttnn.bfloat4_b, ttnn.bfloat8_b):
                assert n % 1024 == 0
                return n // 1024 * (576 if x.dtype == ttnn.bfloat4_b else 1088)
            if x.dtype == ttnn.uint8:
                return n
            if x.dtype in (ttnn.bfloat16, ttnn.uint16):
                return n * 2
            if x.dtype in (ttnn.uint32, ttnn.int32, ttnn.float32):
                return n * 4
            raise ValueError(f"Unexpected Flash storage type {x.dtype}")
        if isinstance(x, dict):
            return sum(visit(t) for t in x.values())
        if isinstance(x, (tuple, list)):
            return sum(visit(t) for t in x)
        if type(x).__module__.startswith("models.") and hasattr(x, "__dict__"):
            return visit(vars(x))
        return 0

    parts = {
        k: visit(getattr(stage, k))
        for k in ("served", "front", "sliding", "compressed", "blocks", "head", "terminal_history")
    }
    print(f"Shape estimate in bytes per chip {parts}, total {sum(parts.values())}", flush=True)


def main():
    path = Path(os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"])
    if not path.is_file() or path.name != "blackhole_galaxy.yaml":
        raise ValueError("Set TT_METAL_MOCK_CLUSTER_DESC_PATH to the Blackhole Galaxy mock descriptor")

    import torch

    import ttnn
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram, experts
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.expert_cache import SHAPES
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.serving import ServedCache
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.stage import FlashStage

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(8, 4), l1_small_size=24576, trace_region_size=512 << 20)

    def alloc(shape, dtype, layout):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, mesh, ttnn.DRAM_MEMORY_CONFIG)

    def table(mesh, cache, layer, num_rows):
        return engram.DeviceTable(mesh, num_rows, layer)

    def load(cache, layer, key):
        return torch.empty((1, 384, *SHAPES[key]), device="meta", dtype=torch.bfloat16)

    original = ttnn.from_torch

    def upload(t, *args, **kw):
        if t.is_meta:
            assert t.shape[1] == 384 and kw["layout"] == ttnn.TILE_LAYOUT
            return alloc([1, 12, *t.shape[2:]], kw["dtype"], ttnn.TILE_LAYOUT)
        return original(t, *args, **kw)

    try:
        with patch.object(engram.DeviceTable, "from_cache", new=staticmethod(table)), patch.object(
            experts, "load_experts", new=load
        ), patch.object(ttnn, "from_torch", new=upload):
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
            try:
                served = ServedCache(mesh, 2, 61440)
                stage = FlashStage(mesh, Path(os.environ["DSV41_HF"]), Path("."), served)
                ids = alloc([1, 1, 640], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                record = alloc([1, 1, 1, 3], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                _inventory(stage)
                order = []
                stage(ids, record, on_ready=order.append)
                assert order == list(range(40))
            finally:
                ttnn.graph.end_graph_capture()
    finally:
        ttnn.close_mesh_device(mesh)
    print("Flash graph constructed on mock Galaxy, 40 ordered completion sites, no device results")


if __name__ == "__main__":
    main()
