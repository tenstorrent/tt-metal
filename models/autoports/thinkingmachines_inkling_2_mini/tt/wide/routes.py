# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic route records for the timed prefill program and its untimed replay."""

import torch

from ..roofline import VISITS


def unpack_routes(data, rows):
    """Restore face order of the 16-word assignment records, keeping the eight expert IDs."""
    if rows < 1 or tuple(data.shape) != (len(VISITS), (rows + 31) // 32, 32, 32) or data.dtype != torch.int32:
        raise ValueError("Invalid route record shape or type")
    routes = (
        data.reshape(len(VISITS), -1, 2, 16, 2, 16)
        .transpose(3, 4)
        .reshape(len(VISITS), -1, 64, 16)[:, :, :32, :8]
        .reshape(len(VISITS), -1, 8)[:, :rows]
        .contiguous()
    )
    if routes.min() < 0 or routes.max() >= 128 or (routes.sort().values.diff(dim=-1) == 0).any():
        raise ValueError("Invalid expert set in prefill records")
    return routes


def allocate_records(mesh, rows):
    import ttnn

    return [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([(rows + 31) // 32, 32, 32]), ttnn.uint32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in VISITS
    ]


def read_records(records, rows):
    import ttnn

    copies = [ttnn.get_device_tensors(t) for t in records]
    assert len(copies) == len(VISITS) and all(len(group) == 4 for group in copies)

    def gather(rank):
        return unpack_routes(torch.stack([ttnn.to_torch(group[rank]).view(torch.int32) for group in copies]), rows)

    routes = gather(0)
    for rank in range(1, 4):
        torch.testing.assert_close(routes, gather(rank), rtol=0, atol=0)
    return routes
