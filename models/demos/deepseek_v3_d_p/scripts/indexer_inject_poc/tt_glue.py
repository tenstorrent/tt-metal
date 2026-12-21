# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Hand a forced top-k selection to the TT prefill path as a GLM-5.3 shared layer receives one.

A rank whose first layer is ``shared`` (TtPrefillTransformer.receives_indexer_indices) takes the upstream
rank's top-k through ``TtPrefillRuntime.prefill_chunk(indexer_indices=...)``; traced, the runtime copies it
into its persistent seed buffer before the replay. The tensor is the one the D2D boundary carries:
``indexer_indices_global_spec`` ([1, 1, sp * rows, tp * k] uint32, ROW_MAJOR, DRAM) sharded with dim 2 over
the SP mesh axis and dim 3 over TP (prefill_runner INDEX_MAPPER_CONFIG), so chip (s, t) holds
[1, 1, rows, k]: the top-k of its own query rows, ``rows = chunk / (sp * tp)``.

Host-side builders need only torch; ``to_device`` imports ttnn when called.
"""

import torch

from .layout import GLM53_8X4, StageLayout
from .patterns import SENTINEL


def per_chip_shape(layout: StageLayout = GLM53_8X4, topk: int = 2048, forward_chunks: int = 1) -> tuple:
    """ttMLA.indexer_indices_shape() at TP > 1, stacked chunk-major for a packed forward."""
    return (1, 1, layout.stripe_rows * forward_chunks, topk)


def to_global_host(indices: torch.Tensor, layout: StageLayout = GLM53_8X4) -> torch.Tensor:
    """[S, k] chunk selection (row t = the chunk's t-th query) -> [1, 1, sp * rows, tp * k] in mesh order."""
    S, k = indices.shape
    assert S == layout.chunk, f"one chunk of {layout.chunk} rows, got {S}"
    r = layout.stripe_rows
    out = torch.empty(1, 1, layout.sp * r, layout.tp * k, dtype=torch.int64)
    for chip in range(layout.num_chips):
        s, t = layout.coord(chip)
        q = layout.query_rows(chip)
        out[0, 0, s * r : (s + 1) * r, t * k : (t + 1) * k] = indices[q.start : q.stop]
    return out


def from_global_host(host: torch.Tensor, layout: StageLayout = GLM53_8X4) -> torch.Tensor:
    _, _, R, K = host.shape
    r, k = R // layout.sp, K // layout.tp
    rows = []
    for chip in range(layout.num_chips):
        s, t = layout.coord(chip)
        rows.append(host[0, 0, s * r : (s + 1) * r, t * k : (t + 1) * k])
    return torch.cat(rows)


def chip_block(host: torch.Tensor, chip: int, layout: StageLayout = GLM53_8X4) -> torch.Tensor:
    """What ShardTensor2dMesh(dims=(2, 3)) puts on ``chip``: the device shape, per_chip_shape()."""
    s, t = layout.coord(chip)
    _, _, R, K = host.shape
    r, k = R // layout.sp, K // layout.tp
    return host[:, :, s * r : (s + 1) * r, t * k : (t + 1) * k]


def check_device_contract(indices: torch.Tensor, start: int) -> None:
    """What the device path relies on and does not check itself: in-range uint32, causal, no empty row."""
    valid = indices != SENTINEL
    assert int(indices.min()) >= 0 and int(indices.max()) <= SENTINEL, "uint32 range"
    q = torch.arange(start, start + indices.shape[0]).unsqueeze(1)
    assert bool(((indices <= q) | ~valid).all()), "a selected position is past its query"
    assert bool(valid.any(dim=1).all()), "an all-sentinel row: softmax over no keys"


def to_device(indices: torch.Tensor, mesh_device, start: int, layout: StageLayout = GLM53_8X4):
    """The device tensor for prefill_chunk(indexer_indices=...): uint32 ROW_MAJOR DRAM, per-chip
    per_chip_shape(). Build it before trace capture or copy it in eagerly; the runtime owns the persistent seed."""
    import ttnn

    check_device_contract(indices, start)
    assert tuple(mesh_device.shape) == (layout.sp, layout.tp), "SP on mesh axis 0, as the production stage"
    return ttnn.from_torch(
        to_global_host(indices, layout),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(layout.sp, layout.tp), dims=(2, 3)),
    )
