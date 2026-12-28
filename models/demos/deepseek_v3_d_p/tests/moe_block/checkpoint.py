# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Model-independent scoring and load accounting for recorded MoE calls."""


import torch

import ttnn
from tt_py_test_utils_common.measure.accuracy import nrmse, pcc


def owner_rows(tensor, mesh_shape, row_blocks, chunk, width=None, pad_rows=0):
    """Undo the MoE head's TP ownership inside each SP row and drop trailing SP padding."""
    sp, tp = mesh_shape
    rows, extra = divmod(chunk, sp)
    assert not extra and row_blocks > 0 and (rows + pad_rows) % (row_blocks * tp) == 0
    shards = ttnn.get_device_tensors(tensor)
    assert len(shards) == sp * tp
    width = width or shards[0].shape[-1]
    local = (rows + pad_rows) // tp
    data = torch.stack([ttnn.to_torch(x).reshape(local, width) for x in shards])
    ordered = data.reshape(sp, tp, row_blocks, local // row_blocks, width).transpose(1, 2)
    return ordered.reshape(sp, rows + pad_rows, width)[:, :rows].reshape(chunk, width)


def routing_counts(head, num_experts: int, chips: int) -> torch.Tensor:
    """Per-(chip, local_expert) planned real-token counts from moe_head.counts."""
    epc = num_experts // chips
    return torch.stack(
        [
            ttnn.to_torch(d).reshape(-1)[i * epc : (i + 1) * epc].to(torch.int64)
            for i, d in enumerate(ttnn.get_device_tensors(head.counts))
        ]
    )


def owner_loads(counts):
    """Read each active expert once and round its assigned rows to 32-token tiles."""
    active = (counts > 0).sum(1)
    assignments = counts.sum(1)
    tiles = ((counts + 31) // 32).sum(1)
    return dict(
        active=int(active.sum()),
        max_active=int(active.max()),
        max_load=int(assignments.max()),
        tiles=int(tiles.sum()),
        active_per_chip=active.tolist(),
        assignments_per_chip=assignments.tolist(),
        tiles_per_chip=tiles.tolist(),
    )


def block_accuracy(actual, expected, packed_expected=None):
    """Score one device result against checkpoint and stored weights outside the timed region."""
    actual, expected = actual.flatten(), expected.flatten()
    result = dict(accuracy_precision="fp64", pcc=float(pcc(expected, actual)), nrmse=float(nrmse(expected, actual)))
    if packed_expected is not None:
        packed = packed_expected.flatten()
        result.update(
            packed_pcc=float(pcc(packed, actual)),
            packed_nrmse=float(nrmse(packed, actual)),
            conversion_nrmse=float(nrmse(expected, packed)),
        )
    return result
