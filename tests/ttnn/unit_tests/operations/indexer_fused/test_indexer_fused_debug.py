# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Debug probes for indexer_fused (kept as a record of the debugging). Prints the key rows the op writes into the
cache next to the reference, per device, for the first chunk of the schedule."""

import pytest
import torch
import ttnn

from ttnn.operations.indexer_fused import indexer_fused
from eval.golden_tests.indexer_fused.helpers import IndexerCase, NUM_LAYERS
from tests.ttnn.unit_tests.operations.indexer_fused.test_indexer_fused import FABRIC_PARAMS, KIMI, _axes, _inputs
from eval.golden_tests.indexer_fused.topology import system_mesh_shape


@pytest.mark.parametrize("device_params", [FABRIC_PARAMS], indirect=True, ids=["fabric"])
@pytest.mark.parametrize("mesh_device", [system_mesh_shape()], indirect=True, ids=["system_mesh"])
def test_cache_rows_chunk0(mesh_device):
    axes = _axes(0, ttnn.Topology.Linear, 1, False)
    case = IndexerCase(_inputs(128, KIMI), mesh_device=mesh_device, extras={"seed": 42}, op=indexer_fused, **axes)
    print(
        "host sums",
        float(case.hidden.float().abs().sum()),
        float(case.wk.float().abs().sum()),
        float(case.k_norm_weight.float().abs().sum()),
        torch.randn(3),
    )
    before = case.read_cache()
    case.call()
    after = case.read_cache()
    _, _, writes = case.reference(0)
    b = case.slot * NUM_LAYERS + case.layer
    for dev, (rows, vals) in sorted(writes.items()):
        got = after[dev][b, 0, rows].float()
        print(
            f"  sums: before {before[dev].float().abs().sum():.3f} after {after[dev].float().abs().sum():.3f} "
            f"ref {vals.float().abs().sum():.3f} got {got.abs().sum():.3f} shape {tuple(after[dev].shape)} b={b}"
        )
        print(f"device {dev}: rows {rows.tolist()[:4]}..{rows.tolist()[-1:]} n={rows.numel()}")
        for r in range(0, rows.numel(), 32):
            g, e = got[r : r + 32], vals[r : r + 32]
            print(
                f"  tile-row {r // 32}: got mean {g.mean():+.4f} std {g.std():.4f} | ref mean {e.mean():+.4f} "
                f"std {e.std():.4f} | max|d| {(g - e).abs().max():.4f}"
            )
            print(
                "    got[0,:6]",
                [round(v, 3) for v in g[0, :6].tolist()],
                "ref",
                [round(v, 3) for v in e[0, :6].tolist()],
            )
        changed = (after[dev] != before[dev]).any(dim=-1)
        print(f"  changed rows total {int(changed.sum())}")
