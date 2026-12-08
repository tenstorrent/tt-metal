# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for swa_halo_attention: PCC, max / mean abs error, relative RMS and the got/true ratio over the
real rows of all 8 chips against the fp64 reference, for three chunk geometries (the op has one tensor shape)."""

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc
from eval.golden_tests.swa_halo_attention.helpers import Case, call, read_back
from eval.golden_tests.swa_halo_attention import reference as R
from ttnn.operations.swa_halo_attention import swa_halo_attention

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True),
]


@pytest.mark.parametrize(
    "chunk", [(1, 5120, 10240), (0, 1280, 6400), (1, 5120, 9000)], ids=["steady", "sp_wrapped", "partial"]
)
def test_precision_baseline(mesh_device, chunk):
    slot, start, end = chunk
    case = Case(mesh_device, seed=7, slot=slot, start=start, end=end)
    exp, _ = case.expected(case.ring())
    got = read_back(call(swa_halo_attention, case))
    pos = R.chunk_positions(start)
    a = torch.cat([got[i][0, 0][pos[i // R.TP] < end] for i in range(8)]).double()
    e = torch.cat([exp[i][0, 0][pos[i // R.TP] < end] for i in range(8)]).double()
    _, pcc = comp_pcc(e, a, 0.99999)
    _, allclose = comp_allclose(e, a)
    err = (a - e).abs()
    rel_rms = float(((a - e).pow(2).mean().sqrt() / e.pow(2).mean().sqrt()))
    big = e.abs() > 0.1
    ratio = (a[big] / e[big])[:: max(1, int(big.sum()) // 1_000_000)][:1_000_000]
    print(
        f"PRECISION {chunk}: pcc {pcc:.8f} max_abs {float(err.max()):.5f} mean_abs {float(err.mean()):.6f} "
        f"rel_rms {rel_rms:.6f} ratio median {float(ratio.median()):.6f} spread(p1-p99) "
        f"{float(ratio.quantile(0.01)):.4f}..{float(ratio.quantile(0.99)):.4f} | {allclose}"
    )
    assert pcc >= 0.99999 and torch.isfinite(a).all()
