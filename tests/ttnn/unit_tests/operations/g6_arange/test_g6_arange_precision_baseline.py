# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for g6_arange (verifier, Phase 0: float32 TILE).

g6_arange is graded bit-exactly (helpers.TOLERANCES = ("exact", None)); the PCC / abs-error /
relative-RMS / ULP / got-true-ratio figures are recorded for the report and gate together with
the bit-exact check. Shapes: the production case c1, the two scalar loose cases, and one
multi-core, multi-block case (staging depth 2, ragged split; values <= 2**24 so torch's float32
arange is the exact RNE).
"""

import pytest
import torch

import ttnn
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.g6_arange import g6_arange


def _device_tensors(t):
    try:
        parts = ttnn.get_device_tensors(t)
    except Exception:  # noqa: BLE001
        return [t]
    return list(parts) if parts else [t]


def _ulp_distance(a, b):
    # ordered int mapping of float32 bit patterns
    def ordered(x):
        i = x.contiguous().view(torch.int32).to(torch.int64)
        return torch.where(i < 0, -(i & 0x7FFFFFFF), i)

    return (ordered(a) - ordered(b)).abs()


@pytest.mark.parametrize(
    "start, end, step",
    [
        pytest.param(0, 64, 1, id="c1_0_64"),
        pytest.param(5, 133, 2, id="5_133_2"),
        pytest.param(-7, 121, 4, id="m7_121_4"),
        pytest.param(-3_000_001, 5_000_000, 7, id="multicore_multiblock"),
    ],
)
def test_g6_arange_precision_baseline(device, start, end, step):
    expected = torch.arange(start, end, step, dtype=torch.float32)
    out = g6_arange(start, end, step, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    for index, part in enumerate(_device_tensors(out)):
        actual = ttnn.to_torch(part).reshape(-1).to(torch.float32)
        assert actual.shape == expected.shape

        if expected.numel() > 1:
            pcc_ok, pcc = comp_pcc(expected, actual, 0.999999)
        else:
            pcc_ok, pcc = True, 1.0
        _, allclose_msg = comp_allclose(expected, actual)
        err = (actual.double() - expected.double()).abs()
        std = expected.double().std() if expected.numel() > 1 else torch.tensor(1.0, dtype=torch.float64)
        rel_rms = float(((actual.double() - expected.double()) ** 2).mean().sqrt() / std)
        max_ulp = int(_ulp_distance(actual, expected).max())
        nz = expected != 0
        ratio = actual[nz].double() / expected[nz].double()
        print(
            f"\n[precision_baseline] dev{index} ({start},{end},{step}) N={expected.numel()} "
            f"PCC={pcc} max_abs={float(err.max()):.3g} mean_abs={float(err.mean()):.3g} "
            f"rel_rms={rel_rms:.3g} max_ulp={max_ulp} ratio_median={float(ratio.median()):.9g} "
            f"ratio_p5={float(ratio.quantile(0.05)):.9g} ratio_p95={float(ratio.quantile(0.95)):.9g} "
            f"| {allclose_msg}"
        )
        assert pcc_ok
        assert rel_rms == 0.0
        assert max_ulp == 0
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32)), "not bit-exact"
