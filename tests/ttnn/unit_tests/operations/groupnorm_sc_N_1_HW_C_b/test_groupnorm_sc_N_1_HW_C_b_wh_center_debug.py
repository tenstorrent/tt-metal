# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Refinement 20 debug (DO NOT DELETE): the Wormhole-only centered-moments path (GN_CENTERED_MOMENTS in the compute
kernel). Small DRAM TILE shapes, compared against an fp64 torch group_norm of the bf16 input; prints the relative RMS
and, for the deterministic case, the per-row / per-channel error pattern so a broken stage is visible:
  - stats wrong (center_t2 / finalize): every channel of a group off by the same factor;
  - pass-2 seed wrong (c_hi / c_lo bank pairs): an additive per-channel offset;
  - recenter in-place rewrite wrong: channel tiles swapped / shifted.
"""

import pytest
import torch
import ttnn

from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

EPS = 1e-5


def _ref(x, G, gamma=None, beta=None):
    N, _, HW, C = x.shape
    out = torch.nn.functional.group_norm(
        x.double().squeeze(1).permute(0, 2, 1),
        G,
        weight=None if gamma is None else gamma.double(),
        bias=None if beta is None else beta.double(),
        eps=EPS,
    )
    return out.permute(0, 2, 1).unsqueeze(1)


def _run(device, x, G, gamma=None, beta=None):
    C = x.shape[-1]
    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    kw = {}
    if gamma is not None:
        kw["gamma"] = ttnn.from_torch(gamma.reshape(1, 1, 1, C), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    if beta is not None:
        kw["beta"] = ttnn.from_torch(beta.reshape(1, 1, 1, C), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    return ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(tt_x, G, eps=EPS, **kw)).double()


def _rel_rms(a, e):
    return ((a - e).pow(2).mean().sqrt() / e.std()).item()


@pytest.mark.parametrize("mean", [0.0, 100.0], ids=["mean0", "mean100"])
@pytest.mark.parametrize("affine", [False, True], ids=["plain", "affine"])
def test_small(device, mean, affine):
    torch.manual_seed(0)
    shape, G = (1, 1, 64, 64), 2
    x = (torch.randn(shape) + mean).to(torch.bfloat16)
    gamma = beta = None
    if affine:
        torch.manual_seed(1)
        gamma, beta = torch.randn(64).to(torch.bfloat16), torch.randn(64).to(torch.bfloat16)
    exp = _ref(x, G, gamma, beta)
    got = _run(device, x, G, gamma, beta)
    err = _rel_rms(got, exp)
    d = (got - exp)[0, 0]
    print(f"\nmean={mean} affine={affine}: rel RMS {err:.5f}")
    print("  per-channel mean diff (first 8 / 32..39):", d.mean(0)[:8].tolist(), d.mean(0)[32:40].tolist())
    print("  per-channel ratio got/exp std:", (got[0, 0].std(0) / exp[0, 0].std(0))[:4].tolist())
    print("  got[0,:4]", got[0, 0, 0, :4].tolist(), " exp[0,:4]", exp[0, 0, 0, :4].tolist())
    assert err < 0.01


def test_deterministic_ramp(device):
    """x[r, c] = r / 8 (+ 100 offset): every channel of a group has the same statistics; mean / var hand-checkable."""
    HW, C, G = 64, 64, 2
    r = torch.arange(HW, dtype=torch.float32).reshape(HW, 1) / 8.0
    x = (r.expand(HW, C) + 100.0).reshape(1, 1, HW, C).to(torch.bfloat16)
    exp = _ref(x, G)
    got = _run(device, x, G)
    print("\nramp: rel RMS", _rel_rms(got, exp))
    print("  exp col0 rows 0..3", exp[0, 0, :4, 0].tolist())
    print("  got col0 rows 0..3", got[0, 0, :4, 0].tolist())
    print("  got row0 cols 0..7", got[0, 0, 0, :8].tolist(), "cols 32..39", got[0, 0, 0, 32:40].tolist())
    assert _rel_rms(got, exp) < 0.01
