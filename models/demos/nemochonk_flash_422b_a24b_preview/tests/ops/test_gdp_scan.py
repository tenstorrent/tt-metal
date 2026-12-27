# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check Kimi’s direct recurrence against the three-update Flash reference on one owner."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import make_actual_start
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference, l2norm
from models.demos.nemochonk_flash_422b_a24b_preview.tests.gdp_reference import local_recurrence, scan_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.tt.gdp_block import STEPS


def relative(a, b):
    assert a.shape == b.shape
    return ((a.float() - b).norm() / b.norm()).item()


@pytest.mark.parametrize(
    "t,h,mode", [(640, 10, "normal"), (640, 10, "floor"), (2560, 3, "constant"), (2560, 3, "floor"), (2560, 3, "mixed")]
)
def test_gdp_scan(device, t, h, mode):
    g = torch.Generator().manual_seed(518 if t == 640 else 7)

    def normal(*shape):
        return torch.randn(*shape, generator=g).bfloat16().float()

    q = normal(t, h, 128)
    k = normal(t, h, 3, 128)
    v = normal(t, h, 3, 64)
    decay = -0.01 * normal(t, h).abs() if mode == "normal" else torch.full((t, h), 0.0 if mode == "constant" else -20.0)
    beta = normal(t, h, 3)
    initial = normal(h, 64, 128) * 0.01 if t == 640 else torch.randn(h, 64, 128, generator=g)
    if mode == "mixed":
        decay = torch.where(normal(t, h) > 0, -20.0, 0.0)
    expected_state = initial.clone()
    expected = NemoChonkReference._delta_product(
        SimpleNamespace(nh=3, nv=h, dv=64),
        expected_state,
        l2norm(q, 1e-6) * 128**-0.5,
        l2norm(k, 1e-6),
        v,
        decay.bfloat16().float().exp(),
        beta.sigmoid(),
    )

    def upload(x):
        return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    inputs = {name: upload(x) for name, x in scan_inputs(q, k, v, decay, beta).items()}
    scan = local_recurrence(device, rows=t, heads=h)
    state = ttnn.from_torch(
        initial.transpose(1, 2).contiguous().unsqueeze(0), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )
    result = scan(**inputs, actual_start=make_actual_start(device), initial_state=state, beta_logits_column_offset=0)
    updates = ttnn.to_torch(result.output).reshape(h, t, STEPS, 64)
    assert updates.isfinite().all() and updates[:, :, :2].count_nonzero() == 0
    y = updates[:, :, 2].transpose(0, 1)
    final = ttnn.to_torch(result.final_state)[0].transpose(1, 2)
    errors = relative(y, expected), relative(final, expected_state)
    print("GDP local output and carry relative errors", errors)
    assert max(errors) <= 0.02
