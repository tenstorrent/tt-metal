# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Single-chip Flash geometry checks using the actual shared kernels."""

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


@pytest.mark.parametrize("saturated", [False, True])
def test_gdp_scan(device, saturated):
    t, h = 640, 10
    g = torch.Generator().manual_seed(518)

    def normal(*shape):
        return torch.randn(*shape, generator=g).bfloat16().float()

    q = normal(t, h, 128)
    k = normal(t, h, 3, 128)
    v = normal(t, h, 3, 64)
    decay = torch.full((t, h), -20.0) if saturated else -0.01 * normal(t, h).abs()
    beta = normal(t, h, 3)
    initial = normal(h, 64, 128) * 0.01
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
    scan = local_recurrence(device)
    state = ttnn.from_torch(
        initial.transpose(1, 2).contiguous().unsqueeze(0), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )
    result = scan(**inputs, actual_start=make_actual_start(device), initial_state=state, beta_logits_column_offset=0)
    y = ttnn.to_torch(result.output).reshape(h, t, STEPS, 64)[:, :, 2].transpose(0, 1)
    final = ttnn.to_torch(result.final_state)[0].transpose(1, 2)
    errors = relative(y, expected), relative(final, expected_state)
    print("GDP local output and carry relative errors", errors)
    assert max(errors) <= 0.02


def test_sparse_mqa(device):
    g = torch.Generator().manual_seed(945)
    q, k, v = [
        torch.randn(*shape, generator=g).bfloat16()
        for shape in [(1, 32, 160, 256), (1, 1, 2560, 256), (1, 1, 2560, 256)]
    ]
    positions = torch.arange(160)[:, None] + 2000
    ids = torch.arange(2048)[None, :] + (positions - 2047).clamp_min(0)
    ids[ids > positions] = -1

    def upload(x, dtype=ttnn.bfloat16):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    out = ttnn.transformer.sparse_sdpa(
        upload(torch.cat((torch.zeros_like(q), q), dim=-1)),
        upload(torch.cat((v, k), dim=-1)),
        upload(ids.int()[None, None], ttnn.uint32),
        v_dim=256,
        kv_format=ttnn.transformer.SparseKVFormat.BF16,
        scale=256**-0.5,
        k_chunk_size=128,
    )
    valid = (torch.arange(2560) <= positions) & (torch.arange(2560) > positions - 2048)
    expected = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=valid)
    error = relative(ttnn.to_torch(out), expected)
    print("Sparse MQA relative error", error)
    assert error <= 0.10
