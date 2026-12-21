# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of ds41_kv_compressor: every value of every SUPPORTED axis in at least one case (ratio 2 / 1,
rows 256 / 512 / 640 / 1024, tail full / partial; dtype float32, TILE, DRAM interleaved, fp32_dest_acc_en True and
bf16_rounding "rne" are single-valued and in every case), plus the smallest (rows 256) and the largest (rows 1024,
both ratios) golden inputs. Each case is checked with the golden suite's own reference (ds41_kvc_reference.py, the
golden helpers) and tolerances (test_ds41_kv_compressor.py): latent rows < valid at most 1 bf16 ulp off with at most
1e-3 of the values differing; records byte-exact against encode_rows(RoPE + zeroing of the op's own latent); two
calls byte-identical. Called through the acceptance suite's route fixture."""

import pytest
import torch
import ttnn

from ds41_kvc_reference import bf16_ulp_diff, expected_records, make_inputs, pytorch_latent, rows2d, to_device
from test_acceptance import ds41_kv_compressor_op  # noqa: F401  (the route fixture)

EPS = 1e-6
D = 512


@pytest.mark.parametrize(
    "rows, ratio, valid_off",
    [
        pytest.param(256, 2, 0, id="r2_256_full_smallest"),
        pytest.param(256, 1, 5, id="r1_256_partial"),
        pytest.param(512, 1, 31, id="r1_512_partial"),
        pytest.param(640, 2, 17, id="r2_640_partial"),
        pytest.param(640, 1, 0, id="r1_640_full"),
        pytest.param(1024, 2, 0, id="r2_1024_full_largest"),
        pytest.param(1024, 1, 0, id="r1_1024_full_largest"),
    ],
)
def test_golden_cut(device, ds41_kv_compressor_op, rows, ratio, valid_off):
    op = ds41_kv_compressor_op
    torch.manual_seed(42)
    n = rows // ratio
    valid = n - valid_off
    p, w, cos, sin = make_inputs(rows, ratio)
    tt = to_device(p, w, cos, sin, device)

    latent_t, records_t = op(*tt, valid=valid, eps=EPS)
    assert list(latent_t.shape) == [1, 1, n, D] and latent_t.dtype == ttnn.bfloat16
    assert latent_t.layout == ttnn.TILE_LAYOUT
    assert list(records_t.shape) == [1, 1, n, 320] and records_t.dtype == ttnn.uint8
    assert records_t.layout == ttnn.ROW_MAJOR_LAYOUT

    latent = rows2d(latent_t).float()
    records = rows2d(records_t).to(torch.uint8)
    ref = pytorch_latent(p, w, ratio=ratio, eps=EPS)
    d = bf16_ulp_diff(latent[:valid], ref[:valid])
    frac = (d > 0).float().mean().item() if valid else 0.0
    assert valid == 0 or int(d.max()) <= 1, f"latent max ulp {int(d.max())}"
    assert frac <= 1e-3, f"latent diff fraction {frac:.3e}"

    expected = expected_records(latent, cos, sin, valid)
    bad = (records != expected).any(-1)
    assert not bad.any(), f"{int(bad.sum())} / {n} record rows differ; first row {int(bad.nonzero()[0])}"

    latent2_t, records2_t = op(*tt, valid=valid, eps=EPS)
    assert torch.equal(rows2d(records2_t).to(torch.uint8), records)
    l1 = latent[:valid].to(torch.bfloat16).view(torch.int16)
    l2 = rows2d(latent2_t)[:valid].to(torch.bfloat16).view(torch.int16)
    assert torch.equal(l1, l2)
