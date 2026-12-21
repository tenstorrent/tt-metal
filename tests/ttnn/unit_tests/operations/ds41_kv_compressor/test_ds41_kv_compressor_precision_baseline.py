# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline: latent vs the fp32 torch reference of steps 1-3 (before its bf16 rounding too), plus
the bf16-ulp statistics the golden suite gates on. Prints a table row per shape (run with -s)."""

import pytest
import torch
import ttnn

from ds41_kvc_reference import (
    bf16,
    bf16_ulp_diff,
    expected_records,
    make_inputs,
    pytorch_latent,
    pytorch_pool,
    rows2d,
    to_device,
)
from ttnn.operations.ds41_kv_compressor import ds41_kv_compressor

EPS = 1e-6


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


@pytest.mark.parametrize("rows,ratio", [(640, 2), (1024, 1), (256, 2)], ids=["r2_640", "r1_1024", "r2_256"])
def test_precision_baseline(device, rows, ratio):
    torch.manual_seed(7)
    n = rows // ratio
    p, w, c, s = make_inputs(rows, ratio)
    latent_t, records_t = ds41_kv_compressor(*to_device(p, w, c, s, device), valid=n, eps=EPS)
    got = rows2d(latent_t).float()
    ref_bf16 = pytorch_latent(p, w, ratio=ratio, eps=EPS)
    x = pytorch_pool(p, ratio)
    ref_fp32 = w.reshape(1, -1) * (x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS))  # no rounding at all

    pcc = _pcc(got, ref_fp32)
    err = (got - ref_fp32).abs()
    rel_rms = float(((got - ref_fp32).pow(2).mean().sqrt() / ref_fp32.pow(2).mean().sqrt()))
    ulp = bf16_ulp_diff(got, ref_bf16)
    ratio_med = float((got / ref_fp32).median())
    ratio_spread = float((got / ref_fp32).std())
    records_ok = bool(torch.equal(rows2d(records_t).to(torch.uint8), expected_records(got, c, s, n)))
    print(
        f"\nPRECISION {rows}x{512 * ratio}: pcc {pcc:.7f} max_abs {float(err.max()):.3e} mean_abs {float(err.mean()):.3e} "
        f"rel_rms {rel_rms:.3e} | vs bf16 ref: max_ulp {int(ulp.max())} diff_frac {float((ulp > 0).float().mean()):.2e} "
        f"| got/true median {ratio_med:.6f} spread {ratio_spread:.2e} | records exact {records_ok}"
    )
    assert pcc >= 0.99999
    assert rel_rms <= 4e-3  # bf16 output rounding (~2^-9 relative)
    assert int(ulp.max()) <= 1
    assert records_ok
