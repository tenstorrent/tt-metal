# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for g6_split.

g6_split is an exact copy (helpers.TOLERANCES = ("exact", None)): the expected
baseline is PCC = 1, zero abs error, zero relative RMS, zero ULP / bit
mismatches, and a got/true ratio of exactly 1.0 with zero spread. The metrics
are recorded anyway so any drift (a value routed through another format, a
wrong page) shows up as a number, not only as a failed bit gate.
"""

import pytest
import torch

import ttnn
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.g6_split import g6_split

SHAPES = [
    pytest.param((1, 1, 64, 256), 64, 3, id="small-d3"),
    pytest.param((1, 2, 128, 64), 96, 2, id="medium-d2-short-last"),
    pytest.param((3, 2, 64, 64), 2, 0, id="medium-d0"),
    pytest.param((1, 1, 32, 248320), 62080, 3, id="prod-d3"),
]


def _metrics(got, ref):
    got32, ref32 = got.float(), ref.float()
    _, pcc = comp_pcc(ref32, got32, pcc=0.0)
    _, allclose_msg = comp_allclose(ref32, got32)
    err = got32 - ref32
    rel_rms = (err.pow(2).mean().sqrt() / ref32.std()).item()
    ulp = (got.view(torch.int16).int() - ref.view(torch.int16).int()).abs()
    nz = ref32 != 0
    ratio = got32[nz] / ref32[nz]
    sample = ratio[: 2**22]  # torch.quantile caps the input size
    return {
        "pcc": float(pcc),
        "allclose": allclose_msg,
        "max_abs": err.abs().max().item(),
        "mean_abs": err.abs().mean().item(),
        "rel_rms": rel_rms,
        "max_ulp": int(ulp.max().item()),
        "bit_mismatch": int((ulp != 0).sum().item()),
        "ratio_median": ratio.median().item(),
        "ratio_p5": sample.quantile(0.05).item(),
        "ratio_p95": sample.quantile(0.95).item(),
        "ratio_min": ratio.min().item(),
        "ratio_max": ratio.max().item(),
    }


@pytest.mark.parametrize("shape,split_size,dim", SHAPES)
def test_g6_split_precision_baseline(device, shape, split_size, dim):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    ref = [p.contiguous() for p in torch.split(x, split_size, dim)]
    x_tt = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = g6_split(x_tt, split_size, dim=dim)
    assert len(out) == len(ref)
    got = torch.cat([ttnn.to_torch(p).to(torch.bfloat16).reshape(-1) for p in out])
    exp = torch.cat([r.reshape(-1) for r in ref])
    m = _metrics(got, exp)
    print(f"\nPRECISION {shape} s={split_size} d={dim}: {m}")
    # Exact-copy gate: PCC and relative RMS as check_output pairs them, plus bit equality.
    assert m["pcc"] >= 0.999999
    assert m["rel_rms"] == 0.0
    assert m["bit_mismatch"] == 0
    assert m["ratio_min"] == 1.0 and m["ratio_max"] == 1.0
