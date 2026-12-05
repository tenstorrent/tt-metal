# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for g6_ones.

The op computes nothing: every logical element must be the exact bit pattern of 1 in its dtype
(helpers.TOLERANCES is ("exact", None) for every dtype). The primary gate is the bit-mismatch
count (must be 0). PCC / abs errors / relative RMS / got-true ratio are recorded for the report
only: on a constant tensor PCC is degenerate and relative RMS (divided by std(ref) = 0) is undefined,
so they are not gates. Shapes are the contracted cases only (BB-22); a case outside SUPPORTED is
skipped and starts measuring once a refinement admits it.
"""

import pytest
import torch

import ttnn
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.g6_ones import g6_ones
from ttnn.operations.g6_ones.g6_ones import SUPPORTED

CASES = [
    ((1, 1, 32, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 512, 3072), ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 1, 5120), ttnn.float32, ttnn.TILE_LAYOUT),
    ((1, 1, 1024), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
]
CASE_IDS = ["c1_bf16_tile", "c2_bf16_tile", "c3_fp32_tile_h1", "c4_u32_rm"]

ONE_BITS = {ttnn.bfloat16: 0x3F80, ttnn.float32: 0x3F800000, ttnn.uint32: 0x00000001}
BITS_VIEW = {ttnn.bfloat16: torch.int16, ttnn.float32: torch.int32, ttnn.uint32: torch.int32}


@pytest.mark.parametrize("shape, dtype, layout", CASES, ids=CASE_IDS)
def test_g6_ones_precision_baseline(device, shape, dtype, layout):
    if dtype not in SUPPORTED["dtype"] or layout not in SUPPORTED["layout"]:
        pytest.skip(f"{dtype}/{layout} not in SUPPORTED yet")

    out = g6_ones(list(shape), dtype=dtype, layout=layout, device=device)
    host = ttnn.to_torch(out).contiguous()
    assert list(host.shape) == list(shape)

    bits = host.view(BITS_VIEW[dtype])
    mismatches = int((bits != ONE_BITS[dtype]).sum().item())

    got = host.to(torch.float64)
    ref = torch.ones(tuple(shape), dtype=torch.float64)
    _, pcc = comp_pcc(ref, got, 0.9999)
    _, allclose_msg = comp_allclose(ref, got)
    err = got - ref
    max_abs = float(err.abs().max())
    mean_abs = float(err.abs().mean())
    rms = float(err.pow(2).mean().sqrt())
    std_ref = float(ref.std()) if ref.numel() > 1 else 0.0
    rel_rms = rms / std_ref if std_ref > 0 else float("nan")  # undefined on a constant reference
    ratio = got / ref
    print(
        f"\nBASELINE {CASE_IDS[CASES.index((shape, dtype, layout))]}: mismatches={mismatches}/{bits.numel()} "
        f"pcc={pcc} max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} rms={rms:.3e} rel_rms={rel_rms} "
        f"ratio_median={float(ratio.median()):.6f} ratio_p5={float(ratio.quantile(0.05)) if ratio.numel() < 2**24 else 'n/a'} "
        f"ratio_p95={float(ratio.quantile(0.95)) if ratio.numel() < 2**24 else 'n/a'} | {allclose_msg}"
    )

    assert mismatches == 0, f"{mismatches} elements are not the pattern {ONE_BITS[dtype]:#x}"
    assert max_abs == 0.0
