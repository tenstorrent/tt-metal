# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for gen_gather (verifier).

gen_gather is a pure bit copy (helpers.TOLERANCES = "exact"), so the gate is bit equality and the
expected numbers are PCC = 1, every abs error = 0, relative RMS = 0, max ULP distance = 0 and a
got/true ratio of exactly 1.0 everywhere. The usual metrics are still recorded so a regression
(e.g. a float32 value routed through a 19-bit operand format, a NaN rewritten, an off-by-one
address) shows up as a number, not only as a failed assert.

Production cases only (BB-22): c1, c2 (bf16, regime A), the c3 shape (bf16 pin, regime B) and
c3 float32. A dtype outside SUPPORTED is measured through the plan + descriptor directly (the
same single program the entry point dispatches) so its baseline is known before it is claimed.
"""

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc

from ttnn.operations.gen_gather import gen_gather, gen_gather_plan
from ttnn.operations.gen_gather.gen_gather import SUPPORTED
from ttnn.operations.gen_gather.gen_gather_program_descriptor import create_program_descriptor

_BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}
_TORCH = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}

CASES = {
    "c1_bf16": (((1, 1, 32, 2048), (1, 1, 32, 64)), ttnn.bfloat16),
    "c2_bf16": (((1, 1, 32, 32768), (1, 1, 32, 128)), ttnn.bfloat16),
    "c3shape_bf16": (((1, 1, 1024, 256), (1, 1, 1024, 256)), ttnn.bfloat16),
    "c3_fp32": (((1, 1, 1024, 256), (1, 1, 1024, 256)), ttnn.float32),
}


def _run(x_dev, idx_dev, dtype, idx_shape):
    if dtype in SUPPORTED["dtype"]:
        return gen_gather(x_dev, 3, idx_dev)
    plan = gen_gather_plan(x_dev, 3, idx_dev)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(idx_shape)), dtype, ttnn.TILE_LAYOUT, x_dev.device(), x_dev.memory_config()
    )
    return ttnn.generic_op([x_dev, idx_dev, out], create_program_descriptor(plan, x_dev, idx_dev, out))


def _ulp_distance(a, b, bits):
    """Max distance between the ordered integer encodings of two float tensors."""
    ai = a.contiguous().view(bits).to(torch.int64)
    bi = b.contiguous().view(bits).to(torch.int64)
    sign = 1 << (16 if bits == torch.int16 else 32) - 1

    def ordered(v):
        return torch.where(v < 0, -(v + sign), v)

    return int((ordered(ai) - ordered(bi)).abs().max())


@pytest.mark.parametrize("case", list(CASES))
def test_gen_gather_precision_baseline(device, case):
    (x_shape, idx_shape), dtype = CASES[case]
    tdt = _TORCH[dtype]
    bits = _BITS[tdt]
    torch.manual_seed(0)
    x = torch.randn(x_shape, dtype=torch.float32).to(tdt)
    index = torch.randint(0, x_shape[-1], idx_shape, dtype=torch.int32)
    expected = torch.gather(x.view(bits), 3, index.to(torch.int64)).view(tdt)

    x_dev = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    idx_dev = ttnn.from_torch(index, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    actual = ttnn.to_torch(_run(x_dev, idx_dev, dtype, idx_shape)).to(tdt)

    _, pcc = comp_pcc(expected, actual)
    _, allclose_msg = comp_allclose(expected, actual)
    e32, a32 = expected.float(), actual.float()
    err = (a32 - e32).abs()
    rel_rms = float(torch.sqrt(((a32 - e32) ** 2).mean()) / e32.std())
    nz = e32 != 0
    ratio = a32[nz] / e32[nz]
    r_med = float(ratio.median())
    r_p5, r_p95 = (float(q) for q in torch.quantile(ratio[:100000], torch.tensor([0.05, 0.95])))
    ulp = _ulp_distance(actual, expected, bits)
    bit_mismatches = int((actual.view(bits) != expected.view(bits)).sum())
    print(
        f"BASELINE {case}: pcc={float(pcc):.6f} max_abs={float(err.max()):.3g} mean_abs={float(err.mean()):.3g} "
        f"rel_rms={rel_rms:.3g} max_ulp={ulp} ratio_median={r_med:.6f} ratio_p5..p95={r_p5:.6f}..{r_p95:.6f} "
        f"bit_mismatches={bit_mismatches} ({allclose_msg})"
    )
    # Exact op: the only acceptable baseline is a bit-identical result.
    assert bit_mismatches == 0
    assert ulp == 0
    assert float(pcc) >= 0.999999 and rel_rms == 0.0
