# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on its one supported call (glm53_q_a_proj_rows, HiFi2, fp32 DEST,
bf16 partials on the links, fp32 cross-chip adds in DEST). The op supports a single shape, so the three cases vary
the input distribution instead: the golden suite's (randn A, randn W / sqrt(K)), a 4x larger dynamic range, and a
non-zero-mean one (uniform A, W), where cancellation is low and relative error is easiest to see.

Reports per device PCC, max / mean abs error, relative RMS and the got/true ratio (median and 5-95% spread over
elements with |true| above 10% of its RMS). Asserts the golden relative-RMS cap (helpers.TOLERANCES[bfloat8_b]) on
every case and the golden PCC floor on the zero-mean cases only: on the uniform case the outputs barely vary around
their mean, so PCC measures the HiFi2 bias (median ratio ~0.9973: SrcB = A keeps 1+6 of bf16's 1+7 mantissa bits,
an expected ~0.28% truncation) rather than the op's error; its relative RMS is the smallest of the three."""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from models.common.metrics import comp_allclose, compute_pcc
from tests.ttnn.unit_tests.operations.matmul_reduce_scatter.test_matmul_reduce_scatter import (
    FABRIC, MESH, G, K, M, N, _call, _reference,
)

CASES = {  # name: (inputs, zero-mean output -> PCC is gated)
    "randn_w_over_sqrtK": (lambda: (torch.randn(1, G, 1, 1, M, K), torch.randn(1, G, K, N) * K**-0.5), True),
    "randn_x4_range": (lambda: (torch.randn(1, G, 1, 1, M, K) * 4.0, torch.randn(1, G, K, N) * 4.0 * K**-0.5), True),
    "uniform_positive": (lambda: (torch.rand(1, G, 1, 1, M, K), torch.rand(1, G, K, N) / K), False),
}


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, case):
    torch.manual_seed(42)
    make, gate_pcc = CASES[case]
    a, w = make()
    a = a.to(torch.bfloat16)
    w = quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = _call(ta, tw)
    want = _reference(a, w)
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    for p, t in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(t).float()
        ref = want[p].float()
        pcc = float(compute_pcc(got, ref))
        _, allclose = comp_allclose(got, ref)
        err = (got - ref).abs()
        rms = float((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        big = ref.abs() > 0.1 * ref.pow(2).mean().sqrt()
        ratio = (got[big] / ref[big]).flatten()
        q = torch.quantile(ratio[: 1 << 20].double(), torch.tensor([0.05, 0.5, 0.95], dtype=torch.double))
        print(
            f"PRECISION {case} dev{p}: pcc {pcc:.6f} max_abs {err.max().item():.4g} mean_abs {err.mean().item():.4g} "
            f"rel_rms {rms:.5f} ratio median {q[1].item():.5f} [p5 {q[0].item():.5f}, p95 {q[2].item():.5f}] ({allclose})"
        )
        assert rms <= rms_max, f"{case} device {p}: rel_rms {rms} > {rms_max}"
        assert pcc >= pcc_min or not gate_pcc, f"{case} device {p}: pcc {pcc} < {pcc_min}"
