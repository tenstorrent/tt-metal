# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Extended checks the verifier added for gaps found in review (Phase 0).

`dtype=` (the packed output format) is not a registry axis, so validate() never gates it, and the golden suite
reaches a non-default output dtype only through one FEATURE_CASE. These cases pin it: bf16 A with an fp32 / bfp8 /
bfp4 output, identity and swiglu (the swiglu epilogue picks its sigmoid grade from the output dtype), against
helpers.TOLERANCES keyed by the OUTPUT dtype (HiFi4, fp32 DEST).
"""

import pytest
import torch
import ttnn

from eval.golden_tests.g1_minimal_matmul.helpers import TOLERANCES
from eval.metrics import compute_metrics_torch
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul

OUT_DTYPES = [ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b]
SHAPES = [((1, 256, 512), (512, 384)), ((1, 1024, 1536), (1536, 2048))]


@pytest.mark.parametrize("swiglu", [False, True], ids=["none", "swiglu"])
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=["fp32", "bfp8", "bfp4"])
@pytest.mark.parametrize("a_shape,b_shape", SHAPES, ids=["256x512x384", "1024x1536x2048"])
def test_output_dtype_override(device, a_shape, b_shape, out_dtype, swiglu):
    torch.manual_seed(7)
    ta = ttnn.from_torch(torch.randn(a_shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(
        torch.randn(b_shape) / b_shape[0] ** 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    ref = ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float()
    if swiglu:
        g = ref.reshape(*ref.shape[:-1], ref.shape[-1] // 64, 2, 32)
        ref = (torch.nn.functional.silu(g[..., 0, :]) * g[..., 1, :]).reshape(*ref.shape[:-1], -1)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    out = g1_minimal_matmul(ta, tb, dtype=out_dtype, fuse_swiglu=swiglu, compute_kernel_config=cfg)
    assert out.dtype == out_dtype
    assert list(out.shape) == list(ref.shape)
    m = compute_metrics_torch(ttnn.to_torch(out).float(), ref, readback_dtype=torch.float32)
    pcc_min, rms_max = TOLERANCES[(out_dtype, True)]
    assert not (m.has_inf or m.has_nan)
    assert m.pcc >= pcc_min, f"PCC {m.pcc} < {pcc_min}"
    assert m.rms <= rms_max, f"relative RMS {m.rms} > {rms_max}"
