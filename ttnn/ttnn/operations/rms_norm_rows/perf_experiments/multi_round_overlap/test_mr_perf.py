# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""multi_round_overlap perf runner. RMS_MR_VARIANT=base -> the real op (unmodified approach); mr -> variant.
RMS_MR_MIN_BR picks the variant's minimum block rows (= combine rounds per core)."""
import os

import pytest
import ttnn

from eval.metrics import compute_metrics_torch

if os.environ.get("RMS_MR_VARIANT", "mr") == "base":
    from ttnn.operations.rms_norm_rows import rms_norm_rows
else:
    from ttnn.operations.rms_norm_rows.perf_experiments.multi_round_overlap.rms_mr import rms_norm_rows

SHAPES = {
    "perf640x5632": (1, 1, 640, 5632),
    "r1280x5632": (1, 1, 1280, 5632),
    "r32x5632": (1, 1, 32, 5632),
    "r640x1408": (1, 1, 640, 1408),
    "r640x7168": (1, 1, 640, 7168),
}


@pytest.mark.parametrize("name", list(SHAPES))
def test_mr_perf(device, name):
    import torch  # local: the ttnn tree forbids global torch imports

    shape = SHAPES[name]
    torch.manual_seed(0)
    x = torch.randn(shape).to(torch.bfloat16)
    gamma = torch.randn(shape[-1]).to(torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tg = ttnn.from_torch(gamma.reshape(1, 1, 1, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    out = rms_norm_rows(tx, gamma=tg, epsilon=1e-5, compute_kernel_config=cfg)
    xf = x.float()
    ref = xf / torch.sqrt((xf * xf).mean(-1, keepdim=True) + 1e-5) * gamma.float()
    m = compute_metrics_torch(ttnn.to_torch(out), ref, readback_dtype=torch.bfloat16)
    print(f"PCC {name} {m.pcc:.6f}")
    assert m.pcc >= 0.9999, m.pcc
