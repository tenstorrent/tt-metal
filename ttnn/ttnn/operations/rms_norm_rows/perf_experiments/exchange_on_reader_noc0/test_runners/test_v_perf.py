# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf-shape runner for device profiling (scripts/run_safe_pytest.sh --profile --no-py-zones <this file>).

Runs the model's call once per shape id; correctness is still checked (PCC 0.9999)."""

import os

import pytest
import ttnn

from eval.metrics import compute_metrics_torch
import os, sys

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../../../../ttnn/ttnn/operations/rms_norm_rows/perf_experiments/exchange_on_reader_noc0",
    ),
)
from rms_norm_rows_v import rms_norm_rows  # variant copy (EXCH_RISC env selects the exchange RISC)

SHAPES = {
    "perf640x5632": (1, 1, 640, 5632),
    "r1280x5632": (1, 1, 1280, 5632),
    "r640x7168": (1, 1, 640, 7168),
    "r32x5632": (1, 1, 32, 5632),
    "r640x1408": (1, 1, 640, 1408),
}


@pytest.mark.parametrize("name", ["perf640x5632"])
def test_rms_norm_rows_perf(device, name):
    import torch  # local: the ttnn tree forbids global torch imports

    _run(device, name)


# Guard set: one representative per kernel path / split shape (run alone: --profile on this test).
@pytest.mark.parametrize("name", ["r1280x5632", "r32x5632", "r640x1408"])
def test_rms_norm_rows_guard(device, name):
    import torch  # local: the ttnn tree forbids global torch imports

    _run(device, name)


def _run(device, name):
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
    if not os.environ.get("RMS_ABLATE"):  # ablated kernels are wrong by design
        assert m.pcc >= 0.9999, m.pcc
