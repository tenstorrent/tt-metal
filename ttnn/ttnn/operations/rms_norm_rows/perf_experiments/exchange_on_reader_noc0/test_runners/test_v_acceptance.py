# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for rms_norm_rows (frozen once committed: fix the op, not this test)."""

import pytest
import ttnn

from eval.metrics import compute_metrics_torch
from eval.golden_tests.rms_norm_rows.helpers import TOLERANCES
import os, sys

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../../../../ttnn/ttnn/operations/rms_norm_rows/perf_experiments/exchange_on_reader_noc0",
    ),
)
from rms_norm_rows_v import rms_norm_rows  # variant copy (EXCH_RISC env selects the exchange RISC)

PCC_REQUIRED = 0.9999  # task precision contract
RMS_MAX = TOLERANCES[ttnn.bfloat16][1]


def _reference(x, gamma, eps):
    import torch  # local: the ttnn tree forbids global torch imports

    xf = x.float()
    rms = torch.sqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    return xf / rms * gamma.float().reshape(-1)


def _config(fidelity=ttnn.MathFidelity.HiFi4):
    import torch  # local: the ttnn tree forbids global torch imports

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fidelity
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    return cfg


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 32, 32),  # single tile
        (1, 1, 64, 256),  # multi-tile
        (1, 1, 96, 2048),  # non-square
        (1, 1, 640, 5632),  # perf shape (many row-groups x hidden blocks)
        (1, 1, 1280, 1408),  # several tile-rows per core
    ],
)
def test_rms_norm_rows(device, shape):
    import torch  # local: the ttnn tree forbids global torch imports

    torch.manual_seed(42)
    eps = 1e-5
    W = shape[-1]
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    gamma = torch.randn(W, dtype=torch.float32).to(torch.bfloat16)
    expected = _reference(x, gamma, eps)

    tx = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tg = ttnn.from_torch(
        gamma.reshape(1, 1, 1, W),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = rms_norm_rows(tx, gamma=tg, epsilon=eps, compute_kernel_config=_config())

    assert list(out.shape) == list(shape)
    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.TILE_LAYOUT
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    m = compute_metrics_torch(ttnn.to_torch(out), expected, readback_dtype=torch.bfloat16)
    assert not m.has_nan and not m.has_inf
    assert m.pcc >= PCC_REQUIRED, f"pcc {m.pcc}"
    assert m.rms <= RMS_MAX, f"rel rms {m.rms}"


def test_rms_norm_rows_default_config(device):
    import torch  # local: the ttnn tree forbids global torch imports

    torch.manual_seed(42)
    shape = (1, 1, 64, 512)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    gamma = torch.randn(shape[-1], dtype=torch.float32).to(torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tg = ttnn.from_torch(gamma.reshape(1, 1, 1, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out = rms_norm_rows(tx, gamma=tg)
    m = compute_metrics_torch(ttnn.to_torch(out), _reference(x, gamma, 1e-5), readback_dtype=torch.bfloat16)
    assert m.pcc >= PCC_REQUIRED and m.rms <= RMS_MAX


def test_rms_norm_rows_rejects_bad_inputs(device, expect_error):
    import torch  # local: the ttnn tree forbids global torch imports

    x = ttnn.from_torch(
        torch.randn(1, 1, 64, 128).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    g_bad = ttnn.from_torch(
        torch.randn(1, 1, 1, 96).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error((ValueError, RuntimeError), "rms_norm_rows"):
        rms_norm_rows(x, gamma=g_bad)
    x_rm = ttnn.from_torch(
        torch.randn(1, 1, 64, 128).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    g = ttnn.from_torch(
        torch.randn(1, 1, 1, 128).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error((ValueError, RuntimeError), "rms_norm_rows"):
        rms_norm_rows(x_rm, gamma=g)
    x3 = ttnn.from_torch(
        torch.randn(1, 64, 128).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error((ValueError, RuntimeError), "rms_norm_rows"):
        rms_norm_rows(x3, gamma=g)
