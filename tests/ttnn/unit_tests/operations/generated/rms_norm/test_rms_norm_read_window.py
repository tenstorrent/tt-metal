# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The rows program's read window (READ_WINDOW_CLUSTERS in rms_norm_program_artifacts.py).

  * the window is on exactly where its rule says: a rows-program call whose x is in DRAM and that engages more than
    READ_WINDOW_CLUSTERS clusters; never on an L1 input, a call on few clusters, or a combine regime;
  * values against float64 where it is on: one and two tile-rows a cluster, the rows-streamed regime (pinned), a
    residual, and where it is off (an L1 call);
  * twice in one session (every semaphore left at 0), then tt-metal's to_layout of the result (the tags handed back).
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts
from ttnn.operations.generated.rms_norm.rms_norm import planned_output

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    pcc as pcc_of,
    reference,
    relative_rms,
)

CONFIG = dict(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False)


def _inputs(device, shape, where, seed=0, residual=False):
    torch.manual_seed(seed)
    config = ttnn.DRAM_MEMORY_CONFIG if where == "DRAM" else ttnn.L1_MEMORY_CONFIG
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    tg = torch.randn(1, 1, -(-shape[-1] // 32), 32, dtype=torch.bfloat16)
    g = ttnn.from_torch(
        tg, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    xin, r = tx.double(), None
    if residual:
        tr = torch.randn(*shape, dtype=torch.bfloat16)
        r = ttnn.from_torch(tr, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
        xin = xin + tr.double()
    return x, g, r, xin, tg


def _run(device, shape, where, *, seed=0, residual=False, split=None):
    x, g, r, xin, tg = _inputs(device, shape, where, seed, residual)
    artifacts.PINNED_SPLIT = split
    try:
        out = rms_norm(
            x,
            epsilon=1e-5,
            weight=g,
            residual_input_tensor=r,
            compute_kernel_config=ttnn.ComputeConfigDescriptor(**CONFIG),
        )
    finally:
        artifacts.PINNED_SPLIT = None
    exact = reference(xin, 1e-5, weight=tg)
    got = ttnn.to_torch(out).double()
    pcc, rel_rms = pcc_of(got, exact), relative_rms(got, exact)
    assert pcc > 0.9995 and rel_rms < 0.02, (shape, where, split, pcc, rel_rms)
    return out


@pytest.mark.parametrize(
    "shape, where, split, on",
    [
        ((1, 1, 1024, 2048), "DRAM", None, True),  # 32 clusters, one tile-row each
        ((1, 1, 2048, 2048), "DRAM", None, True),  # two tile-rows a cluster: the first round gated
        ((1, 1, 512, 2048), "DRAM", None, False),  # 16 clusters: none gated, nothing wired
        ((1, 1, 1024, 512), "L1", None, False),  # an L1 input reads no DRAM
        ((1, 1, 1024, 2048), "DRAM", "rows-streamed", True),
        ((1, 1, 32, 2048), "DRAM", "width-split-combine", False),
    ],
)
def test_window_rule(device, shape, where, split, on):
    x, g, _, _, _ = _inputs(device, shape, where)
    blocking = artifacts.select_blocking(x, g, planned_output(x, None, None), split=split)
    assert artifacts.read_window(blocking, x) == (artifacts.READ_WINDOW_CLUSTERS if on else 0)


@pytest.mark.parametrize(
    "shape, where, split, residual",
    [
        ((1, 1, 1024, 2048), "DRAM", None, False),
        ((1, 1, 2048, 2048), "DRAM", None, False),
        ((1, 1, 1024, 2048), "DRAM", "rows-streamed", False),
        ((1, 1, 1024, 2048), "DRAM", None, True),
        ((1, 1, 1024, 512), "L1", None, False),
    ],
)
def test_window_values(device, shape, where, split, residual):
    _run(device, shape, where, split=split, residual=residual)


def test_window_twice_then_tt_metal(device):
    _run(device, (1, 1, 1024, 2048), "DRAM", seed=3)
    out = _run(device, (1, 1, 1024, 2048), "DRAM", seed=4)
    rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(rm), ttnn.to_torch(out))
