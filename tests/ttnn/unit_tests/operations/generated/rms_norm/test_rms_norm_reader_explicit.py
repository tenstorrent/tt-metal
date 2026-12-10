# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The rows program's explicit-sync reader (READER_EXPLICIT in rms_norm_program_artifacts.py).

  * the rule: on for an L1 input on rows-resident without a residual where each reader hart feeds one NEO; never on a
    DRAM input, a residual, four NEOs behind two harts, or a combine regime;
  * the built program lists x_tiles in the reader's explicit rings exactly where the rule is on;
  * values against float64 where it is on: one NEO, two NEOs a cluster, a row wider than one batch (a ragged last
    batch), a W that is not a multiple of 32; and where it is off;
  * twice in one session, then tt-metal's to_layout of the result (the transaction tags handed back).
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


def _run(device, shape, where, *, seed=0, residual=False):
    x, g, r, xin, tg = _inputs(device, shape, where, seed, residual)
    out = rms_norm(
        x, epsilon=1e-5, weight=g, residual_input_tensor=r, compute_kernel_config=ttnn.ComputeConfigDescriptor(**CONFIG)
    )
    exact = reference(xin, 1e-5, weight=tg)
    got = ttnn.to_torch(out).double()
    pcc, rel_rms = pcc_of(got, exact), relative_rms(got, exact)
    assert pcc > 0.9995 and rel_rms < 0.02, (shape, where, pcc, rel_rms)
    return out


@pytest.mark.parametrize(
    "shape, where, residual, on",
    [
        ((1, 1, 32, 128), "L1", False, True),  # the Qwen decode call: one cluster, one NEO
        ((1, 1, 2048, 128), "L1", False, True),  # two NEOs a cluster, a reader hart each
        ((1, 1, 1024, 1024), "L1", False, True),  # 32 clusters, a 32-tile row each
        ((1, 1, 4096, 64), "L1", False, False),  # four NEOs behind two reader harts
        ((1, 1, 32, 128), "DRAM", False, False),  # a DRAM input keeps its reads in flight (implicit sync)
        ((1, 1, 64, 256), "L1", True, False),  # a residual streams x and the residual a window at a time
        ((1, 1, 32, 2048), "L1", False, False),  # width-split-combine
    ],
)
def test_reader_rule(device, shape, where, residual, on):
    x, g, r, _, _ = _inputs(device, shape, where, residual=residual)
    out = planned_output(x, None, None)
    blocking = artifacts.select_blocking(x, g, out, residual=r)
    assert artifacts.reader_explicit(blocking, x) == on
    spec, _, _ = artifacts.create_program_artifacts(
        x,
        g,
        out,
        epsilon=1e-5,
        config=artifacts.resolve_compute_config(ttnn.ComputeConfigDescriptor(**CONFIG)),
        blocking=blocking,
        residual=r,
    )
    if artifacts.takes_rows_self_rings(
        x, g, out, blocking, residual=r, config=artifacts.resolve_compute_config(ttnn.ComputeConfigDescriptor(**CONFIG))
    ):
        # The rows self-rings program: a one-engine L1 call lands its row by address: no ring but the compute's own
        assert on and all(not k.dfb_bindings for k in spec.kernels if k.unique_id != "compute")
        return
    reader = next(k for k in spec.kernels if k.unique_id == "reader")
    explicit = list(getattr(reader.hw_config.config_2xx, "disable_dfb_implicit_sync_for", []) or [])
    if blocking.regime in ("resident", "streamed"):
        assert (artifacts.X_TILES in explicit) == on


@pytest.mark.parametrize(
    "shape, where, residual",
    [
        ((1, 1, 32, 128), "L1", False),
        ((1, 1, 8, 128), "L1", False),
        ((1, 1, 64, 256), "L1", False),
        ((1, 1, 2048, 128), "L1", False),  # C_eff 2: transaction ids 1 and 2
        ((1, 1, 1056, 1280), "L1", False),  # 40-tile rows: a batch of 32, then a ragged one of 8
        ((1, 1, 64, 100), "L1", False),  # W not a multiple of 32
        ((1, 1, 64, 256), "L1", True),  # off: the residual's streams
        ((1, 1, 4096, 64), "L1", False),  # off: two harts feeding four NEOs
    ],
)
def test_values(device, shape, where, residual):
    _run(device, shape, where, residual=residual)


def test_twice_then_to_layout(device):
    """Two calls in one session (the second on other values), then a program of tt-metal's own on the result: the
    reader hands its transaction tag back."""
    _run(device, (1, 1, 32, 128), "L1", seed=1)
    out = _run(device, (1, 1, 64, 256), "L1", seed=2)
    rows = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    assert tuple(rows.shape) == (1, 1, 64, 256)
    _run(device, (1, 1, 32, 128), "L1", seed=3)
