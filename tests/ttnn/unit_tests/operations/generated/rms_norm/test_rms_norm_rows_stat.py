# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The rows path: the row statistic in one DEST window (`rows_stat_in_dest`), rinv in the xgamma ring
(`rows_ring_merge`), the normalize passes' set-up ahead of their waits (`normalize_passes`).

  * structure (host only): the rings the compute binds, the weight ring without a scaler entry, the rules and their
    carve-outs (a weight of another format, W not a multiple of 32, a streamed residual keep the helper path);
  * values against float64 on both DEST widths: the Qwen decode calls, two NEOs a cluster, rows of several normalize
    blocks (the merged ring's run read at offsets), a float32 input, no weight, a bias, and the calls that keep the
    helper path;
  * three calls in one session, then tt-metal's to_layout of the result.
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


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


def _inputs(
    device,
    shape,
    where="L1",
    *,
    dtype=ttnn.bfloat16,
    weight_dtype=ttnn.bfloat16,
    weight=True,
    bias=False,
    residual=False,
    seed=0,
):
    torch.manual_seed(seed)
    config = ttnn.DRAM_MEMORY_CONFIG if where == "DRAM" else ttnn.L1_MEMORY_CONFIG
    tdtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    tx = torch.randn(*shape, dtype=tdtype)
    x = ttnn.from_torch(tx, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    rows = -(-shape[-1] // 32)
    tg = torch.randn(1, 1, rows, 32, dtype=torch.bfloat16)
    g = (
        ttnn.from_torch(
            tg, dtype=weight_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        if weight
        else None
    )
    tb = torch.randn(1, 1, rows, 32, dtype=torch.bfloat16)
    b = (
        ttnn.from_torch(
            tb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        if bias
        else None
    )
    tr, r = None, None
    if residual:
        tr = torch.randn(*shape, dtype=tdtype)
        r = ttnn.from_torch(tr, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    exact = reference(tx, 1e-5, weight=tg if weight else None, bias=tb if bias else None, residual=tr)
    return x, g, b, r, exact


def _rings(device, shape, where="L1", fp32=True, **kwargs):
    x, g, b, r, _ = _inputs(device, shape, where, **kwargs)
    out = planned_output(x, None, None)
    blocking = artifacts.select_blocking(x, g, out, residual=r, bias=b)
    spec, _, _ = artifacts.create_program_artifacts(
        x,
        g,
        out,
        epsilon=1e-5,
        config=artifacts.resolve_compute_config(_config(fp32)),
        blocking=blocking,
        residual=r,
        bias=b,
    )
    return blocking, {d.unique_id: d.num_entries for d in spec.dataflow_buffers}, spec


def test_rings_of_the_decode_call(device):
    """One tile-row of 4 tiles on one NEO, the rows self-rings program: one scratch ring of the compute's own holds
    gamma, the x * gamma run, one row slot of x and of the result, and rinv (2 Wt + 2 slots Wt + 1 tiles, one slot
    for one row a cluster); no ring has a data-movement endpoint."""
    blocking, rings, spec = _rings(device, (1, 1, 32, 128))
    C, Wt = blocking.compute_threads, blocking.Wt
    assert C == 1 and set(rings) == {artifacts.SCRATCH}
    assert rings[artifacts.SCRATCH] == 2 * Wt + 2 * Wt + 1
    assert all(not k.dfb_bindings for k in spec.kernels if k.unique_id != "compute")


@pytest.mark.parametrize(
    "shape, kwargs, in_dest",
    [
        ((1, 1, 32, 128), {}, True),
        ((1, 1, 32, 128), {"weight": False}, True),
        ((1, 1, 64, 128), {"bias": True}, True),
        ((1, 1, 64, 128), {"residual": True}, True),  # resident: the window reads xsum
        ((1, 1, 32, 128), {"dtype": ttnn.float32, "weight_dtype": ttnn.float32}, True),
        ((1, 1, 32, 128), {"weight_dtype": ttnn.float32}, False),  # a weight of another format: no DEST move
        ((1, 1, 64, 100), {}, False),  # W % 32 != 0: the masked tile's own partial
    ],
)
def test_statistic_rule(device, shape, kwargs, in_dest):
    blocking, rings, spec = _rings(device, shape, **kwargs)
    assert blocking.regime == "resident"
    # In DEST: no sq_acc ring and no scaler anywhere. The helper path keeps both.
    assert (artifacts.SQ_ACC not in rings) == in_dest
    scaler = artifacts.REDUCE_SCALER in rings or rings.get(artifacts.GAMMA_TILES, 0) > blocking.Wt
    assert scaler == (not in_dest)
    has_weight_reader = any(k.unique_id == "weight_reader" for k in spec.kernels)
    assert has_weight_reader == (kwargs.get("weight", True) or kwargs.get("bias", False) or not in_dest)


def test_rounding_rule(device):
    """The squares are rounded before the move only where the move would truncate: bfloat16 / MX on the 32-bit DEST."""
    x, _, _, _, _ = _inputs(device, (1, 1, 32, 128))
    xf, _, _, _, _ = _inputs(device, (1, 1, 32, 128), dtype=ttnn.float32, weight_dtype=ttnn.float32)
    resolve = artifacts.resolve_compute_config
    assert artifacts.stat_round(x, resolve(_config(True)))
    assert not artifacts.stat_round(x, resolve(_config(False)))
    assert not artifacts.stat_round(xf, resolve(_config(True)))


@pytest.mark.parametrize("fp32", [True, False])
@pytest.mark.parametrize(
    "shape, where, kwargs",
    [
        ((1, 1, 32, 128), "L1", {}),
        ((1, 1, 8, 128), "L1", {}),
        ((1, 1, 2048, 128), "L1", {}),  # two NEOs a cluster
        ((1, 1, 1024, 1024), "L1", {}),  # 32-tile rows: four normalize blocks read at offsets
        ((1, 1, 64, 544), "DRAM", {}),  # 17 tiles: a ragged last block and DEST window
        ((1, 1, 512, 512), "DRAM", {}),
        ((1, 1, 32, 128), "L1", {"weight": False}),
        ((1, 1, 64, 128), "L1", {"bias": True}),
        ((1, 1, 64, 128), "L1", {"residual": True}),
        ((1, 1, 32, 128), "L1", {"weight_dtype": ttnn.float32}),  # the helper path
        ((1, 1, 64, 100), "L1", {}),  # the helper path
    ],
)
def test_values(device, shape, where, kwargs, fp32):
    x, g, b, r, exact = _inputs(device, shape, where, **kwargs)
    out = rms_norm(x, epsilon=1e-5, weight=g, bias=b, residual_input_tensor=r, compute_kernel_config=_config(fp32))
    got = ttnn.to_torch(out).double()
    pcc, rel_rms = pcc_of(got, exact), relative_rms(got, exact)
    assert pcc > 0.9995 and rel_rms < (0.008 if fp32 else 0.02), (shape, where, kwargs, fp32, pcc, rel_rms)


@pytest.mark.parametrize("fidelity, limit", [(ttnn.MathFidelity.HiFi4, 2e-3), (ttnn.MathFidelity.HiFi2, 4e-3)])
def test_float32_values(device, fidelity, limit):
    """A float32 input: the DEST moves are lossless, so the result is the helper path's, bit for bit (a relative RMS
    error of 0.00066 at HiFi4 and of 0.0019 at HiFi2 on this call, on either path)."""
    x, g, b, r, exact = _inputs(device, (1, 1, 64, 256), "L1", dtype=ttnn.float32, weight_dtype=ttnn.float32)
    config = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)
    got = ttnn.to_torch(rms_norm(x, epsilon=1e-5, weight=g, compute_kernel_config=config)).double()
    rel_rms = relative_rms(got, exact)
    assert rel_rms < limit, rel_rms


def test_three_calls_then_to_layout(device):
    for seed, shape in enumerate([(1, 1, 32, 128), (1, 1, 64, 256), (1, 1, 32, 128)]):
        x, g, _, _, exact = _inputs(device, shape, "L1", seed=seed)
        out = rms_norm(x, epsilon=1e-5, weight=g, compute_kernel_config=_config(True))
        got = ttnn.to_torch(out).double()
        assert relative_rms(got, exact) < 0.008
    rows = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    assert tuple(rows.shape) == (1, 1, 32, 128)
