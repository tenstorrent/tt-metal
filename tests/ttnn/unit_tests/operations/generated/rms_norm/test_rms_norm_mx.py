# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The eight MX formats as the input's dtype.

  * structure: x_tiles and out_tiles carry the MX pages, every other ring is bfloat16 (the compute dtype: the
    unpacker expands MX to bfloat16, the packer converts DEST to MX at out_tiles only);
  * values: every format, interleaved (resident, several cores and threads) and width-sharded, both accumulators;
    checked against the reference rounded to the format, at the PCC tt-metal's own tests ask of the format;
  * one device session: an MX call after another program and before a tt-metal program.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    as_stored,
    memory_config_for,
    mx_pcc,
    pcc as pcc_of,
    reference,
)

MX = [pytest.param(dtype, id=str(dtype).split(".")[-1].lower()) for dtype in ttnn.MX_DTYPES]


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


def _run(device, shape, dtype, *, fp32=False, placement="DRAM", seed=0):
    torch.manual_seed(seed)
    width = shape[-1]
    tx = as_stored(torch.randn(*shape), dtype, ttnn.TILE_LAYOUT).float()
    tg = torch.randn(1, 1, -(-width // 32), 32).to(torch.bfloat16)
    config = memory_config_for(device, shape, placement)
    x = ttnn.from_torch(tx, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    g = ttnn.from_torch(tg, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = rms_norm(
        x,
        epsilon=1e-5,
        weight=g,
        compute_kernel_config=_config(fp32),
        memory_config=config if placement == "width" else None,
    )
    assert out.dtype == dtype and list(out.shape) == list(shape)
    assert out.memory_config() == x.memory_config()
    exact = reference(tx, 1e-5, weight=tg)
    expected = as_stored(exact.float(), dtype, ttnn.TILE_LAYOUT).double()
    got = ttnn.to_torch(out).double()
    pcc = pcc_of(got, expected)
    assert pcc >= mx_pcc(dtype), (dtype, shape, placement, fp32, pcc)
    return out


@pytest.mark.parametrize("dtype", MX)
def test_ring_formats(device, dtype):
    """x / out rings carry the MX pages; the intermediates and gamma are bfloat16 tiles (host only)."""
    x = ttnn.from_torch(torch.zeros(1, 1, 32, 64), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    p = artifacts.pages_of(x)
    assert artifacts.compute_dtype(x) == ttnn.bfloat16
    assert p.x == x.buffer_page_size() and p.i == p.g == ttnn.tile_size(ttnn.bfloat16)
    assert artifacts.ring_dtype(artifacts.X_TILES, x) == dtype
    assert artifacts.ring_dtype(artifacts.OUT_TILES, x) == dtype
    for ring in (artifacts.GAMMA_TILES, artifacts.SQ_ACC, artifacts.RINV, artifacts.XGAMMA, artifacts.GATHER):
        assert artifacts.ring_dtype(ring, x) == ttnn.bfloat16


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("placement", ["DRAM", "L1", "width"])
@pytest.mark.parametrize("dtype", MX)
def test_mx_values(device, dtype, placement, fp32):
    # (1,1,256,256): 8 tile-rows over several clusters and NEOs; width-sharded: a slice per core, the combine.
    _run(device, (1, 1, 256, 256) if placement != "width" else (1, 1, 32, 1024), dtype, fp32=fp32, placement=placement)


def test_one_session(device):
    """MX calls after a bfloat16 call and around a tt-metal program (to_layout round trip), in one session."""
    _run(device, (1, 1, 64, 128), ttnn.bfloat16, seed=0)
    _run(device, (1, 1, 64, 128), ttnn.mxfp8_e5m2, seed=1)
    _run(device, (1, 1, 128, 256), ttnn.mxint4, seed=2)
    _run(device, (1, 1, 32, 1024), ttnn.mxfp6_e2m3, placement="width", seed=3)
    ta = torch.randn(1, 1, 64, 64, dtype=torch.bfloat16)
    a = ttnn.from_torch(ta, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.to_layout(ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    assert torch.equal(ttnn.to_torch(b), ta)
    _run(device, (1, 1, 64, 128), ttnn.mxint2, seed=4)
