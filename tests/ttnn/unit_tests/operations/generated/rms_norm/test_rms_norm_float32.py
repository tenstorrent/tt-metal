# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""float32 inputs and float32 weights.

  * structure (host only): a float32 input computes in float32 (every ring between two compute phases, 4 KiB pages)
    and always gets the 32-bit DEST (the simulator has no pack of a 16-bit DEST into a Float32 tile); gamma_tiles is
    in the weight's own format; a weight whose format is not the compute dtype caps the fidelity at HiFi2 on the
    32-bit DEST, a single-format call keeps the caller's;
  * values: a float32 input beside a float32 and a bfloat16 weight (row-major and tile), a bfloat16 and an MX input
    beside a float32 weight, interleaved (DRAM, L1: rows and split paths) and width-sharded, both accumulators, and
    at HiFi3 / HiFi4 with the 32-bit DEST; the output has the input's dtype;
  * one device session: float32 calls after a bfloat16 call and around a tt-metal program.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    ACCURACY,
    as_stored,
    memory_config_for,
    pcc as pcc_of,
    reference,
)


def _config(fp32, fidelity=None):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity or (ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4),
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


def _run(
    device,
    shape,
    dtype,
    gamma_dtype,
    *,
    gamma_layout=ttnn.ROW_MAJOR_LAYOUT,
    fp32=False,
    placement="DRAM",
    fidelity=None,
    seed=0,
):
    torch.manual_seed(seed)
    width = shape[-1]
    tx = as_stored(torch.randn(*shape), dtype, ttnn.TILE_LAYOUT).float()
    gshape = (1, 1, -(-width // 32), 32) if gamma_layout == ttnn.ROW_MAJOR_LAYOUT else (1, 1, 1, width)
    tg = as_stored(torch.randn(*gshape), gamma_dtype, gamma_layout).float()
    config = memory_config_for(device, shape, placement)
    x = ttnn.from_torch(tx, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    g = ttnn.from_torch(tg, dtype=gamma_dtype, layout=gamma_layout, device=device)
    out = rms_norm(
        x,
        epsilon=1e-5,
        weight=g,
        compute_kernel_config=_config(fp32, fidelity),
        memory_config=config if placement == "width" else None,
    )
    assert out.dtype == dtype and list(out.shape) == list(shape)  # the input's dtype, whatever the weight's
    assert out.memory_config() == x.memory_config()
    expected = reference(tx, 1e-5, weight=tg)
    if dtype in ttnn.MX_DTYPES:
        expected = as_stored(expected.float(), dtype, ttnn.TILE_LAYOUT).double()
    got = ttnn.to_torch(out).double()
    pcc = pcc_of(got, expected)
    rel_rms = ((got - expected).pow(2).mean().sqrt() / expected.std()).item()
    pcc_min, rms_max = ACCURACY[fp32 and dtype not in ttnn.MX_DTYPES]
    if dtype in ttnn.MX_DTYPES:
        rms_max = None
    assert pcc >= pcc_min and (rms_max is None or rel_rms <= rms_max), (
        shape,
        dtype,
        gamma_dtype,
        placement,
        fp32,
        pcc,
        rel_rms,
    )
    return out


def _tensor(device, dtype, shape=(1, 1, 32, 64), layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(torch.zeros(*shape), dtype=dtype, layout=layout, device=device)


def test_ring_formats(device):
    """float32 input: every compute ring float32 (4 KiB pages); gamma_tiles in the weight's format (host only)."""
    x = _tensor(device, ttnn.float32)
    g16 = _tensor(device, ttnn.bfloat16, (1, 1, 2, 32), ttnn.ROW_MAJOR_LAYOUT)
    g32 = _tensor(device, ttnn.float32, (1, 1, 2, 32), ttnn.ROW_MAJOR_LAYOUT)
    assert artifacts.compute_dtype(x) == ttnn.float32
    for ring in (
        artifacts.X_TILES,
        artifacts.OUT_TILES,
        artifacts.SQ_ACC,
        artifacts.RINV,
        artifacts.XGAMMA,
        artifacts.REDUCE_SCALER,
        artifacts.GATHER,
    ):
        assert artifacts.ring_dtype(ring, x, g16) == ttnn.float32
    assert artifacts.ring_dtype(artifacts.GAMMA_TILES, x, g16) == ttnn.bfloat16
    assert artifacts.ring_dtype(artifacts.GAMMA_TILES, x, g32) == ttnn.float32
    p = artifacts.pages_of(x, g16)
    assert p.i == ttnn.tile_size(ttnn.float32) == 2 * ttnn.tile_size(ttnn.bfloat16)
    assert p.g == ttnn.tile_size(ttnn.bfloat16)
    xb = _tensor(device, ttnn.bfloat16)
    assert artifacts.ring_dtype(artifacts.GAMMA_TILES, xb, g32) == ttnn.float32
    assert artifacts.ring_dtype(artifacts.SQ_ACC, xb, g32) == ttnn.bfloat16


def test_dest_and_fidelity(device):
    """A float32 input always gets the 32-bit DEST; the fidelity is capped at HiFi2 only for a mixed-format weight on
    the 32-bit DEST (host only)."""
    x32, x16 = _tensor(device, ttnn.float32), _tensor(device, ttnn.bfloat16)
    g16 = _tensor(device, ttnn.bfloat16, (1, 1, 2, 32), ttnn.ROW_MAJOR_LAYOUT)
    g32 = _tensor(device, ttnn.float32, (1, 1, 2, 32), ttnn.ROW_MAJOR_LAYOUT)
    HiFi4, HiFi3, HiFi2 = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi3, ttnn.MathFidelity.HiFi2

    def cfg(fp32, fidelity):
        return artifacts.resolve_compute_config(_config(fp32, fidelity))

    assert artifacts.dest_32_bit(x32, cfg(False, HiFi4)) and artifacts.dest_32_bit(x32, cfg(True, HiFi4))
    assert not artifacts.dest_32_bit(x16, cfg(False, HiFi4)) and artifacts.dest_32_bit(x16, cfg(True, HiFi4))
    # single format: the caller's fidelity
    assert artifacts.kernel_fidelity(x32, g32, cfg(False, HiFi4)) == HiFi4
    assert artifacts.kernel_fidelity(x16, g16, cfg(True, HiFi3)) == HiFi3
    # mixed format on the 32-bit DEST: HiFi2 at most
    assert artifacts.kernel_fidelity(x32, g16, cfg(False, HiFi4)) == HiFi2
    assert artifacts.kernel_fidelity(x16, g32, cfg(True, HiFi3)) == HiFi2
    assert artifacts.kernel_fidelity(x16, g32, cfg(True, ttnn.MathFidelity.LoFi)) == ttnn.MathFidelity.LoFi
    # mixed format on the 16-bit DEST: the float32 weight unpacks to Float16_b like every other operand
    assert artifacts.kernel_fidelity(x16, g32, cfg(False, HiFi4)) == HiFi4


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("placement", ["DRAM", "L1", "width"])
@pytest.mark.parametrize(
    "gamma_dtype,gamma_layout",
    [(ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), (ttnn.float32, ttnn.TILE_LAYOUT)],
    ids=["rm_f32", "rm_bf16", "tile_f32"],
)
def test_float32_input(device, gamma_dtype, gamma_layout, placement, fp32):
    # (1,1,256,256): 8 tile-rows over several clusters and NEOs; width-sharded: a slice per core, the combine.
    _run(
        device,
        (1, 1, 256, 256) if placement != "width" else (1, 1, 32, 1024),
        ttnn.float32,
        gamma_dtype,
        gamma_layout=gamma_layout,
        fp32=fp32,
        placement=placement,
    )


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
def test_float32_split(device, fp32):
    """One wide tile-row (the split path: column slices and the combine) with a float32 weight: (1,1,32,8192) holds a
    whole-row float32 gamma ring on no path but the split one (256 tiles of 4 KiB)."""
    _run(device, (1, 1, 32, 8192), ttnn.float32, ttnn.float32, fp32=fp32)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.mxint8], ids=["bf16", "mxint8"])
@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("placement", ["DRAM", "width"])
def test_float32_weight(device, dtype, placement, fp32):
    """A float32 weight beside a 16-bit input: the output has the input's dtype."""
    _run(
        device,
        (1, 1, 128, 512) if placement != "width" else (1, 1, 32, 1024),
        dtype,
        ttnn.float32,
        gamma_layout=ttnn.TILE_LAYOUT,
        fp32=fp32,
        placement=placement,
    )


@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.HiFi3, ttnn.MathFidelity.HiFi4], ids=["HiFi3", "HiFi4"])
@pytest.mark.parametrize(
    "dtype,gamma_dtype",
    [(ttnn.float32, ttnn.float32), (ttnn.float32, ttnn.bfloat16), (ttnn.bfloat16, ttnn.float32)],
    ids=["f32_f32", "f32_bf16", "bf16_f32"],
)
def test_high_fidelity_dest32(device, dtype, gamma_dtype, fidelity):
    """Any fidelity with the 32-bit DEST, single-format and mixed-format, interleaved and width-sharded."""
    _run(device, (1, 1, 64, 256), dtype, gamma_dtype, fp32=True, fidelity=fidelity)
    _run(device, (1, 1, 32, 1024), dtype, gamma_dtype, fp32=True, fidelity=fidelity, placement="width", seed=1)


def test_one_session(device):
    """float32 calls after a bfloat16 call and around a tt-metal program (to_layout round trip), in one session."""
    _run(device, (1, 1, 64, 128), ttnn.bfloat16, ttnn.bfloat16, seed=0)
    out = _run(device, (1, 1, 64, 128), ttnn.float32, ttnn.float32, seed=1)
    back = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)  # a tt-metal program right after a float32 call
    assert torch.equal(ttnn.to_torch(back), ttnn.to_torch(out))
    _run(device, (1, 1, 32, 1024), ttnn.float32, ttnn.bfloat16, placement="width", seed=2)
    _run(device, (1, 1, 128, 256), ttnn.bfloat16, ttnn.float32, fp32=True, seed=3)
    ta = torch.randn(1, 1, 64, 64, dtype=torch.bfloat16)
    a = ttnn.from_torch(ta, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.to_layout(ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    assert torch.equal(ttnn.to_torch(b), ta)
    _run(device, (1, 1, 64, 128), ttnn.float32, ttnn.bfloat16, seed=4)
