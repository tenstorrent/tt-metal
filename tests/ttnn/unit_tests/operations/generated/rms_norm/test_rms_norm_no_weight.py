# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""No weight: `weight=None` is no scaling.

  * structure: no gamma_tiles and no xgamma ring, no weight tensor parameter or binding, the weight reader makes the
    reduce scaler only;
  * values in every regime: resident (several blocks), streamed (several blocks, with and without a residual), the
    interleaved W split, width- and block-sharded, in place; both accumulators; float32 and MX inputs;
  * one device session: a no-weight call after a weighted one, and before a tt-metal program.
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
    program_config_for,
    reference,
    relative_rms,
)


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


@pytest.fixture
def regime(monkeypatch):
    def set_regime(name, max_k=None, threads=None):
        monkeypatch.setattr(artifacts, "_FORCE_REGIME", name)
        monkeypatch.setattr(artifacts, "_FORCE_NORM_BLOCK_TILES", max_k)
        if threads is not None:
            monkeypatch.setattr(artifacts, "_FORCE_THREAD_PLAN", tuple(threads))

    return set_regime


def _run(
    device, shape, dtype=ttnn.bfloat16, *, fp32=False, placement="DRAM", residual=False, inplace=False, seed=0, eps=1e-5
):
    torch.manual_seed(seed)
    tx = as_stored(torch.randn(*shape), dtype, ttnn.TILE_LAYOUT).float()
    tr = as_stored(torch.randn(*shape), dtype, ttnn.TILE_LAYOUT).float()
    config = memory_config_for(device, shape, placement)
    x = ttnn.from_torch(tx, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    r = (
        ttnn.from_torch(tr, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
        if residual
        else None
    )
    kwargs = {"program_config": program_config_for(x, inplace=True)} if inplace else {}
    out = rms_norm(x, epsilon=eps, residual_input_tensor=r, compute_kernel_config=_config(fp32), **kwargs)
    assert out.dtype == dtype and list(out.shape) == list(shape)
    assert out.memory_config() == x.memory_config()
    exact = reference(tx, eps, residual=tr if residual else None)
    got = ttnn.to_torch(out).double()
    if inplace:
        assert torch.equal(ttnn.to_torch(x).double(), got)
    if dtype in ttnn.MX_DTYPES:
        expected = as_stored(exact.float(), dtype, ttnn.TILE_LAYOUT).double()
        pcc = pcc_of(got, expected)
        assert pcc >= mx_pcc(dtype), (dtype, shape, placement, fp32, pcc)
    else:
        rel_rms = relative_rms(got, exact)
        pcc = pcc_of(got, exact)
        assert pcc > 0.9995 and rel_rms < 0.02, f"pcc={pcc:.6f} rel_rms={rel_rms:.5f}"
    return out


# ---------------------------------------------------------------------------
# Structure (host only)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("placement", ["DRAM", "width"])
def test_rings(device, placement):
    shape = (1, 1, 64, 1024)
    x = ttnn.from_torch(
        torch.zeros(shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config_for(device, shape, placement),
    )
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    spec, _, indices = artifacts.create_program_artifacts(
        x, None, out, epsilon=1e-5, config=artifacts.resolve_compute_config(_config(False))
    )
    assert indices == {"x": 0, "out": 1}
    rings = {d.unique_id for d in spec.dataflow_buffers}
    assert artifacts.GAMMA_TILES not in rings and artifacts.XGAMMA not in rings
    assert {p.unique_id for p in spec.tensor_parameters} == {"x", "out"}
    if placement == "width":
        # A combine call whose statistic reads no scaler tile makes none (the column partial's scaler is a
        # face the SFPU stores in DEST, the combiner pools the row-form partials), and without a weight, a bias and
        # a scaler the weight reader has no ring: it is not built.
        assert artifacts.REDUCE_SCALER not in rings
        assert all(k.unique_id != "weight_reader" for k in spec.kernels)
    else:
        assert artifacts.REDUCE_SCALER in rings
        weight_reader = next(k for k in spec.kernels if k.unique_id == "weight_reader")
        assert not weight_reader.tensor_bindings
    assert artifacts.gamma_fits(x)


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,placement,residual",
    [
        ((1, 1, 64, 256), "DRAM", False),
        ((1, 1, 64, 256), "DRAM", True),  # a residual, no weight
        ((1, 1, 64, 256), "L1", True),
        ((1, 1, 64, 256), "width", True),
        ((1, 1, 64, 256), "block", True),
        ((1, 2, 96, 1024), "width", False),  # two batches of three tile-rows, sharded
        ((1, 2, 96, 1024), "block", False),
        ((1, 1, 32, 2048), "DRAM", False),  # the interleaved W split (Llama's width, one tile-row)
        ((1, 1, 2048, 256), "DRAM", False),  # several rows per cluster: C_eff 2
        ((1, 1, 50, 128), "DRAM", False),  # H not a multiple of 32
    ],
    ids=["dram", "dram_res", "l1_res", "width_res", "block_res", "width", "block", "split", "dram_c2", "h_pad"],
)
def test_values(device, shape, placement, residual, fp32):
    _run(device, shape, fp32=fp32, placement=placement, residual=residual)


@pytest.mark.parametrize("residual", [False, True], ids=["plain", "res"])
@pytest.mark.parametrize(
    "name,shape,max_k,threads",
    [
        ("streamed", (1, 1, 32, 512), 4, (1, 1, 1)),  # 4 blocks of 4 tiles, read from the stream
        ("streamed", (1, 1, 4096, 128), 1, (2, 4, 2)),  # C 4, 4 blocks of 1
        ("resident", (1, 1, 128, 1024), 8, None),  # several blocks at offsets in the resident row
    ],
    ids=["streamed_c1", "streamed_c4", "resident_blocks"],
)
def test_regimes(device, regime, name, shape, max_k, threads, residual):
    regime(name, max_k, threads)
    _run(device, shape, residual=residual)


@pytest.mark.parametrize("placement", ["width", "block"])
def test_inplace(device, placement):
    _run(device, (1, 1, 64, 256), placement=placement, inplace=True)


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.mxint8, ttnn.mxfp4], ids=["float32", "mxint8", "mxfp4"])
def test_dtypes(device, dtype, fp32):
    _run(device, (1, 1, 64, 256), dtype, fp32=fp32, residual=True)


def test_one_session(device):
    """A no-weight call after a weighted one (and the other way round), and before a tt-metal program."""
    tx = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    tg = torch.randn(1, 1, 4, 32, dtype=torch.bfloat16)
    x = ttnn.from_torch(tx, layout=ttnn.TILE_LAYOUT, device=device)
    g = ttnn.from_torch(tg, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    rms_norm(x, epsilon=1e-5, weight=g)
    _run(device, (1, 1, 64, 128), seed=1)
    rms_norm(x, epsilon=1e-5, weight=g)
    _run(device, (1, 1, 32, 1024), placement="width", seed=2)
    out = _run(device, (1, 1, 128, 256), placement="L1", seed=3)
    host = ttnn.to_torch(out)
    rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(rm), host)
