# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A bias: beta[j] added to column j after the scaling, read from `bias` as gamma is from `weight`, with or without a
weight.

  * structure: the beta_tiles (ALL) and xnorm rings, the bias tensor parameter and its weight-reader binding, the
    tensor order, the beta ring's format (the bias's own dtype);
  * values in every regime and on every landing form: rows resident (several blocks), streamed, the interleaved W
    split (narrow slices: whole pages / two landings; wide slices: row read / one read + copy), width- and
    block-sharded (whole pages), in place; tile and row-major biases; with and without a weight and a residual; both
    accumulators;
  * formats: a float32 bias beside bfloat16 / float32 / MX inputs and beside bfloat16 or float32 weights, including
    HiFi4 on the 32-bit DEST (the add runs at LoFi, so a mixed-format bias does not cap the fidelity);
  * one device session: a bias call after other programs, and before a tt-metal program.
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

TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT


def _config(fp32, fidelity=None):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity or (ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4),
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


def _affine(device, values, layout, dtype, buffer="DRAM"):
    """A weight or a bias of W values: row-major [ceil(W/32), 32] (the elements past W random too) or tile [1, W]."""
    W = values.numel()
    if layout == RM:
        rows = -(-W // 32)
        held = torch.cat([values, torch.randn(rows * 32 - W)]).reshape(rows, 32)
    else:
        held = values.reshape(1, W)
    held = as_stored(held, dtype, layout).float()
    config = ttnn.L1_MEMORY_CONFIG if buffer == "L1" else ttnn.DRAM_MEMORY_CONFIG
    t = ttnn.from_torch(held, dtype=dtype, layout=layout, device=device, memory_config=config)
    return t, held.reshape(-1)[:W]


def _run(
    device,
    shape,
    dtype=ttnn.bfloat16,
    *,
    layout=TILE,
    gamma=ttnn.bfloat16,
    beta=ttnn.bfloat16,
    fp32=False,
    placement="DRAM",
    residual=False,
    inplace=False,
    affine_buffer="DRAM",
    fidelity=None,
    seed=0,
    eps=1e-5,
):
    torch.manual_seed(seed)
    W = shape[-1]
    tx = as_stored(torch.randn(*shape), dtype, TILE).float()
    tr = as_stored(torch.randn(*shape), dtype, TILE).float()
    config = memory_config_for(device, shape, placement)
    x = ttnn.from_torch(tx, dtype=dtype, layout=TILE, device=device, memory_config=config)
    r = ttnn.from_torch(tr, dtype=dtype, layout=TILE, device=device, memory_config=config) if residual else None
    g, gv = _affine(device, torch.randn(W), layout, gamma, affine_buffer) if gamma is not None else (None, None)
    b, bv = _affine(device, torch.randn(W), layout, beta, affine_buffer)
    kwargs = {"program_config": program_config_for(x, inplace=True)} if inplace else {}
    out = rms_norm(
        x,
        epsilon=eps,
        weight=g,
        bias=b,
        residual_input_tensor=r,
        compute_kernel_config=_config(fp32, fidelity),
        **kwargs,
    )
    assert out.dtype == dtype and list(out.shape) == list(shape)
    assert out.memory_config() == x.memory_config()
    exact = reference(tx, eps, weight=gv, bias=bv, residual=tr if residual else None)
    got = ttnn.to_torch(out).double()
    if inplace:
        assert torch.equal(ttnn.to_torch(x).double(), got)
    if dtype in ttnn.MX_DTYPES:
        expected = as_stored(exact.float(), dtype, TILE).double()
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


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("with_gamma", [True, False], ids=["gamma", "no_gamma"])
@pytest.mark.parametrize("placement", ["DRAM", "width"])
def test_rings(device, placement, with_gamma, fp32):
    """The bias's rings. On the 16-bit DEST the normalize stage is fused (both placements are combine
    regimes here): + beta rides the * rinv chain, so beta_full (the expanded beta, compute dtype) replaces xnorm; on
    the 32-bit DEST the three-pass form keeps xnorm."""
    shape = (1, 1, 64, 1024)
    x = ttnn.from_torch(
        torch.zeros(shape),
        dtype=ttnn.bfloat16,
        layout=TILE,
        device=device,
        memory_config=memory_config_for(device, shape, placement),
    )
    g = _affine(device, torch.zeros(1024), TILE, ttnn.bfloat16)[0] if with_gamma else None
    b = _affine(device, torch.zeros(1024), TILE, ttnn.float32)[0]
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    spec, _, indices = artifacts.create_program_artifacts(
        x, g, out, epsilon=1e-5, config=artifacts.resolve_compute_config(_config(fp32)), bias=b
    )
    expected = ["x", "weight", "bias", "out"] if with_gamma else ["x", "bias", "out"]
    assert indices == {name: i for i, name in enumerate(expected)}
    rings = {d.unique_id: d for d in spec.dataflow_buffers}
    fused = artifacts.NORM_FUSED and not fp32
    staged = artifacts.BETA_FULL if fused else artifacts.XNORM
    assert artifacts.BETA_TILES in rings and staged in rings
    assert (artifacts.XNORM in rings) != fused and (artifacts.BETA_FULL in rings) == fused
    assert (artifacts.GAMMA_TILES in rings) == with_gamma
    assert rings[artifacts.BETA_TILES].data_format_metadata == ttnn.float32  # the bias's own dtype
    assert rings[staged].data_format_metadata == ttnn.bfloat16  # the compute dtype
    assert {p.unique_id for p in spec.tensor_parameters} == set(expected)
    weight_reader = next(k for k in spec.kernels if k.unique_id == "weight_reader")
    assert "bias" in {t.accessor_name for t in weight_reader.tensor_bindings}
    assert artifacts.gamma_fits(x, g, None, b)


def test_blocking_counts_bias(device):
    """The bias's ring and the xnorm block are in the footprint the regime selection fits."""
    x = ttnn.from_torch(torch.zeros(1, 1, 64, 1024), dtype=ttnn.bfloat16, layout=TILE, device=device)
    b = _affine(device, torch.zeros(1024), TILE, ttnn.bfloat16)[0]
    blocking = artifacts.select_blocking(x, None, x, bias=b)
    assert blocking.beta and not blocking.gamma
    entries = artifacts.ring_entries(
        blocking.regime,
        blocking.compute_threads,
        blocking.Wt,
        blocking.norm_block_tiles,
        len(blocking.group),
        blocking.rows_in_flight,
        False,
        blocking.num_rows,
        False,
        True,
    )
    assert entries[artifacts.BETA_TILES] == blocking.Wt
    assert (
        entries[artifacts.XNORM] == artifacts.XNORM_DEPTH_BLOCKS * blocking.norm_block_tiles * blocking.compute_threads
    )


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,placement,layout,with_gamma,residual,affine_buffer",
    [
        ((1, 1, 64, 256), "DRAM", TILE, True, False, "DRAM"),  # a tile weight and a tile bias
        ((1, 1, 64, 256), "DRAM", TILE, False, False, "DRAM"),  # a bias alone
        ((1, 1, 64, 256), "L1", TILE, True, True, "DRAM"),  # weight, bias and residual
        ((1, 1, 64, 32), "DRAM", RM, True, False, "DRAM"),  # a row-major weight and bias
        ((1, 2, 96, 1024), "width", TILE, True, False, "L1"),  # weight and bias in L1, sharded
        ((1, 2, 96, 1024), "block", TILE, True, False, "L1"),
        ((1, 2, 96, 1024), "L1", TILE, True, False, "L1"),
        ((1, 1, 256, 512), "DRAM", RM, True, False, "DRAM"),  # rows path, one read + one copy per stick
        ((1, 1, 64, 4096), "DRAM", RM, False, False, "DRAM"),  # split, 8-tile slices: the copy form
        ((1, 1, 32, 2048), "DRAM", TILE, True, False, "DRAM"),  # split, 4-tile slices: whole pages
        ((1, 1, 32, 2048), "DRAM", RM, True, False, "DRAM"),  # split, 4-tile slices: two landings
        ((1, 1, 50, 128), "L1", RM, False, True, "DRAM"),  # H not a multiple of 32
    ],
    ids=[
        "tile",
        "tile_no_gamma",
        "l1_res",
        "rm2",
        "width_l1",
        "block_l1",
        "l1_l1",
        "rm_copies",
        "split_rm_copies",
        "split_tile_whole",
        "split_rm",
        "h_pad",
    ],
)
def test_values(device, shape, placement, layout, with_gamma, residual, affine_buffer, fp32):
    _run(
        device,
        shape,
        layout=layout,
        gamma=ttnn.bfloat16 if with_gamma else None,
        fp32=fp32,
        placement=placement,
        residual=residual,
        affine_buffer=affine_buffer,
    )


@pytest.mark.parametrize("with_gamma", [True, False], ids=["gamma", "no_gamma"])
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
def test_regimes(device, regime, name, shape, max_k, threads, residual, with_gamma):
    regime(name, max_k, threads)
    _run(device, shape, residual=residual, gamma=ttnn.bfloat16 if with_gamma else None)


@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
@pytest.mark.parametrize("placement", ["width", "block"])
def test_inplace(device, placement, layout):
    _run(device, (1, 1, 64, 256), placement=placement, layout=layout, inplace=True)


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "dtype,gamma,beta",
    [
        (ttnn.bfloat16, ttnn.bfloat16, ttnn.float32),  # only the bias in another format
        (ttnn.bfloat16, ttnn.float32, ttnn.float32),  # weight and bias both float32
        (ttnn.bfloat16, None, ttnn.float32),
        (ttnn.float32, ttnn.float32, ttnn.float32),
        (ttnn.float32, ttnn.float32, ttnn.bfloat16),
        (ttnn.float32, None, ttnn.bfloat16),
        (ttnn.mxint8, ttnn.bfloat16, ttnn.float32),
        (ttnn.mxfp4, ttnn.bfloat16, ttnn.bfloat16),
    ],
    ids=["bf16_b32", "bf16_g32_b32", "bf16_nog_b32", "f32", "f32_b16", "f32_nog_b16", "mxint8_b32", "mxfp4"],
)
@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
def test_dtypes(device, dtype, gamma, beta, layout, fp32):
    _run(device, (1, 1, 64, 256), dtype, layout=layout, gamma=gamma, beta=beta, fp32=fp32, residual=True)


@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.HiFi3, ttnn.MathFidelity.HiFi4], ids=["hifi3", "hifi4"])
@pytest.mark.parametrize(
    "dtype,gamma,beta",
    [(ttnn.bfloat16, ttnn.bfloat16, ttnn.float32), (ttnn.float32, ttnn.float32, ttnn.bfloat16)],
    ids=["bf16_b32", "f32_b16"],
)
def test_mixed_bias_high_fidelity(device, dtype, gamma, beta, fidelity):
    """A bias in another format than the compute dtype on the 32-bit DEST above HiFi2: the add is a LoFi op, so the
    kernel keeps the caller's fidelity (the weight is in the compute dtype) and no fidelity phase reads SrcB."""
    x = ttnn.from_torch(torch.zeros(1, 1, 32, 64), dtype=dtype, layout=TILE, device=device)
    g = _affine(device, torch.zeros(64), TILE, gamma)[0]
    cfg = artifacts.resolve_compute_config(_config(True, fidelity))
    assert artifacts.kernel_fidelity(x, g, cfg) == fidelity
    _run(device, (1, 1, 64, 256), dtype, gamma=gamma, beta=beta, fp32=True, fidelity=fidelity)


def test_one_session(device):
    """Bias calls after other programs (a weighted call, a no-weight call), and before a tt-metal program."""
    tx = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    tg = torch.randn(1, 1, 4, 32, dtype=torch.bfloat16)
    x = ttnn.from_torch(tx, layout=TILE, device=device)
    g = ttnn.from_torch(tg, layout=RM, device=device)
    rms_norm(x, epsilon=1e-5, weight=g)
    _run(device, (1, 1, 64, 128), layout=RM, seed=1)
    rms_norm(x, epsilon=1e-5)
    _run(device, (1, 1, 32, 1024), placement="width", seed=2)
    out = _run(device, (1, 1, 128, 256), placement="L1", gamma=None, seed=3)
    host = ttnn.to_torch(out)
    rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(rm), host)


# ---------------------------------------------------------------------------
# The normalize stage's two alternative forms (both off by default) stay correct
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("knob", ["NORM_FUSED", "NORM_STREAM_STAGES"])
@pytest.mark.parametrize(
    "shape,placement,with_gamma,residual,forced",
    [
        ((1, 1, 64, 256), "L1", True, False, None),  # rows path: x * gamma * rinv + beta in one chain
        ((1, 1, 64, 256), "L1", False, False, None),  # rows path without a weight: x * rinv + beta
        ((1, 1, 96, 1024), "L1", True, False, None),  # split: + beta rides the * rinv chain
        ((1, 2, 96, 1024), "width", True, False, None),  # sharded
        ((1, 1, 32, 512), "DRAM", True, True, "streamed"),  # streamed with a residual: the block's sum recomputed
    ],
    ids=["rows", "rows_no_gamma", "split", "width", "streamed_res"],
)
def test_normalize_alternatives(device, monkeypatch, knob, shape, placement, with_gamma, residual, forced):
    monkeypatch.setattr(artifacts, knob, True)
    if forced:
        monkeypatch.setattr(artifacts, "_FORCE_REGIME", forced)
        monkeypatch.setattr(artifacts, "_FORCE_NORM_BLOCK_TILES", 4)
    _run(device, shape, gamma=ttnn.bfloat16 if with_gamma else None, placement=placement, residual=residual)
    # The 32-bit DEST never fuses (a DEST-reuse operand reaches the source register as Float16_b there).
    _run(
        device,
        shape,
        gamma=ttnn.bfloat16 if with_gamma else None,
        placement=placement,
        residual=residual,
        fp32=True,
        seed=1,
    )
