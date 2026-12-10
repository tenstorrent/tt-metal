# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""W not a multiple of 32: the padding columns of a row's last tile enter neither Σx² nor the count, whatever they hold.

A tensor made by `ttnn.from_torch` has zeros in its padding, which a missing mask would never show. So every value
test here runs the op on an input whose padding holds garbage: the result of an rms_norm with a row-major bias, whose
beta past W (the stick's tail) lands in the result's padding columns. The test reads that padding back to show it is
not zero, then normalizes the tensor again and compares with the reference of its logical values.

  * structure (host): the column mask after the reduce scaler, the xmask ring, the extra Σx² partial, column partials
    kept on for a masked split;
  * values in every regime: rows resident, streamed (with and without a residual: the masked tile is a partial of its
    own after the blocks), the interleaved W split, width- and block-sharded (only the last slice's core masks), in
    place; with and without a weight; W % 32 above and below 16 (a mask the reduce's one-face scaler cannot express);
    one tile wide (W < 32: the masked tile is the whole row); both accumulators; an MX input;
  * one device session: the op after other programs and before a tt-metal program.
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


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32, math_approx_mode=not fp32
    )


@pytest.fixture
def regime(monkeypatch):
    def set_regime(name, max_k=None):
        monkeypatch.setattr(artifacts, "_FORCE_REGIME", name)
        monkeypatch.setattr(artifacts, "_FORCE_NORM_BLOCK_TILES", max_k)

    return set_regime


def _stick_tail_bias(device, W, dtype=ttnn.bfloat16):
    """A row-major bias [ceil(W/32), 32] whose values past W are large: they become the padding of the result."""
    rows = -(-W // 32)
    held = torch.randn(rows * 32) * 0.1
    held[W:] = 20.0 + torch.rand(rows * 32 - W) * 10.0
    return ttnn.from_torch(held.reshape(rows, 32), dtype=dtype, layout=RM, device=device)


def _garbage_padded(device, shape, dtype, placement):
    """A tile-layout tensor of `shape` whose padding columns hold garbage, and its logical values."""
    tx = as_stored(torch.randn(*shape), dtype, TILE).float()
    x = ttnn.from_torch(
        tx, dtype=dtype, layout=TILE, device=device, memory_config=memory_config_for(device, shape, placement)
    )
    y = rms_norm(x, epsilon=1e-5, weight=None, bias=_stick_tail_bias(device, shape[-1]))
    padded = y.cpu().to_torch_with_padded_shape().float()
    assert padded[..., shape[-1] :].abs().min() > 1.0, "the padding should hold the bias's stick tail"
    return y, ttnn.to_torch(y).double()


def _check(got, exact, dtype):
    if dtype in ttnn.MX_DTYPES:
        expected = as_stored(exact.float(), dtype, TILE).double()
        pcc = pcc_of(got, expected)
        assert pcc >= mx_pcc(dtype), pcc
        return
    rel_rms = relative_rms(got, exact)
    pcc = pcc_of(got, exact)
    # Unmasked, the garbage padding (values 20 to 30) shrinks every result by 10 to 25 % (rel RMS 0.1 to 0.2).
    assert pcc > 0.9995 and rel_rms < 0.02, f"pcc={pcc:.6f} rel_rms={rel_rms:.5f}"


def _run(
    device,
    shape,
    dtype=ttnn.bfloat16,
    *,
    placement="DRAM",
    fp32=False,
    gamma=True,
    residual=False,
    inplace=False,
    seed=0,
    eps=1e-5,
):
    torch.manual_seed(seed)
    W = shape[-1]
    y, yv = _garbage_padded(device, shape, dtype, placement)
    g, gv = None, None
    if gamma:
        gv = as_stored(torch.randn(-(-W // 32) * 32), ttnn.bfloat16, RM).float()
        g = ttnn.from_torch(gv.reshape(-1, 32), dtype=ttnn.bfloat16, layout=RM, device=device)
    r, rv = None, None
    if residual:
        # The residual's padding holds garbage too (another rms_norm with a stick-tail bias, placed as y is).
        r, rv = _garbage_padded(device, shape, dtype, placement)
    kwargs = {"program_config": program_config_for(y, inplace=True)} if inplace else {}
    out = rms_norm(y, epsilon=eps, weight=g, residual_input_tensor=r, compute_kernel_config=_config(fp32), **kwargs)
    assert list(out.shape) == list(shape) and out.memory_config() == y.memory_config()
    exact = reference(yv, eps, weight=gv, residual=rv)
    _check(ttnn.to_torch(out).double(), exact, dtype)


# ---------------------------------------------------------------------------
# Structure (host only)
# ---------------------------------------------------------------------------


def test_width_partial(device):
    for W, P in ((50, 18), (17, 17), (4022, 22), (64, 0), (2048, 0)):
        x = ttnn.from_torch(torch.zeros(1, 1, 32, W), dtype=ttnn.bfloat16, layout=TILE, device=device)
        assert artifacts.width_partial(x) == P


@pytest.mark.parametrize("W", [50, 64])
def test_rings(device, W):
    """Masked: the reduce scaler ring holds the column mask after the scaler, xmask exists, sq_acc holds the row's
    two partials; aligned: none of it."""
    shape = (1, 1, 64, W)
    x = ttnn.from_torch(torch.zeros(shape), dtype=ttnn.bfloat16, layout=TILE, device=device)
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    spec, _, _ = artifacts.create_program_artifacts(
        x, None, out, epsilon=1e-5, config=artifacts.resolve_compute_config(_config(False))
    )
    rings = {d.unique_id: d for d in spec.dataflow_buffers}
    masked = W % 32 != 0
    assert (artifacts.XMASK in rings) == masked
    if masked:
        assert rings[artifacts.REDUCE_SCALER].num_entries == 2
    else:
        # An aligned row's statistic stays in DEST (rows_stat_in_dest): no scaler tile and no sq_acc ring,
        # and without a weight the weight reader has no ring and is not built.
        assert artifacts.REDUCE_SCALER not in rings and artifacts.SQ_ACC not in rings
        assert all(k.unique_id != "weight_reader" for k in spec.kernels)
    compute = next(k for k in spec.kernels if k.unique_id == "compute")
    assert compute.compile_time_args["width_partial"] == W % 32
    assert compute.compile_time_args["sq_partials"] == (2 if masked else 1)


def test_sq_partials():
    assert artifacts.sq_partials("resident", 2, 2, False, masked=True) == 2
    assert artifacts.sq_partials("resident", 1, 1, False, masked=True) == 1  # one tile: the masked tile alone
    assert artifacts.sq_partials("streamed", 8, 4, True, masked=True) == 3  # 7 tiles in 2 blocks, + the last
    assert artifacts.sq_partials("streamed", 8, 4, True, masked=False) == 2
    assert artifacts.sq_partials("streamed", 1, 1, True, masked=True) == 1


def test_masked_split_keeps_column_partials():
    n = artifacts.SPLIT_PARTIAL_REDUCED_MIN_TILES
    assert not artifacts.partial_reduced("split", n - 1) and artifacts.partial_reduced("split", n - 1, masked=True)
    assert not artifacts.partial_reduced("resident", 4, masked=True)


# ---------------------------------------------------------------------------
# Values: garbage in the padding, every regime
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fp32", [False, True], ids=["fp16acc", "fp32acc"])
@pytest.mark.parametrize(
    "shape", [(1, 1, 32, 50), (1, 1, 64, 17), (4, 2, 32, 47), (1, 1, 32, 519)], ids=["W50", "W17", "W47_batch", "W519"]
)
def test_resident(device, regime, shape, fp32):
    regime("resident")
    _run(device, shape, fp32=fp32)


@pytest.mark.parametrize("residual", [False, True], ids=["plain", "residual"])
@pytest.mark.parametrize(
    "shape,max_k", [((1, 1, 32, 519), 4), ((1, 1, 64, 42), 1), ((1, 1, 32, 17), 1)], ids=["W519_k4", "W42_k1", "W17_k1"]
)
def test_streamed(device, regime, shape, max_k, residual):
    regime("streamed", max_k)
    _run(device, shape, residual=residual)


@pytest.mark.parametrize("gamma", [True, False], ids=["gamma", "no_gamma"])
def test_resident_residual(device, regime, gamma):
    regime("resident")
    _run(device, (1, 1, 64, 42), residual=True, gamma=gamma)


@pytest.mark.parametrize("fp32", [False, True], ids=["fp16acc", "fp32acc"])
@pytest.mark.parametrize("W", [4022, 1000], ids=["W4022_wide_slices", "W1000_narrow_slices"])
def test_split(device, regime, W, fp32):
    """Wide slices send column partials anyway; narrow ones (under SPLIT_PARTIAL_REDUCED_MIN_TILES) send them only
    because the row is masked."""
    regime("split")
    x = ttnn.from_torch(torch.zeros(1, 1, 32, W), dtype=ttnn.bfloat16, layout=TILE, device=device)
    blocking = artifacts.select_blocking(x, None, x)
    assert blocking.regime == "split" and len(blocking.group) > 1
    _run(device, (1, 1, 32, W), fp32=fp32)


@pytest.mark.parametrize("placement", ["width", "block"])
@pytest.mark.parametrize("shape", [(1, 1, 32, 50), (1, 1, 64, 17), (1, 1, 64, 519)], ids=["W50", "W17", "W519"])
def test_sharded(device, shape, placement):
    _run(device, shape, placement=placement)


@pytest.mark.parametrize("placement", ["width", "block"])
def test_sharded_residual_no_gamma(device, placement):
    _run(device, (1, 1, 64, 127), placement=placement, residual=True, gamma=False)


def test_sharded_in_place(device):
    _run(device, (1, 1, 64, 519), placement="width", inplace=True)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.mxint8, ttnn.mxfp4], ids=["f32", "mxint8", "mxfp4"])
def test_formats(device, dtype):
    _run(device, (1, 1, 32, 50), dtype, fp32=dtype == ttnn.float32)


def test_session(device):
    """In one device session: after another program, then before a tt-metal program."""
    x = ttnn.from_torch(torch.randn(1, 1, 32, 64), dtype=ttnn.bfloat16, layout=TILE, device=device)
    rms_norm(x, epsilon=1e-5)
    _run(device, (1, 1, 64, 50))
    y, _ = _garbage_padded(device, (1, 1, 32, 42), ttnn.bfloat16, "DRAM")
    out = rms_norm(y, epsilon=1e-5)
    assert ttnn.to_torch(ttnn.to_layout(out, RM)).shape == (1, 1, 32, 42)
