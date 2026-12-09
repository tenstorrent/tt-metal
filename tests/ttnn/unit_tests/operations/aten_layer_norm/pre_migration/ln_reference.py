# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Inputs, the independent reference and the output check of the aten_layer_norm pre-migration suite.

- make_inputs: seeded torch (x, weight, bias) in the dtype's torch twin. Per group of the last k dims,
  x = m_g + s_g * N(0, 1) with m_g ~ U(-3, 3), s_g ~ U(0.5, 2): the mean and rstd vary from group to group, so a
  wrong group index, scale or offset moves PCC and relative RMS of every output (a constant rstd would hide them).
  weight = +-U(0.5, 1.5), bias = 0.5 * N(0, 1), both of shape normalized_shape.
- to_device: the single torch -> ttnn chokepoint: TILE (unless told otherwise), every tile-padding element NaN (the
  contract drops x's padding from the statistics; NaN shows any read of it), NaN kept.
- reference: torch.native_layer_norm on the CPU in float64 over the inputs' values: (out, mean, rstd), mean and rstd
  of shape x.shape[:-k] + (1,) * k. Independent of ttnn.
- check_layer_norm: the returned triple against the reference and the contract: three entries; out of x's shape and
  dtype, TILE, a new buffer in `placement`, values by tolerance, zeros in its tile padding; stats=True: mean and rstd
  float32, TILE, new buffers in `placement`, values by tolerance, zeros in their tile padding; stats=False: both None.
  The inputs given in `untouched` are bit-identical afterwards (padding included).
- Tolerances: eval.metrics.DEFAULT_TOLERANCES for x's dtype with float32 accumulation (bfloat16: PCC >= 0.995,
  relative RMS <= 0.04; float32: 0.999 / 0.01), for every output. The operation has no golden suite in this checkout
  (eval/golden_tests/aten_layer_norm/ is absent), so these pipeline defaults are the bar.
"""

from __future__ import annotations

import torch
import ttnn

from eval.metrics import compute_metrics_torch, default_tolerance

TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
POISON = float("nan")
_BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


def make_inputs(shape, k, dtype, affine, seed=0):
    """(x, weight, bias) as torch tensors in `dtype`'s torch twin; weight / bias None where `affine` leaves them out.
    `affine`: "weight_bias" | "weight" | "bias" | "none"."""
    g = torch.Generator().manual_seed(seed)
    shape = tuple(shape)
    norm = shape[len(shape) - k :]
    stat_shape = shape[: len(shape) - k] + (1,) * k
    f64 = torch.float64
    offset = torch.rand(stat_shape, generator=g, dtype=f64) * 6.0 - 3.0
    scale = torch.rand(stat_shape, generator=g, dtype=f64) * 1.5 + 0.5
    x = offset + scale * torch.randn(shape, generator=g, dtype=f64)
    tdt = TORCH_DTYPE[dtype]
    weight = bias = None
    if affine in ("weight_bias", "weight"):
        sign = torch.where(torch.rand(norm, generator=g) < 0.5, -1.0, 1.0).to(f64)
        weight = (sign * (torch.rand(norm, generator=g, dtype=f64) + 0.5)).to(tdt)
    if affine in ("weight_bias", "bias"):
        bias = (0.5 * torch.randn(norm, generator=g, dtype=f64)).to(tdt)
    return x.to(tdt), weight, bias


def to_device(t, dtype, device, memory_config=None, layout=ttnn.TILE_LAYOUT):
    """torch -> ttnn on `device`; TILE tensors get NaN in every tile-padding element."""
    pad = {"pad_value": POISON, "preserve_nan_values": True} if layout == ttnn.TILE_LAYOUT else {}
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        **pad,
    )


def device_inputs(x, weight, bias, dtype, device, memory_config=None):
    """(x, weight, bias) on the device; None stays None."""
    return tuple(None if t is None else to_device(t, dtype, device, memory_config) for t in (x, weight, bias))


def reference(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    """(out, mean, rstd) in float64: torch.native_layer_norm on the CPU over the inputs' values."""
    f64 = torch.float64
    out, mean, rstd = torch.native_layer_norm(
        x.to(f64),
        list(normalized_shape),
        None if weight is None else weight.to(f64),
        None if bias is None else bias.to(f64),
        float(eps),
    )
    k = len(normalized_shape)
    stat_shape = tuple(x.shape[: x.dim() - k]) + (1,) * k
    return out, mean.reshape(stat_shape), rstd.reshape(stat_shape)


def tolerance(dtype):
    return default_tolerance(dtype, True)


def padded(t):
    """The padded host readback of a device tensor."""
    return t.cpu().to_torch_with_padded_shape()


def bits(t):
    """Bit view of a padded readback (NaN-exact comparison)."""
    return t.contiguous().view(_BITS[t.dtype]) if t.dtype in _BITS else t


def padding_of(t, shape):
    """Every element of `t`'s padded readback outside the logical `shape` (a rank-1 tensor pads as one row)."""
    p = padded(t)
    logical = list(shape)
    while len(logical) < p.dim():
        logical = [1] + logical
    inside = torch.zeros(p.shape, dtype=torch.bool)
    inside[tuple(slice(0, d) for d in logical)] = True
    return p[~inside]


def assert_values(what, actual, expected, dtype):
    """PCC and relative RMS of `actual` (a device tensor) against `expected` (float64), by `dtype`'s tolerance;
    NaN / inf where the reference is finite fails."""
    pcc_min, rms_max = tolerance(dtype)
    a = ttnn.to_torch(actual)
    a64 = a.reshape(expected.shape).to(torch.float64)
    bad = ~torch.isfinite(a64) & torch.isfinite(expected)
    assert not bool(bad.any()), (
        f"{what}: {int(bad.sum())} of {a64.numel()} values are NaN / inf where the reference is finite, first at "
        f"{tuple(int(v) for v in torch.nonzero(bad)[0])}"
    )
    if expected.numel() == 1:
        # One value: PCC and the spread relative RMS divides by are undefined. Its relative error, by the RMS bound.
        got, want = float(a64.flatten()[0]), float(expected.flatten()[0])
        assert abs(got - want) / max(abs(want), 1.0) <= rms_max, f"{what}: got {got!r}, reference {want!r}"
        return None
    m = compute_metrics_torch(a64, expected, readback_dtype=a.dtype)
    assert m.pcc >= pcc_min and m.rms <= rms_max, (
        f"{what}: pcc {m.pcc:.6f} (>= {pcc_min}) relative rms {m.rms:.5f} (<= {rms_max}) "
        f"max_abs {m.max_abs_diff:.4g}"
    )
    return m


def snapshot(*tensors):
    """Bit-exact padded readbacks of the device tensors given (None skipped), to prove them untouched later."""
    return [None if t is None else bits(padded(t)).clone() for t in tensors]


def check_layer_norm(
    result,
    expected,
    *,
    x_shape,
    normalized_shape,
    dtype,
    stats,
    placement=None,
    inputs=(),
    untouched=None,
):
    """Check one call's returned triple (see the module docstring). `inputs`: the device tensors passed (their
    buffers must not be an output's); `untouched`: snapshot(*inputs) taken before the call."""
    placement = placement or ttnn.DRAM_MEMORY_CONFIG
    assert isinstance(result, (tuple, list)) and len(result) == 3, f"expected (out, mean, rstd), got {result!r}"
    out, mean, rstd = result
    exp_out, exp_mean, exp_rstd = expected
    k = len(normalized_shape)
    stat_shape = list(x_shape[: len(x_shape) - k]) + [1] * k

    produced = [("out", out, list(x_shape), dtype, exp_out)]
    if stats:
        produced += [
            ("mean", mean, stat_shape, ttnn.float32, exp_mean),
            ("rstd", rstd, stat_shape, ttnn.float32, exp_rstd),
        ]
    else:
        assert mean is None and rstd is None, "stats=False returns (out, None, None)"

    in_addresses = {t.buffer_address() for t in inputs if t is not None}
    out_addresses = set()
    for what, t, shape, out_dtype, _ in produced:
        assert isinstance(t, ttnn.Tensor), f"{what}: got {type(t).__name__}, expected a ttnn.Tensor"
        assert list(t.shape) == shape, f"{what}: shape {list(t.shape)}, expected {shape}"
        assert t.dtype == out_dtype, f"{what}: dtype {t.dtype}, expected {out_dtype}"
        assert t.layout == ttnn.TILE_LAYOUT, f"{what}: layout {t.layout}, expected TILE"
        assert t.storage_type() == ttnn.StorageType.DEVICE and t.is_allocated(), f"{what}: not on the device"
        mc = t.memory_config()
        assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"{what}: {mc} is not interleaved"
        assert mc.buffer_type == placement.buffer_type, f"{what}: buffer type {mc.buffer_type}, expected {placement}"
        address = t.buffer_address()
        assert address not in in_addresses, f"{what} is the buffer of an input: every output is a new buffer"
        assert address not in out_addresses, f"{what} shares a buffer with another output"
        out_addresses.add(address)

    for what, t, shape, _, exp in produced:
        assert_values(what, t, exp, dtype)
    for what, t, shape, _, _ in produced:
        pad = padding_of(t, shape)
        nonzero = pad != 0  # NaN != 0 as well
        assert not bool(nonzero.any()), (
            f"{what}: {int(nonzero.sum())} of {pad.numel()} tile-padding elements are not zero, e.g. "
            f"{pad[nonzero][:4].tolist()}"
        )

    if untouched is not None:
        after = snapshot(*inputs)
        for i, (before, now) in enumerate(zip(untouched, after)):
            if before is None:
                continue
            assert torch.equal(before, now), f"input {i} changed (padding included): the op must not write its inputs"


def run_and_check(
    op, device, shape, k, dtype, affine, *, stats=True, eps=1e-5, seed=0, x_memory_config=None, memory_config=None
):
    """Build inputs, call the op through `op` with keywords, check everything. Returns the result."""
    x, w, b = make_inputs(shape, k, dtype, affine, seed=seed)
    tx, tw, tb = device_inputs(x, w, b, dtype, device, x_memory_config)
    before = snapshot(tx, tw, tb)
    norm = list(shape[len(shape) - k :])
    kwargs = {"stats": stats}
    if memory_config is not None:
        kwargs["memory_config"] = memory_config
    result = op(tx, norm, tw, tb, eps, **kwargs)
    check_layer_norm(
        result,
        reference(x, norm, w, b, eps),
        x_shape=shape,
        normalized_shape=norm,
        dtype=dtype,
        stats=stats,
        placement=memory_config,
        inputs=(tx, tw, tb),
        untouched=before,
    )
    return result
