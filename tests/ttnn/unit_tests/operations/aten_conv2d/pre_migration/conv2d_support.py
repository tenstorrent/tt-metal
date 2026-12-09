# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers of the aten_conv2d pre-migration suite (not a test module).

- Inputs: torch tensors rounded to the op's dtype, uploaded TILE / DRAM interleaved with NaN in their tile padding (the
  contract: x's, the weight's and the bias's tile padding may hold anything and is never data).
- The weight goes through the public ``aten_conv2d_prepare_weight``, resolved at call time from the op's package.
- The reference is ``torch.nn.functional.conv2d`` on the CPU (the golden suite's ``pytorch_aten_conv2d``), float32 for
  bfloat16 inputs and float64 for float32 inputs.
- The check is the golden one: the structural contract (logical / padded shape, dtype, TILE, DRAM interleaved, on the
  device, zeros in the output's tile padding, finite values) plus eval/metrics.py's PCC and relative RMS at
  DEFAULT_TOLERANCES (fp32_dest_acc_en=True rows), the user's accuracy bar since 2026-12-04.
"""

from __future__ import annotations

import importlib
import math

import torch
import ttnn

PACKAGE = "ttnn.operations.aten_conv2d"
TILE = 32
NAN = float("nan")

# eval/metrics.py DEFAULT_TOLERANCES[(dtype, fp32_dest_acc_en=True)]: (PCC >=, relative RMS <=).
TOLERANCES = {ttnn.bfloat16: (0.995, 0.04), ttnn.float32: (0.999, 0.01)}
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
TTNN_DTYPE = {torch.bfloat16: ttnn.bfloat16, torch.float32: ttnn.float32}
_INT_VIEW = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


def pair(v):
    return (int(v), int(v)) if isinstance(v, int) else (int(v[0]), int(v[1]))


def round_up(v, m=TILE):
    return -(-v // m) * m


def out_shape(x_shape, w_shape, stride=1, padding=0, dilation=1):
    N, _, H, W = x_shape
    O, _, kh, kw = w_shape
    s, p, d = pair(stride), pair(padding), pair(dilation)
    return (
        N,
        O,
        (H + 2 * p[0] - d[0] * (kh - 1) - 1) // s[0] + 1,
        (W + 2 * p[1] - d[1] * (kw - 1) - 1) // s[1] + 1,
    )


def make(shape, seed, dtype, kind="randn", scale=1.0):
    """A torch tensor of `shape` already rounded to `dtype` (ttnn dtype): randn * scale, or OpInfo's uniform [-9, 9]."""
    g = torch.Generator().manual_seed(seed)
    if kind == "opinfo":
        t = torch.rand(shape, generator=g) * 18.0 - 9.0
    else:
        t = torch.randn(shape, generator=g) * scale
    return t.to(TORCH_DTYPE[dtype])


def make_weight(w_shape, seed, dtype, kind="randn"):
    """A torch weight [O, I/G, kh, kw]; randn ones scaled by 1/sqrt(fan_in), so the output and the bias are of one
    scale (a lost or misplaced bias then fails the relative-RMS gate)."""
    fan_in = w_shape[1] * w_shape[2] * w_shape[3]
    return make(w_shape, seed, dtype, kind, scale=fan_in**-0.5)


def to_device(t, device, *, layout=ttnn.TILE_LAYOUT, memory_config=None, pad=NAN, dtype=None):
    """`t` on the device; TILE tensors with `pad` (NaN by default: garbage) in their tile padding."""
    kwargs = {"pad_value": pad} if layout == ttnn.TILE_LAYOUT and pad is not None else {}
    return ttnn.from_torch(
        t,
        dtype=dtype or TTNN_DTYPE[t.dtype],
        layout=layout,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        **kwargs,
    )


def public(name):
    """The op package's public callable `name`, resolved at call time."""
    return getattr(importlib.import_module(PACKAGE), name)


def prepare_weight(*args, **kwargs):
    return public("aten_conv2d_prepare_weight")(*args, **kwargs)


def prepared(device, w, *, groups=1, form="4d", pad=NAN, keep_source=False):
    """torch weight `w` [O, I/G, kh, kw] uploaded TILE DRAM (garbage padding), in its 4-D form or its 2-D row-major
    storage [O, I/G*kh*kw], and prepared by the public entry. The caller's device weight is freed afterwards (the prepared
    weight must stand alone) unless `keep_source`; then (prepared, source) is returned."""
    if form == "2d":
        src = to_device(w.reshape(w.shape[0], -1).contiguous(), device, pad=pad)
        weight = prepare_weight(src, groups=groups, kernel_size=(int(w.shape[2]), int(w.shape[3])))
    else:
        src = to_device(w, device, pad=pad)
        weight = prepare_weight(src, groups=groups)
    if keep_source:
        return weight, src
    ttnn.deallocate(src)
    return weight


class Call:
    """One aten_conv2d call on fresh inputs: torch tensors rounded to `dtype`, their device copies (`pad` in the tile
    padding: NaN by default), the prepared weight (or a shared `weight=(torch_w, prepared)`) and the CPU reference."""

    def __init__(
        self,
        device,
        x_shape,
        w_shape,
        *,
        dtype=ttnn.bfloat16,
        bias=True,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        seed=0,
        kind="randn",
        weight=None,
        pad=NAN,
        form="4d",
    ):
        self.dtype = dtype
        self.kwargs = dict(stride=stride, padding=padding, dilation=dilation, groups=groups)
        self.x = make(x_shape, seed, dtype, kind)
        if weight is None:
            self.w = make_weight(w_shape, seed + 1, dtype, kind)
            self.weight = prepared(device, self.w, groups=groups, form=form, pad=pad)
        else:
            self.w, self.weight = weight
        self.b = make((w_shape[0],), seed + 2, dtype, kind) if bias else None
        self.tx = to_device(self.x, device, pad=pad)
        self.tb = None if self.b is None else to_device(self.b, device, pad=pad)
        self.expected = reference(self.x, self.w, self.b, **self.kwargs)

    def run(self, op, **extra):
        return op(self.tx, self.weight, self.tb, **self.kwargs, **extra)


def cache_delta(device, fn):
    """(fn(), program-cache entries it added), measured around the call only."""
    before = device.num_program_cache_entries()
    result = fn()
    return result, device.num_program_cache_entries() - before


def reference(x, w, b=None, *, stride=1, padding=0, dilation=1, groups=1):
    acc = torch.float64 if x.dtype == torch.float32 else torch.float32
    out = torch.nn.functional.conv2d(
        x.to(acc),
        w.to(acc),
        None if b is None else b.to(acc),
        stride=pair(stride),
        padding=pair(padding),
        dilation=pair(dilation),
        groups=groups,
    )
    return out.to(torch.float32)


def metrics(actual, expected):
    """eval/metrics.py compute_metrics_torch's PCC and relative RMS (float64 accumulation)."""
    a = actual.to(torch.float32).flatten()
    e = expected.to(torch.float32).flatten()
    n = a.numel()
    a_c = a - (a.sum(dtype=torch.float64) / n).to(torch.float32)
    e_c = e - (e.sum(dtype=torch.float64) / n).to(torch.float32)
    cov = (a_c * e_c).sum(dtype=torch.float64)
    denom = torch.sqrt(a_c.pow(2).sum(dtype=torch.float64) * e_c.pow(2).sum(dtype=torch.float64))
    pcc = (cov / denom).item()
    if math.isnan(pcc):
        pcc = 1.0
    diff = a - e
    abs_rms = math.sqrt((diff.pow(2).sum(dtype=torch.float64) / n).item())
    scale = e.std().item() if n > 1 else 0.0
    rms = abs_rms / scale if scale > 1e-12 else abs_rms
    return pcc, rms


def host_padded(t):
    return t.cpu().to_torch_with_padded_shape()


def check_output(out, expected, dtype, *, device=None, what="output"):
    """The output contract of one call, against the torch reference `expected` (float32). Returns the logical output
    (torch, the op's dtype)."""
    assert isinstance(out, ttnn.Tensor), f"{what}: expected a ttnn.Tensor, got {type(out).__name__}"
    shape = tuple(int(v) for v in expected.shape)
    assert tuple(int(v) for v in out.shape) == shape, f"{what}: shape {tuple(out.shape)} != {shape}"
    assert out.dtype == dtype, f"{what}: dtype {out.dtype} != {dtype}"
    assert out.layout == ttnn.TILE_LAYOUT, f"{what}: layout {out.layout}"
    assert out.storage_type() == ttnn.StorageType.DEVICE, f"{what}: not on the device"
    mc = out.memory_config()
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"{what}: {mc}"
    assert mc.buffer_type == ttnn.BufferType.DRAM, f"{what}: {mc}"
    if device is not None:
        assert out.device().id() == device.id(), f"{what}: on device {out.device().id()}, not {device.id()}"
    N, O, Ho, Wo = shape
    padded = (N, O, round_up(Ho), round_up(Wo))
    assert tuple(int(v) for v in out.padded_shape) == padded, f"{what}: padded shape {tuple(out.padded_shape)}"
    host = host_padded(out)
    assert tuple(host.shape) == padded
    assert host.dtype == TORCH_DTYPE[dtype]
    below, right = host[:, :, Ho:, :], host[:, :, :Ho, Wo:]
    assert bool((below == 0).all()) and bool((right == 0).all()), f"{what}: nonzero values in the tile padding"
    got = host[:, :, :Ho, :Wo]
    assert bool(torch.isfinite(got).all()), f"{what}: non-finite values (NaN padding read as data?)"
    pcc_min, rms_max = TOLERANCES[dtype]
    pcc, rms = metrics(got, expected)
    assert (
        pcc >= pcc_min and rms <= rms_max
    ), f"{what}: PCC {pcc:.6f} (>= {pcc_min}), relative RMS {rms:.5f} (<= {rms_max})"
    return got


def bits(t):
    return t.contiguous().view(_INT_VIEW[t.dtype])


def same_bits(a, b):
    """Bit-for-bit equality (NaN payloads and signed zeros included)."""
    return a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape) and torch.equal(bits(a), bits(b))


def assert_one_program(op):
    """Source route: the call made exactly one ttnn.generic_op dispatch (the contract: one device program per call). The
    native route has no generic_op dispatches to count; its program count is checked by the cache tests."""
    if op.mode == "source":
        assert op.last_dispatches == 1, f"expected one program per call, got {op.last_dispatches} generic_op calls"
