# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Inputs, CPU references and output checks shared by the aten_conv2d pre-migration specs (test-only).

The operation is reached through its public package only, ``ttnn.operations.aten_conv2d``, resolved when called:
``aten_conv2d`` through each spec's own route, and ``aten_conv2d_prepare_weight``, which makes the ``Conv2dWeight``
every call takes. Nothing here reads the operation's planner, program descriptors or kernels.

References: ``torch.nn.functional.conv2d`` on the CPU (the contract's reference), on the device inputs' own rounded
values, in float32 for bfloat16 calls and float64 for float32 calls. Tolerances: the tt-ops-gen pipeline defaults
(``eval/metrics.py`` ``DEFAULT_TOLERANCES`` through ``check_output``: bfloat16 PCC >= 0.995 / relative RMS <= 0.04,
float32 PCC >= 0.999 / relative RMS <= 0.01), the op's accuracy bar since 2026-12-04.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import ttnn

from eval.metrics import check_output

PACKAGE = "ttnn.operations.aten_conv2d"
TILE = 32
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}


def public():
    """The public package, resolved at call time (after the port it still exports both entry points)."""
    return importlib.import_module(PACKAGE)


def pair(v):
    """torch's int-or-pair argument as an (h, w) tuple; a 1-element list expands, as ATen does."""
    if isinstance(v, int):
        return (v, v)
    t = tuple(v)
    return (t[0], t[0]) if len(t) == 1 else (t[0], t[1])


def out_extent(size, k, s, p, d):
    return (size + 2 * p - d * (k - 1) - 1) // s + 1


def roundup(v, m=TILE):
    return -(-v // m) * m


@dataclass(frozen=True)
class Conv:
    """One aten_conv2d call: x (N, C, H, W), o output channels, a (kh, kw) kernel and torch's conv arguments."""

    x: tuple
    o: int
    k: tuple
    stride: tuple = (1, 1)
    padding: tuple = (0, 0)
    dilation: tuple = (1, 1)
    groups: int = 1
    bias: bool = True
    dtype: object = ttnn.bfloat16
    dist: str = "randn"

    @property
    def w(self):
        return (self.o, self.x[1] // self.groups, *self.k)

    @property
    def out(self):
        n, _, h, w = self.x
        return (
            n,
            self.o,
            out_extent(h, self.k[0], self.stride[0], self.padding[0], self.dilation[0]),
            out_extent(w, self.k[1], self.stride[1], self.padding[1], self.dilation[1]),
        )

    def kwargs(self):
        return {"stride": self.stride, "padding": self.padding, "dilation": self.dilation, "groups": self.groups}

    def but(self, **changes):
        return dataclasses.replace(self, **changes)


def conv(x, o, k, s=1, p=0, d=1, g=1, *, bias=True, dtype=ttnn.bfloat16, dist="randn"):
    return Conv(tuple(x), o, pair(k), pair(s), pair(p), pair(d), g, bias, dtype, dist)


@dataclass
class Data:
    """A call's torch inputs, already rounded to the call's dtype (what the device holds)."""

    x: torch.Tensor
    w: torch.Tensor
    b: torch.Tensor | None


def make_data(case, seed):
    """randn activations / bias and 1/sqrt(fan_in)-scaled randn weights, or OpInfo's uniform [-9, 9] ("opinfo")."""
    gen = torch.Generator().manual_seed(seed)
    tdt = TORCH_DTYPE[case.dtype]

    def draw(shape, scale=1.0):
        if case.dist == "opinfo":
            return torch.rand(shape, generator=gen) * 18 - 9
        return torch.randn(shape, generator=gen) * scale

    fan_in = case.w[1] * case.k[0] * case.k[1]
    x = draw(case.x).to(tdt)
    w = draw(case.w, 1 / math.sqrt(fan_in)).to(tdt)
    b = draw((case.o,)).to(tdt) if case.bias else None
    return Data(x, w, b)


def torch_conv(x, w, b, *, stride=1, padding=0, dilation=1, groups=1, dtype=ttnn.bfloat16):
    acc = torch.float64 if dtype == ttnn.float32 else torch.float32
    return F.conv2d(
        x.to(acc),
        w.to(acc),
        None if b is None else b.to(acc),
        stride=pair(stride),
        padding=pair(padding),
        dilation=pair(dilation),
        groups=groups,
    )


def reference(case, data):
    return torch_conv(data.x, data.w, data.b, **case.kwargs(), dtype=case.dtype)


def to_device(t, dtype, device, *, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, poison=True):
    """`t` on the device. With `poison`, a TILE tensor's tile padding holds NaN (filled on the host, every bit kept):
    the contract says x's, the weight's and the bias's tile padding may hold anything and is never data."""
    kwargs = {}
    if poison and layout == ttnn.TILE_LAYOUT:
        kwargs = {"pad_value": float("nan"), "preserve_nan_values": True}
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=memory_config, **kwargs)


def prepare_weight(w_dev, *, groups=1, kernel_size=None, package=None):
    pkg = package if package is not None else public()
    return pkg.aten_conv2d_prepare_weight(w_dev, groups=groups, kernel_size=kernel_size)


def device_weight(case, data, device, *, form="4d", package=None, keep_source=False, poison=True):
    """The Conv2dWeight of `data.w`, prepared from its 4-D form or its row-major 2-D storage [O, I/G*kh*kw]. The
    caller's source tensor is freed after the preparation unless `keep_source` (the prepared weight is op-owned)."""
    src = data.w if form == "4d" else data.w.reshape(case.o, -1)
    w_dev = to_device(src, case.dtype, device, poison=poison)
    weight = prepare_weight(w_dev, groups=case.groups, kernel_size=None if form == "4d" else case.k, package=package)
    if keep_source:
        return weight, w_dev
    ttnn.deallocate(w_dev)
    return weight


def device_inputs(case, data, device, *, form="4d", package=None, poison=True):
    """(x, Conv2dWeight, bias or None) on the device: TILE, DRAM interleaved, NaN in every tile padding."""
    x = to_device(data.x, case.dtype, device, poison=poison)
    weight = device_weight(case, data, device, form=form, package=package, poison=poison)
    bias = to_device(data.b, case.dtype, device, poison=poison) if data.b is not None else None
    return x, weight, bias


def check_conv(out, expected, dtype, *, padding_zeros=True):
    """The output contract: a device tensor of torch's output shape, the input dtype, TILE, DRAM interleaved, its
    padded shape the tile-rounded logical one, values within the pipeline's default tolerance of the CPU reference
    (finite: a NaN or Inf fails `check_output`), and zeros in its tile padding."""
    assert isinstance(out, ttnn.Tensor), f"expected a ttnn.Tensor, got {type(out).__name__}"
    assert out.storage_type() == ttnn.StorageType.DEVICE, "the output must be on the device"
    mc = out.memory_config()
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"output not interleaved: {mc}"
    assert mc.buffer_type == ttnn.BufferType.DRAM, f"output not in DRAM: {mc}"
    shape = list(expected.shape)
    padded = list(out.padded_shape)
    assert padded == [*shape[:2], roundup(shape[2]), roundup(shape[3])], f"padded shape {padded} for {shape}"
    check_output(out, expected, shape=shape, dtype=dtype, expected_layout=ttnn.TILE_LAYOUT, input_dtype=dtype)
    if padding_zeros and padded != shape:
        full = ttnn.from_device(out).to_torch_with_padded_shape()
        mask = torch.ones(padded, dtype=torch.bool)
        mask[:, :, : shape[2], : shape[3]] = False
        pad = full[mask]
        bad = pad != 0  # NaN != 0 too; -0.0 == 0 (a packer artefact, not a miss)
        assert not bool(bad.any()), (
            f"the output's tile padding must be zeros: {int(bad.sum())} of {pad.numel()} are not, "
            f"e.g. {pad[bad][:4].tolist()}"
        )


def host(t):
    return ttnn.to_torch(t)
