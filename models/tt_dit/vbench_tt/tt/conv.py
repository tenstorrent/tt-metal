# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Conv2d on a mesh for the CNN scorers (RAFT, AMT, MUSIQ's stem), activations kept flattened NHWC.

Activations travel as ``(1, 1, B*H*W, C)`` tile tensors (what ``ttnn.conv2d`` returns), with the
``(B, H, W)`` geometry carried alongside in ``Act``. Eval-mode BatchNorm is folded into the conv on the
host. Weights are bf16 with fp32 accumulation; the prepared device weights are cached per input size.
"""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass

import torch

import ttnn

from .common import compute_config

Layout = tuple  # tuple of blocks; a block is a tuple of torch channel indices, padded to a whole tile


@dataclass
class Act:
    """A flattened NHWC activation: ``t`` is (1, 1, b*h*w, c) on the mesh.

    ``layout`` maps device channels to the torch model's channels when they differ: block k of the
    layout sits at device channels [sum of earlier padded block widths, ...) and holds the listed torch
    channels in order, zeros after them. ``None`` means device channel i is torch channel i.
    """

    t: ttnn.Tensor
    b: int
    h: int
    w: int
    layout: Layout | None = None

    @property
    def c(self):
        return self.t.shape[-1]

    def like(self, t, layout="same"):
        return Act(t, self.b, self.h, self.w, self.layout if layout == "same" else layout)


def blocks(*sizes, start=0):
    """Layout of consecutive torch channel ranges, one block per size."""
    out = []
    for size in sizes:
        out.append(tuple(range(start, start + size)))
        start += size
    return tuple(out)


def width(layout):
    return sum(_round32(len(block)) for block in layout)


def positions(layout):
    """(device channel, torch channel) for every real channel of a layout."""
    pos, out = 0, []
    for block in layout:
        out += [(pos + i, c) for i, c in enumerate(block)]
        pos += _round32(len(block))
    return out


def block_offsets(layout):
    offsets, pos = [], 0
    for block in layout:
        offsets.append(pos)
        pos += _round32(len(block))
    return offsets


def concat_layouts(*layouts):
    """Layout of device-channel concatenation of tensors laid out as ``layouts``, in torch channel terms.

    Torch channels of the k-th part are offset by the torch channel counts of the parts before it.
    """
    out, base = [], 0
    for layout in layouts:
        out += [tuple(base + c for c in block) for block in layout]
        base += max(c for block in layout for c in block) + 1
    return tuple(out)


def expand_conv_weight(weight, in_layout, out_layout, *, transpose=False):
    """Scatter a torch conv weight into a padded (out, in) device layout (zeros elsewhere).

    ``transpose``: ConvTranspose2d weights are (in, out, kh, kw).
    """
    w = weight.detach().float()
    if transpose:
        w = w.transpose(0, 1)
    out_pos, in_pos = positions(out_layout), positions(in_layout) if in_layout is not None else None
    in_w = width(in_layout) if in_layout is not None else w.shape[1]
    dev = torch.zeros(width(out_layout), in_w, *w.shape[2:])
    o_dev = torch.tensor([d for d, _ in out_pos])
    o_t = torch.tensor([t for _, t in out_pos])
    if in_pos is None:
        dev[o_dev] = w[o_t]
    else:
        i_dev = torch.tensor([d for d, _ in in_pos])
        i_t = torch.tensor([t for _, t in in_pos])
        dev[o_dev[:, None], i_dev[None, :]] = w[o_t[:, None], i_t[None, :]]
    return dev.transpose(0, 1) if transpose else dev


def expand_vector(vec, layout):
    """Per-channel torch vector -> device layout, zeros in padding."""
    dev = torch.zeros(width(layout))
    for d, t in positions(layout):
        dev[d] = vec[t]
    return dev


def _round32(n):
    return (n + 31) // 32 * 32


def fold_batchnorm(weight, bias, bn):
    """Fold an eval-mode BatchNorm2d that follows a conv into the conv's weight and bias."""
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    bias = bias if bias is not None else torch.zeros_like(bn.running_mean)
    return weight * scale[:, None, None, None], (bias - bn.running_mean) * scale + bn.bias


def _pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


# Explicit DRAM height-slice counts tried, in order, for convs at least CALIBRATE_MIN_ELEMENTS
# (batch * h * w * max(in, out channels)) large. See Conv._calibrate.
SLICE_CANDIDATES = (2, 4, 8, 16, 32, 64, 128, 256)
CALIBRATE_MIN_ELEMENTS = 32 << 20


@contextmanager
def _output_dropped_on_error():
    """Hold back this process's stdout and stderr (file descriptors 1 and 2) for the block.

    Unlike redirecting ``sys.stdout``, this also catches what the C++ runtime prints. If the block
    raises, its output is dropped; otherwise it is written to stderr afterwards.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    with tempfile.TemporaryFile() as captured:
        try:
            os.dup2(captured.fileno(), 1)
            os.dup2(captured.fileno(), 2)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            for fd in saved:
                os.close(fd)
        captured.seek(0)
        sys.stderr.buffer.write(captured.read())
        sys.stderr.flush()


class Conv:
    """One nn.Conv2d (optionally with a BatchNorm folded in) on the mesh."""

    def __init__(
        self, mesh, conv=None, *, weight=None, bias=None, stride=None, padding=None, bn=None, dilation=1, groups=1,
        activation=None, in_layout=None, out_layout=None, transpose=False, calibrate=True,
    ):  # fmt: skip
        """``in_layout`` / ``out_layout`` (see ``Act``) scatter the torch weight into padded device channels.

        ``transpose``: a ConvTranspose2d (weight (in, out, kh, kw)), run with ttnn.conv_transpose2d.
        ``calibrate``: pick an explicit DRAM slicing per input shape (see ``_calibrate``); False keeps ttnn's.
        """
        self.mesh = mesh
        if conv is not None:
            weight = conv.weight.detach()
            bias = conv.bias.detach() if conv.bias is not None else None
            stride, padding, dilation, groups = conv.stride, conv.padding, conv.dilation, conv.groups
            transpose = isinstance(conv, torch.nn.ConvTranspose2d)
            if isinstance(padding, str):
                raise ValueError(f"String padding {padding!r} is not supported")
        if bn is not None:
            weight, bias = fold_batchnorm(weight.float(), bias.float() if bias is not None else None, bn)
        self.transpose = transpose
        self.in_layout = in_layout
        self.out_layout = out_layout
        if in_layout is not None or out_layout is not None:
            if groups != 1:
                raise ValueError("Channel layouts need groups=1")
            torch_out = weight.shape[1] if transpose else weight.shape[0]
            out_layout = out_layout or blocks(torch_out)
            self.out_layout = out_layout
            if bias is not None:
                bias = expand_vector(bias.detach().float(), out_layout)
            weight = expand_conv_weight(weight, in_layout, out_layout, transpose=transpose)
        if transpose:
            self.in_channels, self.out_channels = weight.shape[0], weight.shape[1] * groups
        else:
            self.out_channels, self.in_channels = weight.shape[0], weight.shape[1] * groups
        self.kernel = tuple(weight.shape[-2:])
        self.stride = _pair(stride or 1)
        self.padding = _pair(padding or 0)
        self.dilation = _pair(dilation)
        self.groups = groups
        if activation not in (None, "relu"):
            raise ValueError(f"Unsupported fused activation {activation}")
        self.activation = activation
        mapper = ttnn.ReplicateTensorToMesh(mesh)
        self.weight = ttnn.from_torch(weight.detach().float(), dtype=ttnn.float32, mesh_mapper=mapper)
        self.bias = (
            ttnn.from_torch(bias.detach().float().reshape(1, 1, 1, -1), dtype=ttnn.float32, mesh_mapper=mapper)
            if bias is not None
            else None
        )
        self.compute = compute_config(mesh)
        self._prepared = {}
        self.slice_config = None  # explicit ttnn.Op2DSliceConfig; None calibrates one per input shape
        self._slices = {}
        self.calibrate = calibrate

    def out_hw(self, h, w):
        (kh, kw), (sh, sw), (dh, dw) = self.kernel, self.stride, self.dilation
        p = self.padding
        pad_h, pad_w = (p[0] + p[1], p[2] + p[3]) if len(p) == 4 else (2 * p[0], 2 * p[1])  # ttnn (t, b, l, r)
        return (h + pad_h - dh * (kh - 1) - 1) // sh + 1, (w + pad_w - dw * (kw - 1) - 1) // sw + 1

    def __call__(self, x: Act, *, dtype=ttnn.bfloat16) -> Act:
        if x.c != self.in_channels and x.t.layout == ttnn.TILE_LAYOUT:
            raise ValueError(f"Conv expects {self.in_channels} input channels, got {x.c}")
        if self.in_layout is not None and x.layout is not None and tuple(x.layout) != tuple(self.in_layout):
            raise ValueError(f"Conv input layout {x.layout} != expected {self.in_layout}")
        key = (x.b, x.h, x.w)
        if self.slice_config is None and key not in self._slices:
            return self._calibrate(x, key, dtype)
        return self._run(x, key, self.slice_config or self._slices[key], dtype)

    def _calibrate(self, x: Act, key, dtype) -> Act:
        """Pick an explicit DRAM slicing for a conv, once per input shape.

        Left to choose (``slice_config=None``), ttnn searches slice counts 1, 2, 3, ... on every call,
        estimating L1 use for each; for full-resolution convs that search costs 100-400 ms of host time
        per call against a few ms on the device. Here the first count in ``SLICE_CANDIDATES`` that runs
        (fewer slices run faster) is kept, height slices first; counts that do not fit in L1 fail before
        anything is enqueued. Small convs keep ttnn's choice, which is cheap to make for them, unless it
        fails: its L1 estimate is wrong for some odd widths (decoder 4's ConvTranspose2d at 1/16 of a
        1168-wide frame, 73 columns, clashes with its own circular buffers), and an explicit slicing runs.
        """
        self._slices[key] = None
        large = x.b * x.h * x.w * max(self.in_channels, self.out_channels) >= CALIBRATE_MIN_ELEMENTS
        if not self.calibrate:
            return self._run(x, key, None, dtype)
        if self.transpose:
            (kh, kw), (sh, sw), (dh, dw) = self.kernel, self.stride, self.dilation
            out_h = (x.h - 1) * sh - 2 * self.padding[0] + dh * (kh - 1) + 1
            out_w = (x.w - 1) * sw - 2 * self.padding[1] + dw * (kw - 1) + 1
        else:
            out_h, out_w = self.out_hw(x.h, x.w)
        candidates = [] if large else [None]
        for slice_type, extent in ((ttnn.Op2DDRAMSliceHeight, out_h), (ttnn.Op2DDRAMSliceWidth, out_w)):
            candidates += [
                ttnn.Op2DSliceConfig(slice_type=slice_type, num_slices=n) for n in SLICE_CANDIDATES if n <= extent
            ]
        for cfg in candidates:
            # A slicing that does not fit throws, and the runtime logs each throw as critical before
            # Python sees it; that expected noise is dropped. If none works, the fallback below runs
            # with its output shown, so a real error still surfaces.
            try:
                with _output_dropped_on_error():
                    out = self._run(x, key, cfg, dtype)
            except RuntimeError:
                continue
            self._slices[key] = cfg
            return out
        return self._run(x, key, None, dtype)

    def _run(self, x: Act, key, slice_config, dtype) -> Act:
        weight, bias = self._prepared.get(key, (self.weight, self.bias))
        conv_config = ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16,
            activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU) if self.activation == "relu" else None,
            config_tensors_in_dram=True,
        )
        if self.transpose:
            out, (oh, ow), (weight, bias) = ttnn.conv_transpose2d(
                input_tensor=x.t, weight_tensor=weight, bias_tensor=bias, device=self.mesh,
                in_channels=self.in_channels, out_channels=self.out_channels, batch_size=x.b,
                input_height=x.h, input_width=x.w, kernel_size=self.kernel, stride=self.stride,
                padding=self.padding, output_padding=(0, 0), dilation=self.dilation, groups=self.groups,
                conv_config=conv_config, compute_config=self.compute, dtype=dtype,
                return_output_dim=True, return_weights_and_bias=True, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dram_slice_config=slice_config,
            )  # fmt: skip
        else:
            out, (oh, ow), (weight, bias) = ttnn.conv2d(
                input_tensor=x.t, weight_tensor=weight, bias_tensor=bias, device=self.mesh,
                in_channels=self.in_channels, out_channels=self.out_channels, batch_size=x.b,
                input_height=x.h, input_width=x.w, kernel_size=self.kernel, stride=self.stride,
                padding=self.padding, dilation=self.dilation, groups=self.groups,
                conv_config=conv_config, compute_config=self.compute, dtype=dtype,
                return_output_dim=True, return_weights_and_bias=True, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                slice_config=slice_config,
            )  # fmt: skip
        self._prepared[key] = (weight, bias)
        if out.layout != ttnn.TILE_LAYOUT:
            out = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
        out = ttnn.reshape(out, (1, 1, x.b * oh * ow, out.shape[-1]))
        return Act(out, x.b, oh, ow, self.out_layout)


def instance_norm(x: Act, *, relu=False, eps=1e-5) -> Act:
    """nn.InstanceNorm2d (affine=False) per image and channel, statistics in fp32. Zero channels stay 0."""
    t = ttnn.reshape(x.t, (x.b, x.h * x.w, x.c))
    t32 = ttnn.typecast(t, ttnn.float32)
    mean = ttnn.mean(t32, dim=1, keepdim=True)
    d = ttnn.subtract(t32, mean)
    ttnn.deallocate(t32)
    var = ttnn.mean(ttnn.multiply(d, d), dim=1, keepdim=True)
    y = ttnn.multiply(d, ttnn.rsqrt(ttnn.add(var, eps)))
    ttnn.deallocate(d)
    if relu:
        y = ttnn.relu(y)
    y = ttnn.typecast(y, ttnn.bfloat16)
    return x.like(ttnn.reshape(y, (1, 1, x.b * x.h * x.w, x.c)))


class Relayout:
    """Move channels between block layouts with one matmul by a 0/1 placement matrix.

    Exact for bf16 activations (each output is one input times 1, accumulated in fp32). Lets a conv write
    a compact layout, which is much cheaper at full resolution than one 32-channel block per small group,
    and still hand later elementwise ops one tile-aligned block per group. A channel may appear in several
    destination blocks (it is copied).
    """

    def __init__(self, mesh, src_layout, dst_layout):
        src = {c: d for d, c in positions(src_layout)}
        place = torch.zeros(width(src_layout), width(dst_layout))
        for d, c in positions(dst_layout):
            place[src[c], d] = 1.0
        self.layout = dst_layout
        self.compute = compute_config(mesh)
        self.place = ttnn.from_torch(
            place, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )  # fmt: skip

    def __call__(self, x: Act) -> Act:
        return x.like(ttnn.matmul(x.t, self.place, compute_kernel_config=self.compute), self.layout)


def upload_nhwc(mesh, images, *, dtype=ttnn.bfloat16):
    """(B, C, H, W) torch, B already a multiple of the chip count -> batch-sharded flattened Act."""
    b_total, c, h, w = images.shape
    chips = mesh.get_num_devices()
    b = b_total // chips
    # Upload one image row per DRAM page, then reshape on the device: a row-major page per pixel is only
    # c elements, and writing millions of 6-12 byte pages made the upload ~3x slower.
    x = images.permute(0, 2, 3, 1).reshape(chips, 1, b * h, w * c)
    t = ttnn.from_torch(
        x.contiguous(), dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )  # fmt: skip
    return Act(ttnn.reshape(t, (1, 1, b * h * w, c)), b, h, w)


def download_nchw(mesh, x: Act):
    """Batch-sharded flattened Act -> (B_total, C, H, W) fp32 torch, in torch channel order."""
    t = ttnn.to_torch(x.t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
    chips = t.shape[0]
    t = t.reshape(chips * x.b, x.h, x.w, -1)
    if x.layout is not None:
        pos = positions(x.layout)
        out = torch.zeros(*t.shape[:3], max(c for _, c in pos) + 1)
        out[..., [c for _, c in pos]] = t[..., [d for d, _ in pos]]
        t = out
    return t.permute(0, 3, 1, 2)
