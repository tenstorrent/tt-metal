# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RAFT (large, 20 iterations) as VBench's dynamic_degree runs it, on a mesh.

Frame pairs are split across the chips. On each chip:

- The feature encoder (fnet, instance norm) runs once per frame; consecutive pairs share frames, so a
  chip with n pairs encodes n + 1 frames instead of 2n. The context encoder (cnet, batch norm folded
  into its convs) runs on each pair's first frame.
- The 4-level correlation pyramid is ``fmap1 @ avgpool^l(fmap2)^T / 16``: average pooling commutes with
  the dot product, so this equals RAFT's pooled all-pairs volume.
- The lookup samples each pixel's 9x9 window bilinearly: ``ttnn.gather`` copies the 10x10 integer block
  around the pixel's coordinates out of its zero-bordered correlation map, and a fixed 0/1 matmul plus
  an fp32 blend interpolate it. That reproduces ``grid_sample(align_corners=True, padding_mode="zeros")``
  (see ``corr.py``).
- The update block (motion encoder, separable ConvGRU, flow head) runs per iteration. Flow accumulates
  in fp32; the mask head runs only on the last iteration, the only one VBench keeps.

The convex upsampling of the last flow runs on the device in fp32 (``_convex_upsample``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import ttnn

from .common import compute_config, num_chips
from .conv import Act, Conv, instance_norm, upload_nhwc
from .corr import CorrLookup

LEVELS = 4
RADIUS = 4
WINDOW = 2 * RADIUS + 1  # 9


def _relu(x):
    return ttnn.relu(x)


class _Encoder:
    """RAFT BasicEncoder: conv7x7/2 -> 3 stages of 2 residual blocks -> conv1x1."""

    def __init__(self, mesh, enc):
        self.mesh = mesh
        self.instance = enc.norm_fn == "instance"
        if enc.norm_fn not in ("instance", "batch"):
            raise ValueError(f"Unsupported RAFT encoder norm {enc.norm_fn}")
        bn = (lambda m: m) if not self.instance else (lambda m: None)  # noqa: E731
        act = None if self.instance else "relu"
        self.conv1 = Conv(mesh, enc.conv1, bn=bn(enc.norm1), activation=act)
        self.blocks = []
        for layer in (enc.layer1, enc.layer2, enc.layer3):
            for block in layer:
                down = None
                if block.downsample is not None:
                    down = Conv(mesh, block.downsample[0], bn=bn(block.norm3))
                self.blocks.append(
                    (
                        Conv(mesh, block.conv1, bn=bn(block.norm1), activation=act),
                        Conv(mesh, block.conv2, bn=bn(block.norm2), activation=act),
                        down,
                    )
                )
        self.conv2 = Conv(mesh, enc.conv2)

    def _norm_relu(self, x: Act, relu=True):
        return instance_norm(x, relu=relu) if self.instance else x

    def __call__(self, x: Act) -> Act:
        x = self._norm_relu(self.conv1(x))
        for conv1, conv2, down in self.blocks:
            y = self._norm_relu(conv1(x))
            y = self._norm_relu(conv2(y))
            if down is not None:
                x = self._norm_relu(down(x), relu=False)
            x = y.like(ttnn.relu(ttnn.add(x.t, y.t)))
        return self.conv2(x)


def _pad_out(conv, out_channels):
    """Copy of an nn.Conv2d's weight / bias with zero output channels appended up to ``out_channels``."""
    w, b = conv.weight.detach(), conv.bias.detach()
    extra = out_channels - w.shape[0]
    return F.pad(w, (0, 0, 0, 0, 0, 0, 0, extra)), F.pad(b, (0, extra))


class _Update:
    """RAFT BasicUpdateBlock with tile-aligned channel counts.

    The flow travels as a 32-channel tensor (x, y in channels 0 and 1, zeros after) and, for the motion
    features, as 128 channels with x, y in channels 126 and 127 where RAFT concatenates it.
    """

    def __init__(self, mesh, ub):
        enc, gru, head = ub.encoder, ub.gru, ub.flow_head
        self.mesh = mesh
        self.compute = compute_config(mesh)
        # convc1 is 1x1 over the 4 x 81 lookup channels; the lookup emits each level's 81 window values
        # packed and padded to 96, so its weight is laid out the same way.
        w = enc.convc1.weight.detach()[:, :, 0, 0].reshape(256, LEVELS, WINDOW * WINDOW)
        w = F.pad(w, (0, -(-WINDOW * WINDOW // 32) * 32 - WINDOW * WINDOW)).reshape(256, -1)
        self.convc1_w = ttnn.from_torch(
            w.T.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.convc1_b = ttnn.from_torch(
            enc.convc1.bias.detach().reshape(1, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.convc2 = Conv(mesh, enc.convc2, activation="relu")
        wf1 = F.pad(enc.convf1.weight.detach(), (0, 0, 0, 0, 0, 30))  # 2 -> 32 input channels
        self.convf1 = Conv(mesh, weight=wf1, bias=enc.convf1.bias.detach(), padding=3, activation="relu")
        self.convf2 = Conv(mesh, enc.convf2, activation="relu")
        wc, bc = _pad_out(enc.conv, 128)  # 126 -> 128 outputs; the two extra are exactly 0 after relu
        self.conv = Conv(mesh, weight=wc, bias=bc, padding=1, activation="relu")
        place = torch.zeros(32, 128)
        place[0, 126], place[1, 127] = 1.0, 1.0
        self.flow_to_motion = ttnn.from_torch(
            place,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        # SepConvGRU: z and r share their input, so each direction runs them as one conv.
        self.zr = []
        self.q = []
        for zc, rc, qc in ((gru.convz1, gru.convr1, gru.convq1), (gru.convz2, gru.convr2, gru.convq2)):
            weight = torch.cat([zc.weight, rc.weight]).detach()
            bias = torch.cat([zc.bias, rc.bias]).detach()
            self.zr.append(Conv(mesh, weight=weight, bias=bias, padding=zc.padding))
            self.q.append(Conv(mesh, qc))
        self.head1 = Conv(mesh, head.conv1, activation="relu")
        w2, b2 = _pad_out(head.conv2, 32)
        self.head2 = Conv(mesh, weight=w2, bias=b2, padding=1)
        self.mask1 = Conv(mesh, ub.mask[0], activation="relu")
        m2 = ub.mask[2]
        self.mask2_w = ttnn.from_torch(
            (0.25 * m2.weight.detach()[:, :, 0, 0]).T.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.mask2_b = ttnn.from_torch(
            (0.25 * m2.bias.detach()).reshape(1, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def _gru(self, h: Act, x: Act) -> Act:
        for zr_conv, q_conv in zip(self.zr, self.q):
            zr = zr_conv(h.like(ttnn.concat([h.t, x.t], dim=-1)))
            zr = ttnn.sigmoid(zr.t)
            z = ttnn.slice(zr, [0, 0, 0, 0], [1, 1, zr.shape[2], 128])
            r = ttnn.slice(zr, [0, 0, 0, 128], [1, 1, zr.shape[2], 256])
            ttnn.deallocate(zr)
            q = q_conv(h.like(ttnn.concat([ttnn.multiply(r, h.t), x.t], dim=-1)))
            q = ttnn.tanh(q.t)
            # h = (1 - z) h + z q = h + z (q - h)
            h = h.like(ttnn.add(h.t, ttnn.multiply(z, ttnn.subtract(q, h.t))))
        return h

    def __call__(self, net: Act, inp: Act, corr, flow32, *, want_mask):
        """One iteration: returns (net, delta flow (1,1,P,32) fp32, mask or None)."""
        cor = ttnn.linear(
            corr, self.convc1_w, bias=self.convc1_b, compute_kernel_config=self.compute, activation="relu"
        )
        cor = self.convc2(net.like(cor))
        flow_bf = ttnn.typecast(flow32, ttnn.bfloat16)
        flo = self.convf2(self.convf1(net.like(flow_bf)))
        out = self.conv(cor.like(ttnn.concat([cor.t, flo.t], dim=-1)))
        motion = ttnn.add(out.t, ttnn.matmul(flow_bf, self.flow_to_motion, compute_kernel_config=self.compute))
        x = net.like(ttnn.concat([inp.t, motion], dim=-1))
        net = self._gru(net, x)
        delta = self.head2(self.head1(net))
        delta = ttnn.typecast(delta.t, ttnn.float32)
        mask = None
        if want_mask:
            m = self.mask1(net)
            mask = ttnn.linear(m.t, self.mask2_w, bias=self.mask2_b, compute_kernel_config=self.compute)
        return net, delta, mask


def _convex_upsample(flow32, mask, n, h, w):
    """RAFT ``upsample_flow`` on the device, in fp32: each of a pixel's 8x8 sub-pixels is a softmax-weighted
    sum of ``8 * flow`` at its 3x3 neighbours (zero outside the image).

    flow32: (1, 1, P, 32) fp32, x / y in channels 0 / 1. mask: (1, 1, P, 576) with torch channel
    ``k * 64 + i * 8 + j`` (neighbour k = 3 * dy + dx, sub-pixel row i, column j), already scaled by 0.25.
    Returns (1, 1, P, 128) fp32: x for the 64 sub-pixels, then y.
    """
    p = n * h * w
    m = ttnn.typecast(mask, ttnn.float32)
    logits = [ttnn.slice(m, [0, 0, 0, 64 * k], [1, 1, p, 64 * (k + 1)]) for k in range(9)]
    ttnn.deallocate(m)
    top = logits[0]
    for x in logits[1:]:
        top = ttnn.maximum(top, x)
    weights = [ttnn.exp(ttnn.subtract(x, top)) for x in logits]
    total = weights[0]
    for x in weights[1:]:
        total = ttnn.add(total, x)
    # 3x3 neighbours of 8 * flow, zero padded, as nine shifted copies
    f = ttnn.to_layout(ttnn.multiply(flow32, 8.0), ttnn.ROW_MAJOR_LAYOUT)
    f = ttnn.pad(ttnn.reshape(f, (n, h, w, 32)), [(0, 0), (1, 1), (1, 1), (0, 0)], 0.0)
    out = [None, None]
    for k in range(9):
        dy, dx = divmod(k, 3)
        nb = ttnn.slice(f, [0, dy, dx, 0], [n, dy + h, dx + w, 32])
        nb = ttnn.to_layout(ttnn.reshape(nb, (1, 1, p, 32)), ttnn.TILE_LAYOUT)
        for c in range(2):
            term = ttnn.multiply(weights[k], ttnn.slice(nb, [0, 0, 0, c], [1, 1, p, c + 1]))
            out[c] = term if out[c] is None else ttnn.add(out[c], term)
    inv = ttnn.reciprocal(total)
    return ttnn.concat([ttnn.multiply(out[0], inv), ttnn.multiply(out[1], inv)], dim=-1)


def _round32(n):
    return (n + 31) // 32 * 32


class TTRaft:
    """RAFT forward(image1, image2, iters=20, test_mode=True)[1] for a batch of frame pairs."""

    def __init__(self, mesh, model, *, pairs_per_chip=10, iters=20):
        self.mesh = mesh
        self.model = model
        self.iters = iters
        self.pairs_per_chip = pairs_per_chip
        self.fnet = _Encoder(mesh, model.fnet)
        self.cnet = _Encoder(mesh, model.cnet)
        self.update = _Update(mesh, model.update_block)
        self._lookups = {}

    def __call__(self, image1, image2):
        """(N, 3, H, W) frame pairs in [0, 255] -> (N, 2, H, W) fp32 upsampled flow."""
        chips = num_chips(self.mesh)
        flows = []
        step = self.pairs_per_chip * chips
        for start in range(0, len(image1), step):
            flows.append(self._run(image1[start : start + step], image2[start : start + step], chips))
        return torch.cat(flows)

    def _run(self, image1, image2, chips):
        total = len(image1)
        n = -(-total // chips)  # pairs per chip
        pad = n * chips - total
        if pad:
            image1 = torch.cat([image1, image1[-1:].expand(pad, -1, -1, -1)])
            image2 = torch.cat([image2, image2[-1:].expand(pad, -1, -1, -1)])
        # Each chip gets its pairs' first frames, then the last pair's second frame when pairs chain.
        chained = all(torch.equal(image2[i], image1[i + 1]) for i in range(len(image1) - 1) if (i + 1) % n)
        frames = []
        for chip in range(chips):
            first, second = image1[chip * n : (chip + 1) * n], image2[chip * n : (chip + 1) * n]
            frames.append(torch.cat([first, second[-1:]]) if chained else torch.cat([first, second]))
        frames = torch.cat(frames)
        _, _, H, W = frames.shape
        x = upload_nhwc(self.mesh, 2 * (frames.float() / 255.0) - 1.0)
        fmaps = self.fnet(x)
        hw = fmaps.h * fmaps.w
        rows = lambda a, b: ttnn.slice(fmaps.t, [0, 0, a * hw, 0], [1, 1, b * hw, fmaps.c])  # noqa: E731
        fmap1 = Act(rows(0, n), n, fmaps.h, fmaps.w)
        fmap2 = Act(rows(1, n + 1) if chained else rows(n, 2 * n), n, fmaps.h, fmaps.w)
        first_rows = ttnn.slice(x.t, [0, 0, 0, 0], [1, 1, n * H * W, x.c])
        ctx = self.cnet(Act(first_rows, n, H, W))
        net = ctx.like(ttnn.tanh(ttnn.slice(ctx.t, [0, 0, 0, 0], [1, 1, ctx.t.shape[2], 128])))
        inp = ctx.like(ttnn.relu(ttnn.slice(ctx.t, [0, 0, 0, 128], [1, 1, ctx.t.shape[2], 256])))

        key = (n, fmaps.h, fmaps.w)
        if key not in self._lookups:
            self._lookups[key] = CorrLookup(self.mesh, fmaps.h, fmaps.w, levels=LEVELS, radius=RADIUS)
        lookup = self._lookups[key]
        lookup.build(fmap1, fmap2)
        coords0 = lookup.coords0_device()
        flow = ttnn.zeros_like(coords0)
        mask = None
        for it in range(self.iters):
            corr = lookup(ttnn.add(coords0, flow))
            net, delta, mask = self.update(net, inp, corr, flow, want_mask=it == self.iters - 1)
            flow = ttnn.add(flow, delta)
        lookup.release()
        h, w = fmaps.h, fmaps.w
        up = _convex_upsample(flow, mask, n, h, w)  # (1, 1, n*h*w, 128): x then y, 8x8 sub-pixels each
        up = ttnn.to_torch(up, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        # (N, h, w, xy, i, j) -> (N, xy, 8h + i, 8w + j), as RAFT's upsample_flow lays it out
        up = up.reshape(chips * n, h, w, 2, 8, 8).permute(0, 3, 1, 4, 2, 5).reshape(chips * n, 2, 8 * h, 8 * w)
        return up[:total]
