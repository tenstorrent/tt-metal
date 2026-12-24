# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""AMT-S frame interpolation (VBench motion_smoothness) on a mesh, as ``model(img0, img1, embt, eval=True)``.

Frame pairs are split across the chips and every stage runs on the device:

- feature encoder (instance norm) and the bidirectional correlation pyramid (``corr.CorrLookup`` twice,
  fmap0 -> fmap1 and fmap1 -> fmap0, radius 3);
- the IFRNet pyramid encoder, the three decoders and update blocks, with PReLU / LeakyReLU, transposed
  convs, bilinear resizes (``ttnn.upsample``; downsizing by 2 or 4 is an exact 2x2 average pool) and
  warps (``ttnn.grid_sample``; border padding is the zeros mode on coordinates clamped to the image);
- the multi-flow combination at full resolution, except its final warps (below).

AMT's odd channel counts (20, 44, 76, ...) travel in tile-aligned channel blocks (``conv.Act.layout``),
so concatenation and splitting are whole-tile slices; a conv scatters the torch weight into the blocks.

Two exact rewrites keep the full-resolution path in fp32 and cheap: the final warps sample the original
frames, not the mean-subtracted ones (bilinear weights with border padding sum to 1, so
``mask * warp(img0 - m) + (1 - mask) * warp(img1 - m) + m == mask * warp(img0) + (1 - mask) * warp(img1)``),
and the embt input channel of the first decoder is a constant block.

The final warps of the original frames run on the host (torch ``grid_sample``, exact fp32): the device
downloads their sampling grids and uploads the warped frames. ``ttnn.grid_sample`` reads its input at
bf16 precision and computes coordinates at reduced precision, which put about one grey level of error
into every interpolated frame of a bright clip (motion_smoothness off by 0.003, over its tolerance),
and a systematic offset of about half a grey level even with the input split into bf16 high and low
parts. The interpolated frame is compared with the real one pixel by pixel, so it needs this
precision; the warps inside the network (feature maps, lower resolutions) stay on the device.
"""

from __future__ import annotations

import torch

import ttnn

from .common import num_chips
from .conv import Act, Conv, Relayout, blocks, concat_layouts, expand_vector, instance_norm, upload_nhwc, width
from .corr import CorrLookup, lookup_layout

TILE = 32


def _rep(mesh, t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )


def cat(*acts):
    """Channel concatenation of Acts whose layouts are block lists."""
    layout = concat_layouts(*[a.layout for a in acts])
    return acts[0].like(ttnn.concat([a.t for a in acts], dim=-1), layout)


def split(x: Act, groups):
    """Split an Act into Acts of consecutive layout blocks; ``groups`` counts blocks per part.

    Each part's layout is renumbered from torch channel 0.
    """
    out, start, offset = [], 0, 0
    for g in groups:
        part = x.layout[start : start + g]
        w = width(part)
        t = ttnn.slice(x.t, [0, 0, 0, offset], [1, 1, x.t.shape[2], offset + w])
        base = min(c for block in part for c in block)
        out.append(x.like(t, tuple(tuple(c - base for c in block) for block in part)))
        start += g
        offset += w
    return out


class PReLU:
    def __init__(self, mesh, prelu, layout):
        a = prelu.weight.detach().float()
        a = a.expand(len([c for block in layout for c in block])) if a.numel() == 1 else a
        self.a = _rep(mesh, expand_vector(a, layout).reshape(1, 1, 1, -1))

    def __call__(self, x: Act) -> Act:
        pos = ttnn.relu(x.t)
        return x.like(ttnn.add(pos, ttnn.multiply(ttnn.subtract(x.t, pos), self.a)))


def lrelu(x: Act) -> Act:
    return x.like(ttnn.leaky_relu(x.t, negative_slope=0.1))


class ConvPReLU:
    """IFRNet ``convrelu``: conv followed by per-channel PReLU, in the given channel layouts."""

    def __init__(self, mesh, seq, in_layout, out_layout=None):
        conv, prelu = seq[0], seq[1]
        self.conv = Conv(mesh, conv, in_layout=in_layout, out_layout=out_layout)
        self.prelu = PReLU(mesh, prelu, self.conv.out_layout)

    def __call__(self, x):
        return self.prelu(self.conv(x))


class ResBlock:
    """IFRNet ResBlock: the last ``side`` channels get two extra convs on the way through."""

    def __init__(self, mesh, rb, in_layout):
        c, s = rb.conv1[0].in_channels, rb.side_channels
        rs = blocks(c - s, s)
        self.conv1 = ConvPReLU(mesh, rb.conv1, in_layout, rs)
        self.conv2 = ConvPReLU(mesh, rb.conv2, blocks(s))
        self.conv3 = ConvPReLU(mesh, rb.conv3, rs, rs)
        self.conv4 = ConvPReLU(mesh, rb.conv4, blocks(s))
        self.conv5 = Conv(mesh, rb.conv5, in_layout=rs, out_layout=in_layout)
        self.prelu = PReLU(mesh, rb.prelu, in_layout)

    def __call__(self, x: Act) -> Act:
        res, side = split(self.conv1(x), [1, 1])
        out = self.conv3(cat(res, self.conv2(side)))
        res, side = split(out, [1, 1])
        out = self.conv5(cat(res, self.conv4(side)))
        return self.prelu(x.like(ttnn.add(x.t, out.t)))


def resize_down(x: Act, factor) -> Act:
    """F.interpolate(scale_factor=1/factor, bilinear, align_corners=False) for factor 2 or 4 (exact)."""
    if factor not in (2, 4):
        raise ValueError(f"Unsupported downscale {factor}")
    t = ttnn.to_layout(x.t, ttnn.ROW_MAJOR_LAYOUT)
    t = ttnn.reshape(t, (x.b, x.h, x.w, x.c))
    off = factor // 2 - 1  # bilinear at 1/4 averages the middle 2x2 of each 4x4 block
    if off:
        t = ttnn.slice(t, [0, off, off, 0], [x.b, x.h, x.w, x.c])
    h, w = t.shape[1], t.shape[2]
    oh, ow = x.h // factor, x.w // factor
    t = ttnn.reshape(t, (1, 1, x.b * h * w, x.c))
    t = ttnn.avg_pool2d(
        t,
        batch_size=x.b,
        input_h=h,
        input_w=w,
        channels=x.c,
        kernel_size=[2, 2],
        stride=[factor, factor],
        padding=[0, 0],
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    t = ttnn.to_layout(ttnn.reshape(t, (1, 1, x.b * oh * ow, x.c)), ttnn.TILE_LAYOUT)
    return Act(t, x.b, oh, ow, x.layout)


# ttnn's bilinear upsample builds its output in L1, so large batches are upsampled a few images at a time.
UPSAMPLE_L1_BYTES = 32 << 20


def resize_up(x: Act, factor) -> Act:
    """F.interpolate(scale_factor=factor, bilinear, align_corners=False), integer factor."""
    t = ttnn.to_layout(x.t, ttnn.ROW_MAJOR_LAYOUT)
    if t.dtype != ttnn.bfloat16:
        t = ttnn.typecast(t, ttnn.bfloat16)
    oh, ow = x.h * factor, x.w * factor
    per_image = oh * ow * x.c * 2
    step = max(1, min(x.b, UPSAMPLE_L1_BYTES // per_image))
    parts = []
    for start in range(0, x.b, step):
        b = min(step, x.b - start)
        part = ttnn.slice(t, [0, 0, start * x.h * x.w, 0], [1, 1, (start + b) * x.h * x.w, x.c]) if step < x.b else t
        part = ttnn.upsample(
            ttnn.reshape(part, (b, x.h, x.w, x.c)),
            scale_factor=factor,
            mode="bilinear",
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        parts.append(ttnn.reshape(part, (1, 1, b * oh * ow, x.c)))
    t = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
    t = ttnn.to_layout(t, ttnn.TILE_LAYOUT)
    return Act(t, x.b, oh, ow, x.layout)


class Warper:
    """flow_utils.warp: bilinear, border padding, align_corners=True, flow in pixels."""

    def __init__(self, mesh):
        self.mesh = mesh
        self._base = {}

    def base(self, b, h, w):
        """(1, 1, b*h*w, 32) fp32 normalized grid, x and y in channels 0 and 1."""
        key = (b, h, w)
        if key not in self._base:
            xx = torch.linspace(-1.0, 1.0, w).view(1, w).expand(h, w)
            yy = torch.linspace(-1.0, 1.0, h).view(h, 1).expand(h, w)
            g = torch.zeros(h * w, TILE)
            g[:, 0], g[:, 1] = xx.reshape(-1), yy.reshape(-1)
            self._base[key] = _rep(self.mesh, g.repeat(b, 1)[None, None], ttnn.float32)
            sc = torch.zeros(1, 1, 1, TILE)
            sc[..., 0], sc[..., 1] = 1.0 / ((w - 1.0) / 2.0), 1.0 / ((h - 1.0) / 2.0)
            self._base[key + ("scale",)] = _rep(self.mesh, sc, ttnn.float32)
        return self._base[key], self._base[key + ("scale",)]

    def grid(self, flow: Act, flow_channel=0):
        """Sampling grid (b, h, w, 2) fp32 row-major from flow channels ``flow_channel``, +1."""
        base, scale = self.base(flow.b, flow.h, flow.w)
        f = flow.t
        if flow_channel:
            f = ttnn.slice(f, [0, 0, 0, flow_channel], [1, 1, f.shape[2], flow_channel + 2])
            f = ttnn.pad(f, [(0, 0), (0, 0), (0, 0), (0, TILE - 2)], 0.0)
        f = ttnn.typecast(f, ttnn.float32) if f.dtype != ttnn.float32 else f
        g = ttnn.clamp(ttnn.add(base, ttnn.multiply(f, scale)), -1.0, 1.0)
        g = ttnn.slice(g, [0, 0, 0, 0], [1, 1, g.shape[2], 2])
        g = ttnn.to_layout(g, ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.reshape(g, (flow.b, flow.h, flow.w, 2))

    def sample(self, img: Act, grid, *, dtype=ttnn.bfloat16) -> Act:
        t = ttnn.to_layout(img.t, ttnn.ROW_MAJOR_LAYOUT)
        if t.dtype != dtype:
            t = ttnn.typecast(t, dtype)
        t = ttnn.reshape(t, (img.b, img.h, img.w, img.c))
        out = ttnn.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        out = ttnn.reshape(out, (1, 1, img.b * img.h * img.w, img.c))
        return img.like(ttnn.to_layout(out, ttnn.TILE_LAYOUT))

    def __call__(self, img: Act, flow: Act, flow_channel=0) -> Act:
        return self.sample(img, self.grid(flow, flow_channel))


class _FeatEncoder:
    """AMT SmallEncoder (instance norm, bottleneck blocks) -> 1/8-resolution features."""

    def __init__(self, mesh, enc):
        if enc.norm_fn != "instance":
            raise ValueError(f"Unsupported AMT encoder norm {enc.norm_fn}")
        self.conv1 = Conv(mesh, enc.conv1, out_layout=blocks(enc.conv1.out_channels))
        self.blocks = []
        layout = self.conv1.out_layout
        for layer in (enc.layer1, enc.layer2, enc.layer3):
            for b in layer:
                c1 = Conv(mesh, b.conv1, in_layout=layout)
                c2 = Conv(mesh, b.conv2, in_layout=c1.out_layout)
                c3 = Conv(mesh, b.conv3, in_layout=c2.out_layout)
                down = Conv(mesh, b.downsample[0], in_layout=layout) if b.downsample is not None else None
                self.blocks.append((c1, c2, c3, down))
                layout = c3.out_layout
        self.conv2 = Conv(mesh, enc.conv2, in_layout=layout)

    def __call__(self, x: Act) -> Act:
        x = instance_norm(self.conv1(x), relu=True)
        for c1, c2, c3, down in self.blocks:
            y = instance_norm(c1(x), relu=True)
            y = instance_norm(c2(y), relu=True)
            y = instance_norm(c3(y), relu=True)
            if down is not None:
                x = instance_norm(down(x))
            x = y.like(ttnn.relu(ttnn.add(x.t, y.t)))
        return self.conv2(x)


class _Update:
    """AMT SmallUpdateBlock; flow travels as two 2-channel blocks (flow0, flow1)."""

    def __init__(self, mesh, ub, corr_layout, cdim):
        self.scale = ub.scale_factor
        self.convc1 = Conv(mesh, ub.convc1, in_layout=corr_layout)
        flow_layout = blocks(2, 2)
        self.convf1 = Conv(mesh, ub.convf1, in_layout=flow_layout)
        self.convf2 = Conv(mesh, ub.convf2, in_layout=self.convf1.out_layout)
        self.conv = Conv(mesh, ub.conv, in_layout=concat_layouts(self.convc1.out_layout, self.convf2.out_layout))
        net_layout = blocks(cdim)
        gru_in = concat_layouts(self.conv.out_layout, flow_layout, net_layout)
        self.gru1 = Conv(mesh, ub.gru[0], in_layout=gru_in)
        self.gru2 = Conv(mesh, ub.gru[2], in_layout=self.gru1.out_layout)
        self.feat1 = Conv(mesh, ub.feat_head[0], in_layout=self.gru2.out_layout)
        self.feat2 = Conv(mesh, ub.feat_head[2], in_layout=self.feat1.out_layout)
        self.flow1 = Conv(mesh, ub.flow_head[0], in_layout=self.gru2.out_layout)
        self.flow2 = Conv(mesh, ub.flow_head[2], in_layout=self.flow1.out_layout, out_layout=blocks(2, 2))

    def __call__(self, net: Act, flow: Act, corr: Act):
        if self.scale is not None:
            net = resize_down(net, self.scale)
        cor = lrelu(self.convc1(corr))
        flo = lrelu(self.convf2(lrelu(self.convf1(flow))))
        inp = lrelu(self.conv(cat(cor, flo)))
        out = self.gru2(lrelu(self.gru1(cat(inp, flow, net))))
        delta_net = self.feat2(lrelu(self.feat1(out)))
        delta_flow = self.flow2(lrelu(self.flow1(out)))
        if self.scale is not None:
            delta_net = resize_up(delta_net, self.scale)
            delta_flow = resize_up(delta_flow, self.scale)
            delta_flow = delta_flow.like(ttnn.multiply(delta_flow.t, float(self.scale)))
        return delta_net, delta_flow


class _Decoder:
    """IFRNet Init / Intermediate decoder, or AMT MultiFlowDecoder (``num_flows``)."""

    def __init__(self, mesh, dec, *, in_layout, out_layout):
        seq = dec.convblock
        self.convrelu = ConvPReLU(mesh, seq[0], in_layout)
        self.res = ResBlock(mesh, seq[1], self.convrelu.conv.out_layout)
        self.up = Conv(mesh, seq[2], in_layout=self.convrelu.conv.out_layout, out_layout=out_layout)

    def __call__(self, x: Act) -> Act:
        return self.up(self.res(self.convrelu(x)))


class TTAmt:
    """AMT-S ``model(img0, img1, embt, scale_factor=1.0, eval=True)['imgt_pred']`` for frame pairs."""

    def __init__(self, mesh, model, *, pairs_per_chip=5):
        self.mesh = mesh
        self.model = model
        self.pairs_per_chip = pairs_per_chip
        self.radius, self.levels = model.radius, model.corr_levels
        self.num_flows = model.num_flows
        c = model.channels  # [20, 32, 44, 56]
        self.feat = _FeatEncoder(mesh, model.feat_encoder)
        self.feat_dim = model.feat_encoder.conv2.out_channels
        # IFRNet pyramid encoder: 4 x (conv stride 2 + PReLU, conv + PReLU)
        self.pyramid = []
        layout = None
        for idx in range(len(c)):
            seq = getattr(model.encoder, f"pyramid{idx + 1}")
            a = ConvPReLU(mesh, seq[0], layout, blocks(c[idx]))
            b = ConvPReLU(mesh, seq[1], a.conv.out_layout)
            self.pyramid.append((a, b))
            layout = b.conv.out_layout
        self.dec4 = _Decoder(
            mesh, model.decoder4, in_layout=blocks(c[3], c[3], 1), out_layout=blocks(2, 2, c[2], start=0)
        )
        self.dec3 = _Decoder(
            mesh, model.decoder3, in_layout=blocks(c[2], c[2], c[2], 2, 2), out_layout=blocks(2, 2, c[1])
        )
        self.dec2 = _Decoder(
            mesh, model.decoder2, in_layout=blocks(c[1], c[1], c[1], 2, 2), out_layout=blocks(2, 2, c[0])
        )
        n = self.num_flows
        # MultiFlowDecoder output (8n channels): flow0 (2n) | flow1 (2n) | mask (n) | img_res (3n).
        # Device blocks: flow0_k and flow1_k (2 each), mask_k repeated over 3 channels, img_res_k (3).
        mf_layout = (
            tuple(tuple(range(2 * k, 2 * k + 2)) for k in range(n))
            + tuple(tuple(range(2 * n + 2 * k, 2 * n + 2 * k + 2)) for k in range(n))
            + tuple((4 * n + k,) * 3 for k in range(n))
            + tuple(tuple(range(5 * n + 3 * k, 5 * n + 3 * k + 3)) for k in range(n))
        )
        # The transposed conv writes its 8n channels compactly (one block at full resolution, not 4n blocks:
        # 12x less conv work); a placement matmul then spreads them into mf_layout.
        self.dec1 = _Decoder(mesh, model.decoder1, in_layout=blocks(c[0], c[0], c[0], 2, 2), out_layout=blocks(8 * n))
        self.mf_relayout = Relayout(mesh, blocks(8 * n), mf_layout)
        self.lookup_layout = concat_layouts(
            lookup_layout(self.levels, self.radius), lookup_layout(self.levels, self.radius)
        )
        self.update4 = _Update(mesh, model.update4, self.lookup_layout, c[2])
        self.update3 = _Update(mesh, model.update3, self.lookup_layout, c[1])
        self.update2 = _Update(mesh, model.update2, self.lookup_layout, c[0])
        comb = model.comb_block
        # comb1 reads the n warped images packed into one block (3n channels) instead of n padded blocks.
        warps_layout = tuple(tuple(range(3 * k, 3 * k + 3)) for k in range(n))
        self.comb_relayout = Relayout(mesh, warps_layout, blocks(3 * n))
        self.comb1 = ConvPReLU(mesh, comb, blocks(3 * n))
        self.comb2 = Conv(mesh, comb[2], in_layout=self.comb1.conv.out_layout)
        self.warp = Warper(mesh)
        self._lookups = {}
        self._embt = {}

    def _embt_block(self, b, h, w, value):
        key = (b, h, w, value)
        if key not in self._embt:
            t = torch.zeros(1, 1, b * h * w, TILE)
            t[..., 0] = value
            self._embt[key] = _rep(self.mesh, t)
        return Act(self._embt[key], b, h, w, blocks(1))

    def __call__(self, img0, img1, embt):
        """(N, 3, H, W) frames in [0, 1] -> (N, 3, H, W) fp32 interpolated frames at time ``embt``."""
        embt = float(embt.reshape(-1)[0])
        chips = num_chips(self.mesh)
        out = []
        step = self.pairs_per_chip * chips
        for start in range(0, len(img0), step):
            out.append(self._run(img0[start : start + step], img1[start : start + step], embt, chips))
        return torch.cat(out)

    def _lookup(self, h, w, n):
        key = (h, w)
        if key not in self._lookups:
            self._lookups[key] = (
                CorrLookup(self.mesh, h, w, levels=self.levels, radius=self.radius, dim=self.feat_dim),
                CorrLookup(self.mesh, h, w, levels=self.levels, radius=self.radius, dim=self.feat_dim),
            )
        return self._lookups[key]

    def _corr(self, lookups, flow0: Act, flow1: Act, embt, downsample):
        """AMT _corr_scale_lookup: flows downsampled to 1/8, coordinates scaled from t to 0 / 1."""
        if downsample != 1:
            flow0 = resize_down(flow0, downsample)
            flow1 = resize_down(flow1, downsample)
            flow0 = flow0.like(ttnn.multiply(flow0.t, 1.0 / downsample))
            flow1 = flow1.like(ttnn.multiply(flow1.t, 1.0 / downsample))
        fwd, bwd = lookups
        coords0 = fwd.coords0_device()
        f1 = ttnn.typecast(flow1.t, ttnn.float32)
        f0 = ttnn.typecast(flow0.t, ttnn.float32)
        corr0 = fwd(ttnn.add(coords0, ttnn.multiply(f1, 1.0 / embt)))
        corr1 = bwd(ttnn.add(coords0, ttnn.multiply(f0, 1.0 / (1.0 - embt))))
        corr = Act(ttnn.concat([corr0, corr1], dim=-1), flow0.b, flow0.h, flow0.w, self.lookup_layout)
        return corr, cat(flow0, flow1)

    def _host_warp(self, images, grid, n):
        """``flow_utils.warp`` of the (padded) host frames on a device sampling grid, exact on the host.

        ``grid`` is the batch-sharded (n, H, W, 2) normalized grid from ``Warper.grid``, clamped to the
        image, so zeros padding there equals the reference's border padding. Returns the warped frames
        as a batch-sharded (1, 1, n*H*W, TILE) fp32 tile tensor, channels 0-2 real.
        """
        g = ttnn.to_torch(grid, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        warped = torch.nn.functional.grid_sample(images, g, mode="bilinear", padding_mode="border", align_corners=True)
        # Upload the 3 real channels and pad to a tile on the device: 10x less PCIe traffic than padding first.
        out = upload_nhwc(self.mesh, warped, dtype=ttnn.float32)
        t = ttnn.pad(out.t, [(0, 0), (0, 0), (0, 0), (0, TILE - out.c)], 0.0)
        return ttnn.to_layout(t, ttnn.TILE_LAYOUT)

    def _run(self, img0, img1, embt, chips):
        total = len(img0)
        n = -(-total // chips)
        pad = n * chips - total
        if pad:
            img0 = torch.cat([img0, img0[-1:].expand(pad, -1, -1, -1)])
            img1 = torch.cat([img1, img1[-1:].expand(pad, -1, -1, -1)])
        img0, img1 = img0.float(), img1.float()
        mean = torch.cat([img0, img1], 2).mean(dim=(1, 2, 3), keepdim=True)
        # Per chip: its n img0 then its n img1, mean-subtracted, for the encoders.
        centred = torch.cat(
            [
                torch.cat([img0[k * n : (k + 1) * n], img1[k * n : (k + 1) * n]])
                - torch.cat([mean[k * n : (k + 1) * n]] * 2)
                for k in range(chips)
            ]
        )
        x = upload_nhwc(self.mesh, centred)
        H, W = x.h, x.w
        rows = lambda a: Act(
            ttnn.slice(a.t, [0, 0, 0, 0], [1, 1, n * a.h * a.w, a.c]), n, a.h, a.w, a.layout
        )  # noqa: E731
        rows1 = lambda a: Act(
            ttnn.slice(a.t, [0, 0, n * a.h * a.w, 0], [1, 1, 2 * n * a.h * a.w, a.c]), n, a.h, a.w, a.layout
        )  # noqa: E731

        fmap = self.feat(x)
        lookups = self._lookup(fmap.h, fmap.w, n)
        lookups[0].build(rows(fmap), rows1(fmap))
        lookups[1].build(rows1(fmap), rows(fmap))
        feats = []
        y = x
        for a, b in self.pyramid:
            y = b(a(y))
            feats.append(y)
        f0 = [rows(f) for f in feats]
        f1 = [rows1(f) for f in feats]

        # 4th decoder (1/16 -> 1/8)
        e = self._embt_block(n, f0[3].h, f0[3].w, embt)
        flow0, flow1, ft = split(self.dec4(cat(f0[3], f1[3], e)), [1, 1, 1])
        corr, flow = self._corr(lookups, flow0, flow1, embt, 1)
        d_ft, d_flow = self.update4(ft, flow, corr)
        d0, d1 = split(d_flow, [1, 1])
        flow0, flow1, ft = (
            flow0.like(ttnn.add(flow0.t, d0.t)),
            flow1.like(ttnn.add(flow1.t, d1.t)),
            ft.like(ttnn.add(ft.t, d_ft.t)),
        )

        # 3rd and 2nd decoders (x2 each), update at 1/8
        for dec, update, scale in ((self.dec3, self.update3, 2), (self.dec2, self.update2, 4)):
            level = 3 if scale == 2 else 2
            w0, w1 = self.warp(f0[level - 1], flow0), self.warp(f1[level - 1], flow1)
            o0, o1, ft = split(dec(cat(ft, w0, w1, flow0, flow1)), [1, 1, 1])
            up0, up1 = resize_up(flow0, 2), resize_up(flow1, 2)
            flow0 = o0.like(ttnn.add(o0.t, ttnn.multiply(up0.t, 2.0)))
            flow1 = o1.like(ttnn.add(o1.t, ttnn.multiply(up1.t, 2.0)))
            corr, flow = self._corr(lookups, flow0, flow1, embt, scale)
            d_ft, d_flow = update(ft, flow, corr)
            d0, d1 = split(d_flow, [1, 1])
            flow0, flow1, ft = (
                flow0.like(ttnn.add(flow0.t, d0.t)),
                flow1.like(ttnn.add(flow1.t, d1.t)),
                ft.like(ttnn.add(ft.t, d_ft.t)),
            )
        lookups[0].release()
        lookups[1].release()

        # 1st decoder: multi-flow at full resolution
        w0, w1 = self.warp(f0[0], flow0), self.warp(f1[0], flow1)
        out = self.mf_relayout(self.dec1(cat(ft, w0, w1, flow0, flow1)))
        nf = self.num_flows
        parts = split(out, [1] * (4 * nf))
        base0 = resize_up(flow0, 2)
        base1 = resize_up(flow1, 2)
        base0 = ttnn.multiply(ttnn.typecast(base0.t, ttnn.float32), 2.0)
        base1 = ttnn.multiply(ttnn.typecast(base1.t, ttnn.float32), 2.0)
        warps = []
        for k in range(nf):
            fl0 = parts[k].like(ttnn.add(ttnn.typecast(parts[k].t, ttnn.float32), base0))
            fl1 = parts[nf + k].like(ttnn.add(ttnn.typecast(parts[nf + k].t, ttnn.float32), base1))
            a = self._host_warp(img0, self.warp.grid(fl0), n)
            b = self._host_warp(img1, self.warp.grid(fl1), n)
            mask = ttnn.typecast(ttnn.sigmoid(parts[2 * nf + k].t), ttnn.float32)
            res = ttnn.typecast(parts[3 * nf + k].t, ttnn.float32)
            # mask * a + (1 - mask) * b + res (+ mean, cancelled by warping the original frames)
            warps.append(ttnn.add(ttnn.add(b, ttnn.multiply(mask, ttnn.subtract(a, b))), res))
        mean_warp = warps[0]
        for w_ in warps[1:]:
            mean_warp = ttnn.add(mean_warp, w_)
        mean_warp = ttnn.multiply(mean_warp, 1.0 / nf)
        comb_in = Act(
            ttnn.typecast(ttnn.concat(warps, dim=-1), ttnn.bfloat16),
            n,
            H,
            W,
            tuple(tuple(range(3 * k, 3 * k + 3)) for k in range(nf)),
        )
        comb = self.comb2(self.comb1(self.comb_relayout(comb_in)))
        pred = ttnn.clamp(ttnn.add(mean_warp, ttnn.typecast(comb.t, ttnn.float32)), 0.0, 1.0)
        # Keep only the 3 image channels before downloading (a tile row carries 32).
        pred = ttnn.slice(ttnn.to_layout(pred, ttnn.ROW_MAJOR_LAYOUT), [0, 0, 0, 0], [1, 1, n * H * W, 3])
        pred = ttnn.to_torch(pred, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        pred = pred.reshape(chips * n, H, W, 3).permute(0, 3, 1, 2)
        return pred[:total]
