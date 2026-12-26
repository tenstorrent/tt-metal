# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MUSIQ (pyiqa, SPAQ weights) as VBench's imaging_quality runs it, on a mesh.

The host runs pyiqa's own preprocessing (``(x - 0.5) * 2`` and ``get_multiscale_patches``): it is
geometry, about 5% of the CPU time, and keeps the patch / position bookkeeping identical. The device
runs, for every 32x32 patch, the ResNet stem (weight-standardized convs, GroupNorm, ReLU, TF "same"
max-pool, one bottleneck) and the 16384 -> 384 embedding, then the 14-layer transformer over each
frame's tokens. The final LayerNorm and the 384 -> 1 head run on the host in fp32 over the class token.

The head regresses one number from the class token, so systematic drift shows up directly as a score
offset: the stem keeps fp32 activations and the transformer an fp32 residual stream and softmax
(matmul inputs stay bf16, as under torch bf16 autocast).

Each frame's tokens sit in a tile-aligned slot sequence: slot 0 is the class token (its patch is all
zeros and its stem output is replaced), slots 1..N are the patches, the rest are padding. Padded
patches (pyiqa mask 0) and padding slots are masked as keys, so the class token never attends to them,
as with pyiqa's mask.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import ttnn

from .common import compute_config, num_chips, round_up
from .conv import Act, Conv
from .vit import LayerWeights, TTEncoder


def _std_weight(conv):
    """pyiqa StdConv's standardized weight (computed per forward there; fixed here)."""
    w = conv.weight.detach().float()
    w = w - w.mean((1, 2, 3), keepdim=True)
    return w / (w.std((1, 2, 3), keepdim=True) + 1e-5)


def _same_pad(size, kernel, stride):
    """pyiqa exact_padding_2d(mode='same') for one dimension: (before, after)."""
    out = -(-size // stride)
    total = max((out - 1) * stride + kernel - size, 0)
    return total // 2, total - total // 2


class _GroupNorm:
    """nn.GroupNorm on a flattened NHWC Act: per-image channel moments in fp32, averaged per group."""

    def __init__(self, mesh, gn):
        c, g = gn.num_channels, gn.num_groups
        avg = torch.zeros(c, c)
        per = c // g
        for k in range(g):
            avg[k * per : (k + 1) * per, k * per : (k + 1) * per] = 1.0 / per
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self.avg = ttnn.from_torch(avg, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
        self.w = ttnn.from_torch(
            gn.weight.detach().float().reshape(1, 1, -1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=rep,
        )
        self.b = ttnn.from_torch(
            gn.bias.detach().float().reshape(1, 1, -1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=rep,
        )
        self.eps = gn.eps
        self.compute = compute_config(mesh)

    def __call__(self, x: Act, *, relu=False, dtype=ttnn.bfloat16) -> Act:
        t = ttnn.reshape(x.t, (x.b, x.h * x.w, x.c))
        t = ttnn.typecast(t, ttnn.float32) if t.dtype != ttnn.float32 else t
        mean = ttnn.matmul(ttnn.mean(t, dim=1, keepdim=True), self.avg, compute_kernel_config=self.compute)
        sq = ttnn.matmul(
            ttnn.mean(ttnn.multiply(t, t), dim=1, keepdim=True), self.avg, compute_kernel_config=self.compute
        )
        var = ttnn.subtract(sq, ttnn.multiply(mean, mean))
        scale = ttnn.multiply(ttnn.rsqrt(ttnn.add(var, self.eps)), self.w)
        y = ttnn.add(ttnn.multiply(ttnn.subtract(t, mean), scale), self.b)
        ttnn.deallocate(t)
        if relu:
            y = ttnn.relu(y)
        if dtype != ttnn.float32:
            y = ttnn.typecast(y, dtype)
        return x.like(ttnn.reshape(y, (1, 1, x.b * x.h * x.w, x.c)))


class _Stem:
    """conv_root + gn_root + ReLU + same-padded 3x3/2 max-pool + Bottleneck block1.

    Its convs run on many small patches; ttnn's own DRAM slicing is as fast for them in steady state and
    cheaper on the first call than calibrating (``Conv(calibrate=False)``).
    """

    def __init__(self, mesh, model, patch, *, dtype=ttnn.bfloat16):
        self.mesh = mesh
        self.dtype = dtype
        k, s = model.conv_root.kernel_size[0], model.conv_root.stride[0]
        pt, pb = _same_pad(patch, k, s)
        self.root = Conv(mesh, weight=_std_weight(model.conv_root), stride=s, padding=(pt, pb, pt, pb), calibrate=False)
        self.gn_root = _GroupNorm(mesh, model.gn_root)
        self.pool_in = patch // s
        self.pool_pad = _same_pad(self.pool_in, 3, 2)
        b = model.block1
        pad = lambda conv, size: _same_pad(size, conv.kernel_size[0], conv.stride[0])  # noqa: E731
        size = -(-self.pool_in // 2)
        self.c1 = Conv(
            mesh, weight=_std_weight(b.conv1), stride=b.conv1.stride, padding=pad(b.conv1, size) * 2, calibrate=False
        )
        self.gn1 = _GroupNorm(mesh, b.gn1)
        self.c2 = Conv(
            mesh, weight=_std_weight(b.conv2), stride=b.conv2.stride, padding=pad(b.conv2, size) * 2, calibrate=False
        )
        self.gn2 = _GroupNorm(mesh, b.gn2)
        self.c3 = Conv(
            mesh, weight=_std_weight(b.conv3), stride=b.conv3.stride, padding=pad(b.conv3, size) * 2, calibrate=False
        )
        self.gn3 = _GroupNorm(mesh, b.gn3)
        self.proj = None
        if b.needs_projection:
            self.proj = Conv(
                mesh, weight=_std_weight(b.conv_proj), stride=b.conv_proj.stride,
                padding=pad(b.conv_proj, size) * 2, calibrate=False,
            )  # fmt: skip
            self.gn_proj = _GroupNorm(mesh, b.gn_proj)

    def __call__(self, x: Act) -> Act:
        dt = self.dtype
        x = self.gn_root(self.root(x, dtype=dt), relu=True, dtype=dt)
        # pyiqa pads (0 before, 1 after) with zeros, then max-pools 3x3/2. Values are >= 0 after the
        # ReLU, so zero padding equals ignoring the padded cells.
        t = x.t if x.t.dtype == ttnn.bfloat16 else ttnn.typecast(x.t, ttnn.bfloat16)  # max_pool2d is bf16-only
        t = ttnn.reshape(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT), (x.b, x.h, x.w, x.c))
        before, after = self.pool_pad
        t = ttnn.pad(t, [(0, 0), (before, after), (before, after), (0, 0)], 0.0)
        hp, wp = x.h + before + after, x.w + before + after
        t = ttnn.reshape(t, (1, 1, x.b * hp * wp, x.c))
        t = ttnn.max_pool2d(
            t,
            batch_size=x.b,
            input_h=hp,
            input_w=wp,
            channels=x.c,
            kernel_size=[3, 3],
            stride=[2, 2],
            padding=[0, 0],
            dilation=[1, 1],
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        oh, ow = (hp - 3) // 2 + 1, (wp - 3) // 2 + 1
        x = Act(ttnn.to_layout(ttnn.reshape(t, (1, 1, x.b * oh * ow, x.c)), ttnn.TILE_LAYOUT), x.b, oh, ow)
        identity = self.gn_proj(self.proj(x, dtype=dt), dtype=dt) if self.proj is not None else x
        y = self.gn1(self.c1(x, dtype=dt), relu=True, dtype=dt)
        y = self.gn2(self.c2(y, dtype=dt), relu=True, dtype=dt)
        y = self.gn3(self.c3(y, dtype=dt), dtype=dt)
        out = ttnn.relu(ttnn.add(y.t, identity.t))
        return y.like(ttnn.typecast(out, ttnn.bfloat16) if out.dtype != ttnn.bfloat16 else out)


class TTMusiq:
    """pyiqa MUSIQ forward (eval preprocessing, return_mos) for a batch of frames, one score each."""

    def __init__(self, mesh, model, *, frames_per_chip=4):
        self.mesh = mesh
        self.model = model
        self.frames_per_chip = frames_per_chip
        self.patch = model.patch_size
        self.compute = compute_config(mesh)
        # fp32 stem activations (bf16 weights): the 384 -> 1 head turns small systematic drift in the
        # patch features into a score offset; fp32 here halves it at no measurable cost.
        self.stem = _Stem(mesh, model, self.patch, dtype=ttnn.float32)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        emb = model.embedding
        self.emb_w = ttnn.from_torch(
            emb.weight.detach().float().T.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=rep,
        )
        self.emb_b = ttnn.from_torch(
            emb.bias.detach().float().reshape(1, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=rep,
        )
        enc = model.transformer_encoder
        layers = []
        for blk in enc.transformer.values():
            a = blk.attention
            layers.append(
                LayerWeights(
                    blk.norm1.weight, blk.norm1.bias,
                    torch.cat([a.query.weight, a.key.weight, a.value.weight]), torch.cat([a.query.bias, a.key.bias, a.value.bias]),
                    a.out.weight, a.out.bias,
                    blk.norm2.weight, blk.norm2.bias,
                    blk.mlp.fc1.weight, blk.mlp.fc1.bias,
                    blk.mlp.fc2.weight, blk.mlp.fc2.bias,
                )  # fmt: skip
            )
        first = next(iter(enc.transformer.values()))
        self.encoder = TTEncoder(
            mesh, layers, num_heads=first.attention.num_heads, eps=first.norm1.eps, activation="gelu"
        )
        self._geometry = {}

    def _prepare(self, frames):
        """pyiqa's eval preprocessing -> per-frame patches (F, N, 3, p, p) and the token geometry."""
        from pyiqa.data.multiscale_trans_util import get_multiscale_patches

        x = get_multiscale_patches((frames.float() - 0.5) * 2, **self.model.data_preprocess_opts)
        spatial, scale, mask = x[:, :, -3], x[:, :, -2], x[:, :, -1]
        if not (torch.equal(spatial, spatial[:1].expand_as(spatial)) and torch.equal(mask, mask[:1].expand_as(mask))):
            raise ValueError("MUSIQ frames of one clip must share their patch geometry")
        patches = x[:, :, :-3].reshape(x.shape[0], x.shape[1], 3, self.patch, self.patch)
        return patches, (spatial[0], scale[0], mask[0].bool())

    def _token_tables(self, geometry, n):
        """Per-slot bias (class token / position + scale embeddings), keep mask and attention mask."""
        spatial, scale, mask = geometry
        key = (n, tuple(spatial.tolist()), tuple(scale.tolist()), tuple(mask.tolist()))
        if key not in self._geometry:
            enc = self.model.transformer_encoder
            slots = round_up(n + 1)
            bias = torch.zeros(slots, enc.cls.shape[-1])
            bias[0] = enc.cls.detach()[0, 0]
            bias[1 : n + 1] = enc.posembed_input.position_emb.detach()[0][spatial.long()]
            if enc.use_scale_emb:
                bias[1 : n + 1] += enc.scaleembed_input.scale_emb.detach()[scale.long()]
            keep = torch.zeros(slots, 1)
            keep[1 : n + 1] = 1.0
            valid = torch.zeros(slots, dtype=torch.bool)
            valid[0] = True
            valid[1 : n + 1] = mask
            attn = torch.zeros(slots, slots)
            attn[:, ~valid] = -1e9
            rep = ttnn.ReplicateTensorToMesh(self.mesh)
            up = lambda t, dt: ttnn.from_torch(
                t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=rep
            )  # noqa: E731
            self._geometry[key] = (
                slots,
                up(bias[None], ttnn.float32),
                up(keep[None], ttnn.float32),
                up(attn[None, None], ttnn.bfloat16),
            )
        return self._geometry[key]

    def __call__(self, frames):
        """(T, 3, H, W) frames in [0, 1] -> (T,) MUSIQ scores (pyiqa's MOS)."""
        from pyiqa.archs.arch_util import dist_to_mos

        patches, geometry = self._prepare(frames)
        n_tok = patches.shape[1]
        slots, bias, keep, attn = self._token_tables(geometry, n_tok)
        chips = num_chips(self.mesh)
        step = self.frames_per_chip * chips
        cls = []
        for start in range(0, len(patches), step):
            chunk = patches[start : start + step]
            real = len(chunk)
            per_chip = -(-real // chips)
            if per_chip * chips != real:
                chunk = torch.cat([chunk, chunk[-1:].expand(per_chip * chips - real, *chunk.shape[1:])])
            # slot 0 (class token) and padding slots get zero patches
            slotted = torch.zeros(len(chunk), slots, 3, self.patch, self.patch)
            slotted[:, 1 : n_tok + 1] = chunk
            p = self.patch
            x = slotted.reshape(chips, per_chip * slots, 3, p, p).permute(0, 1, 3, 4, 2).reshape(chips, 1, -1, 3)
            t = ttnn.from_torch(
                x.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0), memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )  # fmt: skip
            feat = self.stem(Act(t, per_chip * slots, p, p))
            tokens = ttnn.reshape(feat.t, (1, 1, per_chip * slots, feat.h * feat.w * feat.c))
            tokens = ttnn.linear(
                tokens, self.emb_w, bias=self.emb_b, compute_kernel_config=self.compute, dtype=ttnn.float32
            )
            tokens = ttnn.reshape(tokens, (per_chip, slots, tokens.shape[-1]))
            tokens = ttnn.add(ttnn.multiply(tokens, keep), bias)
            out = self.encoder(tokens, attn)
            c = ttnn.slice(out, [0, 0, 0], [per_chip, 1, out.shape[-1]])
            cls.append(ttnn.to_torch(c, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()[:real, 0])
        hidden = torch.cat(cls)
        with torch.no_grad():
            enc = self.model.transformer_encoder
            ln = enc.encoder_norm
            hidden = F.layer_norm(hidden, ln.normalized_shape, ln.weight.float(), ln.bias.float(), ln.eps)
            q = self.model.head(hidden)
            return dist_to_mos(q).reshape(-1)
