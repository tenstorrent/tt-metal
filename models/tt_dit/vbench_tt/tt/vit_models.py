# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DINO ViT-B/16 (subject_consistency), CLIP image / text towers (ViT-B/32 for background_consistency
and the CLIP score, ViT-L/14 for aesthetic_quality) and ViCLIP's video tower (overall_consistency) on a
mesh.

The patch embedding is a stride-equals-kernel convolution, so the host cuts each frame into flattened
patches and the device applies it as one matmul. Row 0 of the token matrix is left zero for the class
token; a per-position bias (class embedding or conv bias, plus the positional embedding) is added on
the device. The tower's final LayerNorm (and CLIP's projection) runs on the host in fp32 over the
class token only, which is a few kFLOPs per frame.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import ttnn

from .common import compute_config, gather_batch, linear_weight, num_chips, pad_batch, replicate, round_up, shard_batch
from .vit import LayerWeights, TTEncoder


def patchify(images, patch):
    """(B, C, H, W) -> (B, N, C*patch*patch) in conv weight order (c, kh, kw); drops a partial edge."""
    b, c, h, w = images.shape
    gh, gw = h // patch, w // patch
    x = images[:, :, : gh * patch, : gw * patch].reshape(b, c, gh, patch, gw, patch)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, c * patch * patch), (gh, gw)


class _PatchTower:
    """Shared ViT image path: host patchify -> device patch matmul + token bias -> encoder -> CLS."""

    def __init__(self, mesh, conv_weight, encoder, *, batch_per_chip):
        self.mesh = mesh
        self.encoder = encoder
        self.patch = conv_weight.shape[-1]
        self.dim = conv_weight.shape[0]
        self.patch_w, _ = linear_weight(mesh, conv_weight.reshape(self.dim, -1))
        self.compute = compute_config(mesh)
        self.batch_per_chip = batch_per_chip
        self._token_bias = {}

    def token_bias(self, grid):
        """(1, S_padded, D) added after the patch matmul; row 0 is the class token. Per subclass."""
        raise NotImplementedError

    def _bias(self, grid):
        if grid not in self._token_bias:
            bias = self.token_bias(grid).float()
            padded = round_up(bias.shape[1])
            bias = F.pad(bias, (0, 0, 0, padded - bias.shape[1]))
            self._token_bias[grid] = replicate(self.mesh, bias)
        return self._token_bias[grid]

    def cls_hidden(self, images):
        """(B, 3, H, W) preprocessed frames -> (B, D) last-layer class-token hidden state, fp32."""
        chips = num_chips(self.mesh)
        outs = []
        step = self.batch_per_chip * chips
        for start in range(0, len(images), step):
            chunk, n = pad_batch(images[start : start + step], chips)
            patches, grid = patchify(chunk.float(), self.patch)
            seq = patches.shape[1] + 1
            padded = round_up(seq)
            tokens = F.pad(patches, (0, 0, 1, padded - seq))  # row 0: class token slot
            bias = self._bias(grid)
            x = shard_batch(self.mesh, tokens)
            x = ttnn.add(ttnn.matmul(x, self.patch_w, compute_kernel_config=self.compute), bias)
            x = self.prepare(x)
            x = self.encoder(x, self.encoder.mask(seq, padded))
            cls = ttnn.slice(x, [0, 0, 0], [x.shape[0], 1, x.shape[2]])
            outs.append(gather_batch(self.mesh, cls, n)[:, 0])
            ttnn.deallocate(x)
        return torch.cat(outs)

    def prepare(self, x):
        return x


class TTDino(_PatchTower):
    """DINO ViT-B/16 as VBench's subject_consistency runs it: forward(x) -> final-norm CLS token."""

    def __init__(self, mesh, model, *, batch_per_chip=8):
        encoder = TTEncoder(
            mesh, [LayerWeights.from_dino(b) for b in model.blocks], num_heads=model.blocks[0].attn.num_heads,
            eps=model.norm.eps, activation="gelu",
        )  # fmt: skip
        super().__init__(mesh, model.patch_embed.proj.weight.detach(), encoder, batch_per_chip=batch_per_chip)
        self.model = model

    def token_bias(self, grid):
        gh, gw = grid
        # DINO's interpolate_pos_encoding(x, w, h) takes the image's H then W (it names them w, h).
        pos = self.model.interpolate_pos_encoding(
            torch.zeros(1, gh * gw + 1, self.dim), gh * self.patch, gw * self.patch
        )
        bias = pos.detach().clone()
        bias[:, 0] += self.model.cls_token.detach()[:, 0]
        bias[:, 1:] += self.model.patch_embed.proj.bias.detach()
        return bias

    def __call__(self, images):
        with torch.no_grad():
            return self.model.norm(self.cls_hidden(images))


class TTClipImage(_PatchTower):
    """OpenAI CLIP / open_clip ViT image tower: encode_image(x) -> (B, embed) features."""

    def __init__(self, mesh, visual, *, batch_per_chip=32):
        blocks = visual.transformer.resblocks
        encoder = TTEncoder(
            mesh, [LayerWeights.from_clip(b) for b in blocks], num_heads=blocks[0].attn.num_heads,
            eps=blocks[0].ln_1.eps, activation=_clip_activation(blocks[0]),
        )  # fmt: skip
        super().__init__(mesh, visual.conv1.weight.detach(), encoder, batch_per_chip=batch_per_chip)
        self.visual = visual
        self.ln_pre_w = replicate(mesh, visual.ln_pre.weight.detach().float().reshape(1, -1))
        self.ln_pre_b = replicate(mesh, visual.ln_pre.bias.detach().float().reshape(1, -1))
        self.ln_pre_eps = visual.ln_pre.eps

    def token_bias(self, grid):
        pos = self.visual.positional_embedding.detach().float()
        if pos.shape[0] != grid[0] * grid[1] + 1:
            raise ValueError(f"CLIP image tower expects {pos.shape[0] - 1} patches, got {grid}")
        bias = pos.clone()[None]
        bias[:, 0] += self.visual.class_embedding.detach().float()
        return bias

    def prepare(self, x):
        return ttnn.layer_norm(
            x, weight=self.ln_pre_w, bias=self.ln_pre_b, epsilon=self.ln_pre_eps, compute_kernel_config=self.compute
        )

    def __call__(self, images):
        with torch.no_grad():
            cls = self.cls_hidden(images)
            ln = self.visual.ln_post
            out = F.layer_norm(cls, ln.normalized_shape, ln.weight.float(), ln.bias.float(), ln.eps)
            return out @ self.visual.proj.float()


class TTClipText:
    """open_clip text tower: encode_text(tokens) -> (B, embed) features."""

    def __init__(self, mesh, model):
        blocks = model.transformer.resblocks
        self.mesh = mesh
        self.model = model
        self.encoder = TTEncoder(
            mesh, [LayerWeights.from_clip(b) for b in blocks], num_heads=blocks[0].attn.num_heads,
            eps=blocks[0].ln_1.eps, activation=_clip_activation(blocks[0]),
        )  # fmt: skip

    def __call__(self, tokens):
        with torch.no_grad():
            m = self.model
            chips = num_chips(self.mesh)
            x = (m.token_embedding(tokens) + m.positional_embedding).float()
            seq = x.shape[1]
            padded = round_up(seq)
            x, n = pad_batch(F.pad(x, (0, 0, 0, padded - seq)), chips)
            out = self.encoder(shard_batch(self.mesh, x), self.encoder.mask(seq, padded, causal=True))
            hidden = gather_batch(self.mesh, out, n)[:, :seq]
            ln = m.ln_final
            hidden = F.layer_norm(hidden, ln.normalized_shape, ln.weight.float(), ln.bias.float(), ln.eps)
            pooled = hidden[torch.arange(hidden.shape[0]), tokens.argmax(dim=-1)]
            return pooled @ m.text_projection.float()


class TTViClipVision:
    """ViCLIP's video tower (VBench overall_consistency): encode_vision(video, test=True) -> (B, embed).

    One ViT-L/14 over every frame's patches at once (joint space-time attention, 1 + T x 256 tokens).
    The token build up to and including ln_pre (patch embedding, class, spatial and temporal position
    embeddings) is ~1 GFLOP per clip, so it runs on the host in fp32, exactly as the torch model; the
    24-layer encoder runs on the device; ln_post and the projection of the class token run on the host.
    A clip is one sequence, so a 1-clip batch runs on one chip (the others get padding).
    """

    def __init__(self, mesh, vision):
        blocks = vision.transformer.resblocks
        self.mesh = mesh
        self.vision = vision
        self.encoder = TTEncoder(
            mesh, [LayerWeights.from_clip(b) for b in blocks], num_heads=blocks[0].attn.num_heads,
            eps=blocks[0].ln_1.eps, activation=_clip_activation(blocks[0]),
        )  # fmt: skip

    def tokens(self, video):
        """(B, T, 3, H, W) -> (B, 1 + N*T, D) tokens after ln_pre, as VisionTransformer.forward builds them."""
        from einops import rearrange

        v = self.vision
        x = v.conv1(video.permute(0, 2, 1, 3, 4).float())  # (B, D, T, gh, gw); temporal kernel 1
        b, d, t, gh, gw = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(b * t, gh * gw, d)
        cls = v.class_embedding.float() + torch.zeros(x.shape[0], 1, d)
        x = torch.cat([cls, x], dim=1) + v.positional_embedding.float()
        cls_tokens = x[:b, :1, :]
        x = rearrange(x[:, 1:], "(b t) n m -> (b n) t m", b=b, t=t)
        x = x + (v.temporal_positional_embedding.mean(1) if t == 1 else v.temporal_positional_embedding)
        x = rearrange(x, "(b n) t m -> b (n t) m", b=b, t=t)
        x = torch.cat((cls_tokens, x), dim=1)
        return F.layer_norm(x, v.ln_pre.normalized_shape, v.ln_pre.weight.float(), v.ln_pre.bias.float(), v.ln_pre.eps)

    def __call__(self, video):
        with torch.no_grad():
            v = self.vision
            chips = num_chips(self.mesh)
            x = self.tokens(video)
            seq = x.shape[1]
            padded = round_up(seq)
            x, n = pad_batch(F.pad(x, (0, 0, 0, padded - seq)), chips)
            out = self.encoder(shard_batch(self.mesh, x), self.encoder.mask(seq, padded))
            cls = ttnn.slice(out, [0, 0, 0], [out.shape[0], 1, out.shape[2]])
            hidden = gather_batch(self.mesh, cls, n)[:, 0]
            ttnn.deallocate(out)
            ln = v.ln_post
            hidden = F.layer_norm(hidden, ln.normalized_shape, ln.weight.float(), ln.bias.float(), ln.eps)
            return hidden @ v.proj.float()


def _clip_activation(block):
    act = type(block.mlp.gelu).__name__.lower()
    return "quick_gelu" if "quick" in act else "gelu"
