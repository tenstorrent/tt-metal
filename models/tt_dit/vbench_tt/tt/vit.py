# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A pre-norm transformer encoder shared by the ViT ports (DINO, CLIP image and text towers).

Each layer computes ``x += attn(ln1(x)); x += mlp(ln2(x))``, as DINO's ``Block`` and CLIP's
``ResidualAttentionBlock`` do. The sequence is padded to a whole tile on the host; padded keys get an
additive -1e9 mask so they never receive attention, and padded rows are dropped by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn

from .common import compute_config, linear_weight, replicate


@dataclass
class LayerWeights:
    """One encoder layer's torch weights, in nn.Linear (out, in) layout."""

    ln1_w: torch.Tensor
    ln1_b: torch.Tensor
    qkv_w: torch.Tensor  # (3D, D): q, k, v stacked, as DINO qkv / nn.MultiheadAttention in_proj
    qkv_b: torch.Tensor
    proj_w: torch.Tensor
    proj_b: torch.Tensor
    ln2_w: torch.Tensor
    ln2_b: torch.Tensor
    fc1_w: torch.Tensor
    fc1_b: torch.Tensor
    fc2_w: torch.Tensor
    fc2_b: torch.Tensor

    @classmethod
    def from_dino(cls, block):
        return cls(
            block.norm1.weight, block.norm1.bias,
            block.attn.qkv.weight, block.attn.qkv.bias,
            block.attn.proj.weight, block.attn.proj.bias,
            block.norm2.weight, block.norm2.bias,
            block.mlp.fc1.weight, block.mlp.fc1.bias,
            block.mlp.fc2.weight, block.mlp.fc2.bias,
        )  # fmt: skip

    @classmethod
    def from_clip(cls, block):
        """OpenAI CLIP / open_clip ResidualAttentionBlock (nn.MultiheadAttention, c_fc / c_proj MLP)."""
        return cls(
            block.ln_1.weight, block.ln_1.bias,
            block.attn.in_proj_weight, block.attn.in_proj_bias,
            block.attn.out_proj.weight, block.attn.out_proj.bias,
            block.ln_2.weight, block.ln_2.bias,
            block.mlp.c_fc.weight, block.mlp.c_fc.bias,
            block.mlp.c_proj.weight, block.mlp.c_proj.bias,
        )  # fmt: skip


def key_mask(seq_len, padded_len, *, causal=False):
    """Additive (1, 1, S, S) mask: -1e9 on padded keys (and future keys if ``causal``)."""
    mask = torch.zeros(padded_len, padded_len)
    mask[:, seq_len:] = -1e9
    if causal:
        mask = mask + torch.triu(torch.full((padded_len, padded_len), -1e9), diagonal=1)
    return mask.clamp(min=-1e9)[None, None]


class TTEncoder:
    """Stack of pre-norm transformer layers on a mesh, weights replicated on every chip."""

    def __init__(self, mesh, layers, *, num_heads, eps, activation, fp32_residual=True):
        """``fp32_residual`` keeps the residual stream, attention scores / softmax and the MLP activation
        in fp32, with every matmul input in bf16, as torch bf16 autocast does.

        Measured on device: ttnn's fused softmax is ~0.15% off with rows summing to ~0.9996, and GELU on
        bf16 input is biased by ~+1e-4. Both are systematic, so over 12-14 layers they move a score in one
        direction (MUSIQ: +0.1 MOS per frame). The fp32 explicit softmax and fp32 activation are exact to
        ~1e-7 and cost little at these sizes.
        """
        if activation not in ("gelu", "quick_gelu"):
            raise ValueError(f"Unsupported activation {activation}")
        self.mesh = mesh
        self.num_heads = num_heads
        self.eps = eps
        self.activation = activation
        self.fp32_residual = fp32_residual
        self.compute = compute_config(mesh)
        self.layers = [self._upload(layer) for layer in layers]
        self.dim = layers[0].qkv_w.shape[1]
        self.head_dim = self.dim // num_heads
        self._masks = {}

    def _upload(self, w):
        m = self.mesh
        ln = lambda t: replicate(m, t.detach().float().reshape(1, -1))  # noqa: E731
        return {
            "ln1_w": ln(w.ln1_w), "ln1_b": ln(w.ln1_b),
            "qkv": linear_weight(m, w.qkv_w, w.qkv_b),
            "proj": linear_weight(m, w.proj_w, w.proj_b),
            "ln2_w": ln(w.ln2_w), "ln2_b": ln(w.ln2_b),
            "fc1": linear_weight(m, w.fc1_w, w.fc1_b),
            "fc2": linear_weight(m, w.fc2_w, w.fc2_b),
        }  # fmt: skip

    def mask(self, seq_len, padded_len, causal=False):
        key = (seq_len, padded_len, causal)
        if key not in self._masks:
            self._masks[key] = replicate(self.mesh, key_mask(seq_len, padded_len, causal=causal))
        return self._masks[key]

    def _linear(self, x, wb, activation=None):
        w, b = wb
        return ttnn.linear(x, w, bias=b, compute_kernel_config=self.compute, activation=activation)

    def _attention(self, x, mask):
        qkv = self._linear(x, self.layers_cur["qkv"])
        q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(
            qkv, num_heads=self.num_heads, transpose_key=True
        )
        ttnn.deallocate(qkv)
        q = ttnn.multiply(q, self.head_dim**-0.5)
        score_dtype = ttnn.float32 if self.fp32_residual else ttnn.bfloat16
        scores = ttnn.matmul(q, k, compute_kernel_config=self.compute, dtype=score_dtype)
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        scores = ttnn.add(scores, mask)
        if self.fp32_residual:
            e = ttnn.exp(ttnn.subtract(scores, ttnn.max(scores, dim=-1, keepdim=True)))
            ttnn.deallocate(scores)
            probs = ttnn.multiply(e, ttnn.reciprocal(ttnn.sum(e, dim=-1, keepdim=True)))
            ttnn.deallocate(e)
            probs32 = probs
            probs = ttnn.typecast(probs32, ttnn.bfloat16)
            ttnn.deallocate(probs32)
        else:
            probs = ttnn.softmax(scores, dim=-1, numeric_stable=True, compute_kernel_config=self.compute)
            ttnn.deallocate(scores)
        out = ttnn.matmul(probs, v, compute_kernel_config=self.compute)
        ttnn.deallocate(probs)
        ttnn.deallocate(v)
        out = ttnn.transformer.concatenate_heads(out)
        return self._linear(out, self.layers_cur["proj"])

    def _mlp(self, x):
        w, b = self.layers_cur["fc1"]
        dtype = ttnn.float32 if self.fp32_residual else ttnn.bfloat16
        h = ttnn.linear(x, w, bias=b, compute_kernel_config=self.compute, dtype=dtype)
        if self.activation == "gelu":
            h = ttnn.gelu(h, fast_and_approximate_mode=False)
        else:  # quick_gelu: x * sigmoid(1.702 x)
            h = ttnn.multiply(h, ttnn.sigmoid(ttnn.multiply(h, 1.702)))
        if h.dtype != ttnn.bfloat16:
            h = ttnn.typecast(h, ttnn.bfloat16)
        out = self._linear(h, self.layers_cur["fc2"])
        ttnn.deallocate(h)
        return out

    def _ln(self, x, w, b):
        out = ttnn.layer_norm(x, weight=w, bias=b, epsilon=self.eps, compute_kernel_config=self.compute)
        return ttnn.typecast(out, ttnn.bfloat16) if out.dtype != ttnn.bfloat16 else out

    def __call__(self, x, mask):
        """x: (B, S_padded, D) bf16 tile tensor on the mesh. Returns the same shape (fp32 if
        ``fp32_residual``)."""
        if self.fp32_residual:
            x = ttnn.typecast(x, ttnn.float32)
        for layer in self.layers:
            self.layers_cur = layer
            h = self._ln(x, layer["ln1_w"], layer["ln1_b"])
            a = self._attention(h, mask)
            ttnn.deallocate(h)
            x = self._residual(x, a)
            h = self._ln(x, layer["ln2_w"], layer["ln2_b"])
            m = self._mlp(h)
            ttnn.deallocate(h)
            x = self._residual(x, m)
        return x

    def _residual(self, x, y):
        if self.fp32_residual:
            y32 = ttnn.typecast(y, ttnn.float32)
            ttnn.deallocate(y)
            y = y32
        out = ttnn.add(x, y)
        ttnn.deallocate(y)
        return out
