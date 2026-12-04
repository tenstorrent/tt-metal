# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Torch oracle of one Gated DeltaNet decode step on ONE chip's shard (TP=4), written from the official HF code
(transformers qwen4_moe: Qwen4MoeTextGatedDeltaNet.forward at seq_len 1 = causal_conv1d_update +
torch_recurrent_gated_delta_rule(use_qk_l2norm_in_kernel=True) + Qwen4MoeTextRMSNormGated(activation "sigmoid")).
No ttnn import: usable from any env.

Chip c owns k-heads 4c..4c+3 and v-heads 8c..8c+7 (v-head h uses k-head h // 2). Per chip:
  x        [B, 3088]  in_proj output row: q 512 | k 512 | v 1024 | z 1024 | a 8 | b 8
  conv     [B, 2048, 3] conv state of the q|k|v channels, oldest input first (HF keeps the last K-1 = 3 inputs)
  S        [B, 8, 128, 128] fp32 recurrent state (key dim, value dim)
  conv_w   [2048, 4], A_log [8], dt_bias [8], norm_w [128]
Returns (out [B, 1024], new conv [B, 2048, 3], new S, extras).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

NK, NV, D = 4, 8, 128  # per chip
QW, KW, VW, ZW = NK * D, NK * D, NV * D, NV * D
Q0, K0, V0, Z0 = 0, QW, QW + KW, QW + KW + VW
A0 = Z0 + ZW
B0 = A0 + NV
WIDTH = B0 + NV  # 3088
CONV_CH = QW + KW + VW  # 2048
EPS = 1e-6


def chip_slice(layer: dict, chip: int) -> dict:
    """The chip's GDN parameters from a layer's linear_attn.* fp32 tensors (keys as in the checkpoint, relative to
    linear_attn.): conv1d.weight [8192,1,4], A_log [32], dt_bias [32], norm.weight [128]."""
    w = layer["conv1d.weight"].reshape(-1, 4)
    q = w[512 * chip : 512 * chip + 512]
    k = w[2048 + 512 * chip : 2048 + 512 * chip + 512]
    v = w[4096 + 1024 * chip : 4096 + 1024 * chip + 1024]
    hs = slice(8 * chip, 8 * chip + 8)
    return dict(
        conv_w=torch.cat([q, k, v]).float(),
        A_log=layer["A_log"][hs].float(),
        dt_bias=layer["dt_bias"][hs].float(),
        norm_w=layer["norm.weight"].float(),
    )


def gdn_decode_ref(x, conv, S, conv_w, A_log, dt_bias, norm_w, dtype=torch.float32):
    """One decode step (see module doc). Arithmetic in `dtype` (fp32 = the HF fp32 path)."""
    B = x.shape[0]
    t = lambda a: a.to(dtype)
    x, conv, S, conv_w, A_log, dt_bias, norm_w = map(t, (x, conv, S, conv_w, A_log, dt_bias, norm_w))
    # causal_conv1d_update: window [3 states, x], depthwise conv k=4, silu; state <- last 3 inputs
    xin = x[:, :CONV_CH]
    win = torch.cat([conv, xin[:, :, None]], dim=-1)  # [B, 2048, 4]
    new_conv = win[:, :, 1:].clone()
    mixed = F.silu((win * conv_w[None]).sum(-1))  # [B, 2048]
    q = mixed[:, Q0 : Q0 + QW].reshape(B, NK, D)
    k = mixed[:, K0 : K0 + KW].reshape(B, NK, D)
    v = mixed[:, V0 : V0 + VW].reshape(B, NV, D)
    z = x[:, Z0 : Z0 + ZW].reshape(B, NV, D)
    a = x[:, A0 : A0 + NV]
    b = x[:, B0 : B0 + NV]
    beta = torch.sigmoid(b)
    g = -torch.exp(A_log) * F.softplus(a + dt_bias)
    # torch_recurrent_gated_delta_rule (T = 1)
    q = q.repeat_interleave(NV // NK, dim=1)
    k = k.repeat_interleave(NV // NK, dim=1)
    l2 = lambda u: u * torch.rsqrt((u * u).sum(-1, keepdim=True) + 1e-6)
    q = l2(q) / math.sqrt(D)
    k = l2(k)
    S = S * torch.exp(g)[..., None, None]
    kv_mem = (S * k[..., None]).sum(-2)
    delta = (v - kv_mem) * beta[..., None]
    S = S + k[..., None] * delta[..., None, :]
    o = (S * q[..., None]).sum(-2)  # [B, 8, 128]
    # Qwen4MoeTextRMSNormGated (fp32 path): o * rsqrt(mean(o^2) + eps) * w * sigmoid(z)
    on = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS) * norm_w * torch.sigmoid(z)
    return on.reshape(B, NV * D), new_conv, S, dict(o=o, g=g, beta=beta, q=q, k=k, v=v)
