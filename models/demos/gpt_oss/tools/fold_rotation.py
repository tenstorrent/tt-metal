# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fold a residual-stream Hadamard rotation into gpt-oss weights (QuaRot-style), for zero online cost.

Rotating the residual stream by an orthonormal block-diagonal H and folding H into every matrix that reads or
writes it leaves the model's function unchanged, but the expert weights are quantized *after* rotation. The
down_proj win (BFP4 blocks run along its output dim, which H mixes) is then free: no online rotation matmul.

RMSNorm(x H) = RMSNorm(x) H holds only for the plain normalisation, so each norm's gain g is folded forward into
the matrices that consume it and the gain is set to 1.

  reads the residual   (HF Linear [out, in]):  W <- W diag(g) H
  reads it ([in, out] expert tensor):          W <- H.T diag(g) W
  writes it            (HF Linear [out=H, in]): W <- H.T W,      bias <- bias H
  writes it ([in, out] expert tensor):         W <- W H,         bias <- bias H
  embedding [V, H] (writes):                   E <- E H
  lm_head  [V, H] (reads, after model.norm):   W <- W diag(g_final) H
"""

import torch


def hadamard_block(block):
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < block:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / block**0.5


def hadamard_rotation(dim, block):
    assert block & (block - 1) == 0 and dim % block == 0, (dim, block)
    return torch.block_diag(*([hadamard_block(block)] * (dim // block)))


def fold_rotation(sd, n_layers, hidden_size, block=32):
    """Rewrite an HF gpt-oss state dict in the rotated basis, in place. Returns the dict."""
    H = hadamard_rotation(hidden_size, block).float()

    def f(k):
        return sd[k].float()

    # embedding writes the residual
    sd["model.embed_tokens.weight"] = (f("model.embed_tokens.weight") @ H).to(sd["model.embed_tokens.weight"].dtype)

    for L in range(n_layers):
        p = f"model.layers.{L}."
        # readers: every gain must be folded before any norm is reset to 1
        g_in = f(p + "input_layernorm.weight")
        g_post = f(p + "post_attention_layernorm.weight")
        for r, g in (("self_attn.q_proj", g_in), ("self_attn.k_proj", g_in), ("self_attn.v_proj", g_in),
                     ("mlp.router", g_post)):
            k = p + r + ".weight"  # HF Linear [out, in]: W diag(g) H
            sd[k] = ((f(k) * g) @ H).to(sd[k].dtype)
        k = p + "mlp.experts.gate_up_proj"  # [E, in, out] -> H.T diag(g) W
        sd[k] = torch.einsum("ji,ejk->eik", H, f(k) * g_post[None, :, None]).to(sd[k].dtype)
        for norm in ("input_layernorm", "post_attention_layernorm"):
            sd[p + norm + ".weight"] = torch.ones_like(sd[p + norm + ".weight"])

        # writers
        k = p + "self_attn.o_proj.weight"  # [out=hidden, in] -> H.T W
        sd[k] = (H.T @ f(k)).to(sd[k].dtype)
        k = p + "self_attn.o_proj.bias"
        sd[k] = (f(k) @ H).to(sd[k].dtype)
        k = p + "mlp.experts.down_proj"  # [E, in, out=hidden] -> W H
        sd[k] = (f(k) @ H).to(sd[k].dtype)
        k = p + "mlp.experts.down_proj_bias"  # [E, hidden]
        sd[k] = (f(k) @ H).to(sd[k].dtype)

    # final norm gain folds into lm_head (untie first: the embedding needs E H, lm_head needs W diag(g) H)
    g = f("model.norm.weight")
    sd["lm_head.weight"] = ((f("lm_head.weight") * g) @ H).to(sd["lm_head.weight"].dtype)
    sd["model.norm.weight"] = torch.ones_like(sd["model.norm.weight"])
    return sd
