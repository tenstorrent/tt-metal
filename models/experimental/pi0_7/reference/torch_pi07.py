# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch reference for pi0.7, minimal variant (no history frames), optionally with subgoal images.

Written from the paper (arXiv 2604.15483) on top of public Gemma3-4B weights.
pi0.7 weights are not released, so the expert, state projection and action/time
heads are seeded random tensors. Assumptions are listed in post_mortem.md.

Pipeline:
  images [B,N,3,448,448] -> SigLIP So400m/14 (1024 patches) -> 2x2 avg pool -> 256 tokens/img
                          -> soft-emb RMSNorm -> projection to 2560
  prefix = [image tokens | subgoal tokens | text tokens * sqrt(2560) | state token]  (Gemma3-4B, 34 layers)
           images bidirectional; subgoals (optional, same encoder) a second bidirectional block that sees the
           images but is not seen by them; text/state causal; returns per-layer K/V
  expert (34 layers, width 1216) on 50 action tokens: attends prefix K/V + itself,
           adaRMS(time) on input / pre-FFW norms with gated residuals
  5 Euler steps from t=1 (noise) to t=0
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Pi07Config:
    # vision
    image_size: int = 448
    patch_size: int = 14
    vision_width: int = 1152
    tokens_per_image: int = 256
    # Gemma3-4B text backbone
    width: int = 2560
    depth: int = 34
    mlp_dim: int = 10240
    num_heads: int = 8
    num_kv_heads: int = 4
    head_dim: int = 256
    vocab_size: int = 262208
    query_pre_attn_scalar: float = 256.0
    sliding_window: int = 1024
    sliding_window_pattern: int = 6
    rope_local_base: float = 10000.0
    rope_global_base: float = 1000000.0
    rope_global_scale: float = 8.0
    eps: float = 1e-6
    # action expert (sizes are assumptions; the paper only gives ~860M params)
    expert_width: int = 1216
    expert_mlp_dim: int = 4608
    # actions
    action_horizon: int = 50
    action_dim: int = 32
    state_dim: int = 32
    num_steps: int = 5

    def is_global(self, layer):
        return (layer + 1) % self.sliding_window_pattern == 0


# ---------------------------------------------------------------- weights


def load_gemma3_weights(path):
    """Gemma3-4B checkpoint (HF layout) -> flat dict with short prefixes: vision.*, proj.*, lm.*"""
    from safetensors.torch import load_file
    import glob
    import os

    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        for k, v in load_file(f).items():
            if k.startswith("vision_tower.vision_model."):
                out["vision." + k[len("vision_tower.vision_model.") :]] = v
            elif k.startswith("multi_modal_projector."):
                out["proj." + k[len("multi_modal_projector.") :]] = v
            elif k.startswith("language_model.model."):
                out["lm." + k[len("language_model.model.") :]] = v
    return out


def init_pi07_heads(cfg: Pi07Config, seed=0):
    """Seeded stand-ins for the unreleased pi0.7 weights: expert layers, state/action/time heads."""
    g = torch.Generator().manual_seed(seed)

    def lin(o, i, scale=1.0):
        return torch.randn(o, i, generator=g) * (scale / math.sqrt(i))

    def norm(n):
        return torch.randn(n, generator=g) * 0.1

    E, Hq, Hkv, D = cfg.expert_width, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
    w = {
        "state_proj.weight": lin(cfg.width, cfg.state_dim),
        "state_proj.bias": torch.zeros(cfg.width),
        "action_in_proj.weight": lin(E, cfg.action_dim),
        "action_in_proj.bias": torch.zeros(E),
        "action_out_proj.weight": lin(cfg.action_dim, E),
        "action_out_proj.bias": torch.zeros(cfg.action_dim),
        "time_mlp_in.weight": lin(E, E),
        "time_mlp_in.bias": torch.zeros(E),
        "time_mlp_out.weight": lin(E, E),
        "time_mlp_out.bias": torch.zeros(E),
        "expert.norm.dense.weight": lin(2 * E, E, 0.3),
        "expert.norm.dense.bias": torch.zeros(2 * E),
    }
    for i in range(cfg.depth):
        p = f"expert.layers.{i}."
        w[p + "self_attn.q_proj.weight"] = lin(Hq * D, E)
        w[p + "self_attn.k_proj.weight"] = lin(Hkv * D, E)
        w[p + "self_attn.v_proj.weight"] = lin(Hkv * D, E)
        w[p + "self_attn.o_proj.weight"] = lin(E, Hq * D)
        w[p + "self_attn.q_norm.weight"] = norm(D)
        w[p + "self_attn.k_norm.weight"] = norm(D)
        w[p + "mlp.gate_proj.weight"] = lin(cfg.expert_mlp_dim, E)
        w[p + "mlp.up_proj.weight"] = lin(cfg.expert_mlp_dim, E)
        w[p + "mlp.down_proj.weight"] = lin(E, cfg.expert_mlp_dim)
        w[p + "post_attention_layernorm.weight"] = norm(E)
        w[p + "post_feedforward_layernorm.weight"] = norm(E)
        for n in ("input_layernorm", "pre_feedforward_layernorm"):
            w[p + n + ".dense.weight"] = lin(3 * E, E, 0.3)
            w[p + n + ".dense.bias"] = torch.zeros(3 * E)
    return w


# ---------------------------------------------------------------- primitives


def rms_norm(x, weight, eps):
    """Gemma RMSNorm: fp32 math, scale by (1 + w)."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + weight.float())).to(x.dtype)


def ada_rms_norm(x, cond, w, b, eps, gate=True):
    """pi0.5-style adaptive RMSNorm: weightless norm, (scale, shift[, gate]) from the time condition."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    mod = F.linear(cond, w, b)[:, None, :]
    chunks = mod.chunk(3 if gate else 2, dim=-1)
    out = (xf * (1.0 + chunks[0]) + chunks[1]).to(x.dtype)
    return (out, chunks[2]) if gate else out


def rope_cos_sin(positions, head_dim, base, scale=1.0):
    """positions [B,S] -> cos, sin [B,1,S,head_dim] (split-half layout)."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    ang = positions.float()[..., None] / scale * inv
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos()[:, None], ang.sin()[:, None]


def apply_rope(x, cos, sin):
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return x * cos + rot * sin


def gelu_mlp(x, w, p):
    gate = F.gelu(F.linear(x, w[p + "mlp.gate_proj.weight"]), approximate="tanh")
    return F.linear(gate * F.linear(x, w[p + "mlp.up_proj.weight"]), w[p + "mlp.down_proj.weight"])


def qkv(x, w, p, cfg, cos, sin):
    B, S, _ = x.shape
    q = F.linear(x, w[p + "self_attn.q_proj.weight"]).view(B, S, cfg.num_heads, cfg.head_dim).transpose(1, 2)
    k = F.linear(x, w[p + "self_attn.k_proj.weight"]).view(B, S, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
    v = F.linear(x, w[p + "self_attn.v_proj.weight"]).view(B, S, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
    q = rms_norm(q, w[p + "self_attn.q_norm.weight"], cfg.eps)
    k = rms_norm(k, w[p + "self_attn.k_norm.weight"], cfg.eps)
    return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v


def attend(q, k, v, mask, w, p, cfg):
    """q [B,Hq,Sq,D], k/v [B,Hkv,Sk,D], mask [B,Sq,Sk] bool -> [B,Sq,width]."""
    rep = cfg.num_heads // cfg.num_kv_heads
    k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None], scale=cfg.query_pre_attn_scalar**-0.5)
    B, _, S, _ = out.shape
    return F.linear(out.transpose(1, 2).reshape(B, S, -1), w[p + "self_attn.o_proj.weight"])


# ---------------------------------------------------------------- masks / positions


def make_att_2d(pad, ar):
    """openpi convention: token i sees token j iff cumsum(ar)[j] <= cumsum(ar)[i] and both are valid.
    ar=0 joins the previous block (bidirectional), ar=1 starts a new causal step."""
    cum = torch.cumsum(ar.long(), dim=1)
    att = cum[:, None, :] <= cum[:, :, None]
    att = att & pad[:, None, :] & pad[:, :, None]
    # padding rows see only themselves (keeps softmax finite; valid rows never see padding)
    return att | torch.eye(att.shape[-1], dtype=torch.bool)[None]


def prefix_pad_ar(cfg, num_cams, num_subgoals, token_mask, subgoal_valid=None):
    """pad / ar for [cameras | subgoals | text | state] (make_att_2d convention): the cameras are one bidirectional
    block; the subgoals a second block (ar = 1 on its first token) that sees the cameras and is not seen by them; text
    and state causal. subgoal_valid [num_subgoals] bool hides dropped subgoals (their tokens become padding)."""
    B, T, Ni, Ng = token_mask.shape[0], cfg.tokens_per_image, num_cams * cfg.tokens_per_image, num_subgoals
    gv = torch.ones(Ng, dtype=torch.bool) if subgoal_valid is None else torch.as_tensor(subgoal_valid, dtype=torch.bool)
    sg_pad = gv[:, None].expand(Ng, T).reshape(1, -1).expand(B, -1)
    sg_ar = torch.zeros(B, Ng * T, dtype=torch.bool)
    if Ng:
        sg_ar[:, 0] = True
    one = torch.ones(B, 1, dtype=torch.bool)
    pad = torch.cat([torch.ones(B, Ni, dtype=torch.bool), sg_pad, token_mask.bool(), one], 1)
    ar = torch.cat(
        [torch.zeros(B, Ni, dtype=torch.bool), sg_ar, torch.ones(B, token_mask.shape[1], dtype=torch.bool), one], 1
    )
    return pad, ar


def window_mask(pos_q, pos_k, window):
    return (pos_q[:, :, None] - pos_k[:, None, :]).abs() < window


# ---------------------------------------------------------------- model


class Pi07Reference:
    def __init__(self, cfg: Pi07Config, weights):
        self.cfg = cfg
        self.w = {k: v.float() for k, v in weights.items()}

    # ---- vision
    def embed_images(self, images):
        """images [B,N,3,H,W] in [-1,1] -> [B, N*256, width]"""
        from transformers import SiglipVisionConfig, SiglipVisionModel

        cfg = self.cfg
        if not hasattr(self, "_siglip"):
            vc = SiglipVisionConfig(
                hidden_size=cfg.vision_width,
                intermediate_size=4304,
                num_hidden_layers=27,
                num_attention_heads=16,
                image_size=896,
                patch_size=cfg.patch_size,
                layer_norm_eps=1e-6,
                vision_use_head=False,
            )
            m = SiglipVisionModel(vc).eval()
            sd = {k[len("vision.") :]: v for k, v in self.w.items() if k.startswith("vision.")}
            missing, _ = m.load_state_dict(sd, strict=False)
            assert not [k for k in missing if "head" not in k], missing
            self._siglip = m
        B, N = images.shape[:2]
        with torch.no_grad():
            feats = self._siglip(
                pixel_values=images.flatten(0, 1).float(), interpolate_pos_encoding=True
            ).last_hidden_state
        return self.project_vision(feats).view(B, N * cfg.tokens_per_image, cfg.width)

    def project_vision(self, feats):
        """SigLIP patches [M, P, 1152] -> [M, 256, 2560] (Gemma3 multimodal projector)."""
        M, P, C = feats.shape
        side, out_side = int(P**0.5), int(self.cfg.tokens_per_image**0.5)
        x = feats.transpose(1, 2).reshape(M, C, side, side)
        x = F.avg_pool2d(x, side // out_side).flatten(2).transpose(1, 2)
        x = rms_norm(x, self.w["proj.mm_soft_emb_norm.weight"], self.cfg.eps)
        return x @ self.w["proj.mm_input_projection_weight"]

    # ---- prefix
    def embed_prefix(self, images, tokens, token_mask, state, num_subgoals=0, subgoal_valid=None):
        """images [B, cameras + num_subgoals, 3, H, W] (subgoal views last) -> embeddings [B,S,width], pad [B,S], ar [B,S]"""
        cfg = self.cfg
        img = self.embed_images(images)
        txt = F.embedding(tokens, self.w["lm.embed_tokens.weight"]) * math.sqrt(cfg.width)
        st = F.linear(state.float(), self.w["state_proj.weight"], self.w["state_proj.bias"])[:, None]
        B, Ni, Nt = img.shape[0], img.shape[1], txt.shape[1]
        n_cams = images.shape[1] - num_subgoals
        pad, ar = prefix_pad_ar(cfg, n_cams, num_subgoals, token_mask, subgoal_valid)
        assert pad.shape[1] == Ni + Nt + 1
        return torch.cat([img, txt, st], dim=1), pad, ar

    def _ropes(self, pos):
        cfg = self.cfg
        return (
            rope_cos_sin(pos, cfg.head_dim, cfg.rope_local_base),
            rope_cos_sin(pos, cfg.head_dim, cfg.rope_global_base, cfg.rope_global_scale),
        )

    def backbone_layer(self, x, i, ropes, masks):
        cfg, w, p = self.cfg, self.w, f"lm.layers.{i}."
        g = cfg.is_global(i)
        cos, sin = ropes[g]
        q, k, v = qkv(rms_norm(x, w[p + "input_layernorm.weight"], cfg.eps), w, p, cfg, cos, sin)
        a = attend(q, k, v, masks[g], w, p, cfg)
        x = x + rms_norm(a, w[p + "post_attention_layernorm.weight"], cfg.eps)
        m = gelu_mlp(rms_norm(x, w[p + "pre_feedforward_layernorm.weight"], cfg.eps), w, p)
        return x + rms_norm(m, w[p + "post_feedforward_layernorm.weight"], cfg.eps), (k, v)

    def prefix_forward(self, emb, pad, ar):
        """Runs the 34 backbone layers; returns per-layer (k, v) and hidden states."""
        cfg = self.cfg
        pos = torch.cumsum(pad.long(), 1) - 1
        att = make_att_2d(pad, ar)
        masks = (att & window_mask(pos, pos, cfg.sliding_window), att)
        ropes = self._ropes(pos)
        x, kvs = emb, []
        for i in range(cfg.depth):
            x, kv = self.backbone_layer(x, i, ropes, masks)
            kvs.append(kv)
        return kvs, x

    # ---- expert
    def time_cond(self, t):
        cfg, w = self.cfg, self.w
        half = cfg.expert_width // 2
        frac = torch.linspace(0.0, 1.0, half, dtype=torch.float64)
        period = 4e-3 * (4.0 / 4e-3) ** frac
        ang = t.double()[:, None] * (2 * math.pi / period)[None]
        emb = torch.cat([ang.sin(), ang.cos()], dim=-1).float()
        h = F.silu(F.linear(emb, w["time_mlp_in.weight"], w["time_mlp_in.bias"]))
        return F.silu(F.linear(h, w["time_mlp_out.weight"], w["time_mlp_out.bias"]))

    def expert_layer(self, x, i, cond, kv, ropes, masks):
        cfg, w, p = self.cfg, self.w, f"expert.layers.{i}."
        g = cfg.is_global(i)
        cos, sin = ropes[g]
        h, gate = ada_rms_norm(
            x, cond, w[p + "input_layernorm.dense.weight"], w[p + "input_layernorm.dense.bias"], cfg.eps
        )
        q, k, v = qkv(h, w, p, cfg, cos, sin)
        k, v = torch.cat([kv[0], k], dim=2), torch.cat([kv[1], v], dim=2)
        a = attend(q, k, v, masks[g], w, p, cfg)
        x = x + gate * rms_norm(a, w[p + "post_attention_layernorm.weight"], cfg.eps)
        h, gate = ada_rms_norm(
            x,
            cond,
            w[p + "pre_feedforward_layernorm.dense.weight"],
            w[p + "pre_feedforward_layernorm.dense.bias"],
            cfg.eps,
        )
        m = gelu_mlp(h, w, p)
        return x + gate * rms_norm(m, w[p + "post_feedforward_layernorm.weight"], cfg.eps)

    def suffix_masks(self, pad):
        """Action rows: see every valid prefix token and all action tokens. -> (masks, positions)"""
        cfg = self.cfg
        B, H = pad.shape[0], cfg.action_horizon
        att = torch.cat([pad[:, None, :].expand(B, H, -1), torch.ones(B, H, H, dtype=torch.bool)], dim=2)
        pre_pos = torch.cumsum(pad.long(), 1) - 1
        pos = pad.long().sum(1, keepdim=True) + torch.arange(H)[None]
        local = att & window_mask(pos, torch.cat([pre_pos, pos], 1), cfg.sliding_window)
        return (local, att), pos

    def velocity(self, x_t, t, kvs, masks, ropes):
        cfg, w = self.cfg, self.w
        cond = self.time_cond(t)
        x = F.linear(x_t, w["action_in_proj.weight"], w["action_in_proj.bias"])
        for i in range(cfg.depth):
            x = self.expert_layer(x, i, cond, kvs[i], ropes, masks)
        x = ada_rms_norm(x, cond, w["expert.norm.dense.weight"], w["expert.norm.dense.bias"], cfg.eps, gate=False)
        return F.linear(x, w["action_out_proj.weight"], w["action_out_proj.bias"])

    @torch.no_grad()
    def sample_actions(self, images, tokens, token_mask, state, noise, num_subgoals=0, subgoal_valid=None):
        cfg = self.cfg
        emb, pad, ar = self.embed_prefix(images, tokens, token_mask, state, num_subgoals, subgoal_valid)
        kvs, _ = self.prefix_forward(emb, pad, ar)
        masks, pos = self.suffix_masks(pad)
        ropes = self._ropes(pos)
        x, dt = noise.float(), -1.0 / cfg.num_steps
        for s in range(cfg.num_steps):
            t = torch.full((x.shape[0],), 1.0 + s * dt)
            x = x + dt * self.velocity(x, t, kvs, masks, ropes)
        return x
