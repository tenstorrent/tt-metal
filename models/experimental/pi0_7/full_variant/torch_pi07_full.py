# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch reference for the full pi0.7 inference path, on top of reference/torch_pi07.py (minimal variant).

Written from the papers only:
  pi0.7  arXiv 2604.15483 (Sec. V prompt, VI-B architecture, VII runtime + CFG)
  MEM    arXiv 2603.03596 (Sec. III-C video encoder, App. C space-time attention)
  RTC    arXiv 2512.05964 (training-time action conditioning)

Adds to the minimal variant:
  a. MEM history video encoder: up to 6 frames per camera (1 s stride), every 4th SigLIP layer adds causal attention
     over time for the same patch, sinusoidal e(t) with e(0) = 0, no new weights, past frames dropped in upper layers.
  b. up to 3 subgoal images through the same encoder (K = 1), block-masked after the observations.
  c. one linear-projected state token per history frame.
  d. training-time RTC: the first d action tokens are the committed prefix, clean, with their own time condition.
  e. classifier-free guidance on the episode metadata.
  f. the paper's prompt format.

Every choice the papers leave open is marked ASSUMPTION and listed in FULL_VARIANT_PLAN.md.

---- MEM App. C, eq. 3: our reading -------------------------------------------------------------------------------
Eq. 2 defines attention for query (p, t) over a key set given by space indices S and time indices T. Eq. 3 nests
alpha(S=all, T={}) around alpha(S=all, T=all).
- Read literally, the inner term is full space-time attention. That contradicts the factorized O(K n^2 + n K^2)
  cost stated in Sec. III-C.
- Read as "temporal attention, residual, then spatial attention" (Bertasius' divided attention), it breaks the
  paper's guarantee that K = 1 reproduces the pre-trained ViT exactly: with one frame, the temporal step still
  adds out_proj(v) to the residual.
We use the only reading that satisfies all four of: the stated cost, the K = 1 guarantee, "additively adds attention
over the time dimension", and "no new learnable parameters".
  ASSUMPTION (MEM-ATTN): in a temporal layer, the query (p, t) attends with ONE softmax over the union of:
      its spatial keys {(p', t) : all p'}  (the standard ViT attention within its own frame), and
      its temporal keys {(p, t') : t' < t}  (the same patch in earlier frames; causal; (p, t) itself is already in
      the spatial set).
  With K = 1 the temporal set is empty and the layer is exactly the original ViT layer.
ASSUMPTION (MEM-EMB): e(t) is added to the layer input z at every temporal layer and stays in the residual stream.
  The paper says "we first modify the embedding". `time_emb_in_residual=False` adds it only to the q/k/v input.
ASSUMPTION (MEM-DROP): the paper says past frames are dropped "in upper layers" without naming the layer. The default
  keeps them through the last temporal layer (SigLIP layer 24 of 27, 1-based), then keeps only t = 0.
ASSUMPTION (MEM-LAYERS): "every 4-th layer" = 1-based layers 4, 8, ..., 24, so 6 temporal layers in the 27-layer tower.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from models.experimental.pi0_7.reference.torch_pi07 import (
    Pi07Config,
    Pi07Reference,
    attend,
    make_att_2d,
    window_mask,
    gelu_mlp,
    qkv,
    rms_norm,
)

# ---------------------------------------------------------------- config


@dataclass
class Pi07FullConfig(Pi07Config):
    max_cameras: int = 4  # paper VI-B: front, two wrists, optional rear
    max_history: int = 6  # paper VI-B: up to six history frames per camera (current one included)
    history_stride_s: float = 1.0  # paper VI-B
    max_subgoals: int = 3  # paper VI-B: up to three (rear view omitted)
    # MEM video encoder
    vision_layers: int = 27
    temporal_every: int = 4  # MEM III-C
    drop_past_after: int = -1  # 0-based layer after which only t = 0 is kept; -1 = last temporal layer (MEM-DROP)
    time_emb_in_residual: bool = True  # MEM-EMB
    # ASSUMPTION (MEM-PE): the paper gives only "fixed sinusoidal, e(0) = 0". We use geometric periods 0.2 s .. 100 s,
    # the range AcastaPaloma's reimplementation also picked (assumption (AcastaPaloma)); e(t) = PE(t) - PE(0).
    time_min_period: float = 0.2
    time_max_period: float = 100.0
    # actions
    max_rtc_delay: int = 12  # paper VI-B: delays 0..12 simulated in training
    # CFG. Paper VII: grad log pi(a|C) + beta (grad log pi(a|C) - grad log pi(a|C_uncond)), beta in {1.3, 1.7, 2.2}.
    #   "paper":    v = v_c + beta (v_c - v_u), so beta = 0 is unguided.
    #   "standard": v = v_u + beta (v_c - v_u), so beta = 1 is unguided.
    # The two agree under beta_standard = 1 + beta_paper. The weights sum to 1, so the combination carries over from
    # scores to flow velocities unchanged. ASSUMPTION (CFG-FORM): the paper's equation is taken literally.
    cfg_form: str = "paper"

    @property
    def temporal_layers(self):
        return tuple(i for i in range(self.vision_layers) if (i + 1) % self.temporal_every == 0)

    @property
    def drop_layer(self):
        if self.drop_past_after >= 0:
            return self.drop_past_after
        return self.temporal_layers[-1] if self.temporal_layers else -1


# ---------------------------------------------------------------- prompt


def build_prompt_pieces(task, subtask=None, speed=None, quality=None, mistake=None, control_mode=None):
    """Paper V-E text format, split into (head, metadata, tail) so the unconditional (metadata-free) prompt shares the
    head's tokens exactly. Any part may be None: training drops out every part except the control mode.
      "Task: peel vegetables. Subtask: pick up the peeler. Speed: 8000. Quality: 5. Mistake: false. Control Mode: joint."
    """
    head = f"Task: {task}."
    if subtask:
        head += f" Subtask: {subtask}."
    meta = []
    if speed is not None:
        meta.append(f" Speed: {int(speed)}.")
    if quality is not None:
        meta.append(f" Quality: {int(quality)}.")
    if mistake is not None:
        meta.append(f" Mistake: {'true' if mistake else 'false'}.")
    tail = f" Control Mode: {control_mode}." if control_mode else ""
    return head, "".join(meta), tail


def tokenize_prompt(tokenizer, task, **kw):
    """-> (cond_ids, uncond_ids, n_head): token ids with BOS; uncond drops the metadata.
    ASSUMPTION (PROMPT-TOK): the pieces are tokenized separately and concatenated, so cond and uncond share the
    head's ids bit for bit."""
    head, meta, tail = build_prompt_pieces(task, **kw)
    enc = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"] if s else []
    h = [tokenizer.bos_token_id] + enc(head)
    return h + enc(meta) + enc(tail), h + enc(tail), len(h)


# ---------------------------------------------------------------- MEM video encoder


def temporal_embedding(times, dim, min_period, max_period):
    """times [K] seconds (<= 0) -> [K, dim], sinusoidal with e(0) = 0 (MEM App. C boundary condition)."""
    half = dim // 2
    frac = torch.linspace(0.0, 1.0, half, dtype=torch.float64)
    period = min_period * (max_period / min_period) ** frac
    ang = times.double()[:, None] * (2 * math.pi / period)[None]
    pe = torch.cat([ang.sin(), ang.cos()], -1)
    pe0 = torch.cat([torch.zeros(half), torch.ones(half)]).double()
    return (pe - pe0[None]).float()


def mem_attention(attn, h, frame_valid):
    """MEM-ATTN. attn: HF SiglipAttention; h [M, K, P, W] (M = cameras, after layer_norm1); frame_valid [M, K] bool.
    Query (p, t) softmaxes over its frame's P keys and the same patch's earlier valid frames."""
    M, K, P, W = h.shape
    H, d = attn.num_heads, attn.head_dim
    sh = lambda x: x.view(M, K, P, H, d).permute(0, 3, 1, 2, 4)  # [M, H, K, P, d]
    q, k, v = sh(attn.q_proj(h)), sh(attn.k_proj(h)), sh(attn.v_proj(h))
    s_sp = torch.einsum("mhkpd,mhkqd->mhkpq", q, k) * attn.scale  # [M, H, K, P, P]
    s_t = torch.einsum("mhkpd,mhjpd->mhkpj", q, k) * attn.scale  # [M, H, K, P, K]
    causal = torch.ones(K, K, dtype=torch.bool).tril(-1)  # key frame j strictly before query frame k
    tmask = causal[None, :, None, :] & frame_valid[:, None, None, :]  # [M, K, 1, K]
    s_t = s_t.masked_fill(~tmask[:, None], float("-inf"))
    a = torch.cat([s_sp, s_t], -1).float().softmax(-1).to(q.dtype)
    a_sp, a_t = a[..., :P], a[..., P:]
    out = torch.einsum("mhkpq,mhkqd->mhkpd", a_sp, v) + torch.einsum("mhkpj,mhjpd->mhkpd", a_t, v)
    return attn.out_proj(out.permute(0, 2, 3, 1, 4).reshape(M, K, P, W))


# ---------------------------------------------------------------- model


class Pi07FullReference(Pi07Reference):
    # ---- vision
    def siglip(self):
        from transformers import SiglipVisionConfig, SiglipVisionModel

        if not hasattr(self, "_siglip"):
            cfg = self.cfg
            vc = SiglipVisionConfig(
                hidden_size=cfg.vision_width,
                intermediate_size=4304,
                num_hidden_layers=cfg.vision_layers,
                num_attention_heads=16,
                image_size=896,
                patch_size=cfg.patch_size,
                layer_norm_eps=1e-6,
                vision_use_head=False,
            )
            m = SiglipVisionModel(vc).eval()
            sd = {k[len("vision.") :]: v for k, v in self.w.items() if k.startswith("vision.")}
            keep = lambda k: not k.startswith("encoder.layers.") or int(k.split(".")[2]) < cfg.vision_layers
            missing, _ = m.load_state_dict({k: v for k, v in sd.items() if keep(k)}, strict=False)
            assert not [k for k in missing if "head" not in k], missing
            self._siglip = m
        return self._siglip

    @torch.no_grad()
    def encode_frames(self, frames, frame_valid=None, return_layer=None):
        """MEM video encoder.
        frames [M, K, 3, H, W] in [-1, 1], oldest first; frame K-1 is now (t = 0); stride history_stride_s.
        frame_valid [M, K] bool: dropped history frames are False; frame K-1 must be valid.
        -> SigLIP features of the current frame [M, P, 1152] (post-layernorm).
        return_layer=i returns the hidden states [M, K', P, W] after layer i instead (K' = K before the drop)."""
        cfg, m = self.cfg, self.siglip()
        M, K = frames.shape[:2]
        if frame_valid is None:
            frame_valid = torch.ones(M, K, dtype=torch.bool)
        assert frame_valid[:, -1].all()
        z = m.embeddings(frames.flatten(0, 1).float(), interpolate_pos_encoding=True)
        P, W = z.shape[-2:]
        z = z.view(M, K, P, W)
        times = -cfg.history_stride_s * torch.arange(K - 1, -1, -1, dtype=torch.float32)
        e = temporal_embedding(times, W, cfg.time_min_period, cfg.time_max_period)[None, :, None, :]
        for i, layer in enumerate(m.encoder.layers):
            k = z.shape[1]
            if i not in cfg.temporal_layers or k == 1:  # the plain ViT layer, every frame on its own
                z = layer(z.flatten(0, 1), None).view(M, k, P, W)
            else:
                zh = z + e[:, -k:]
                if cfg.time_emb_in_residual:
                    z = zh
                z = z + mem_attention(layer.self_attn, layer.layer_norm1(zh), frame_valid[:, -k:])
                z = z + layer.mlp(layer.layer_norm2(z))
            if return_layer == i:
                return z
            if i == cfg.drop_layer:
                z = z[:, -1:]
        return m.post_layernorm(z[:, -1])

    def embed_images(self, images, frame_valid=None):
        """images [B, N, K, 3, H, W] (or [B, N, 3, H, W] for K = 1) -> [B, N*256, width]."""
        if images.dim() == 5:
            images = images[:, :, None]
        B, N = images.shape[:2]
        fv = None if frame_valid is None else frame_valid.flatten(0, 1).bool()
        feats = self.encode_frames(images.flatten(0, 1), fv)
        return self.project_vision(feats).view(B, N * self.cfg.tokens_per_image, self.cfg.width)

    # ---- prefix
    def embed_prefix_full(
        self,
        images,
        tokens,
        token_mask,
        states,
        frame_valid=None,
        subgoals=None,
        subgoal_valid=None,
        state_valid=None,
        image_emb=None,
        subgoal_emb=None,
    ):
        """Prefix = [observations | subgoals | text | states] (paper V-E, VI-B).
        Inputs:
          images [B, N, K, 3, H, W], frame_valid [B, N, K]
          subgoals [B, G, 3, H, W], subgoal_valid [B, G]
          tokens / token_mask [B, T]
          states [B, Kh, state_dim] (oldest first), state_valid [B, Kh]
          image_emb / subgoal_emb: precomputed encoder outputs (skip the encoder, e.g. a cached subgoal encode).
        Mask (make_att_2d):
          - observations: one bidirectional block;
          - subgoals: a second bidirectional block, which sees the observations but is not seen by them;
          - text and states: causal after.
        ASSUMPTION (STATE-CAUSAL): state tokens continue the causal stream, one step each (the paper only says each
        history state is an individual token). A dropped history frame drops its state token too (paper VI-B): pass
        state_valid accordingly.
        -> emb [B, S, width], pad [B, S], ar [B, S], segments {name: (start, end)}"""
        cfg = self.cfg
        img = self.embed_images(images, frame_valid) if image_emb is None else image_emb
        B, n = img.shape[0], img.shape[1]
        parts, pads, ars, seg = [img], [torch.ones(B, n, dtype=torch.bool)], [torch.zeros(B, n, dtype=torch.bool)], {}
        seg["obs"] = (0, n)
        if subgoal_emb is None and subgoals is not None and subgoals.shape[1] > 0:
            subgoal_emb = self.embed_images(subgoals[:, :, None])
        if subgoal_emb is not None:
            G = subgoal_emb.shape[1] // cfg.tokens_per_image
            gv = torch.ones(B, G, dtype=torch.bool) if subgoal_valid is None else subgoal_valid.bool()
            parts.append(subgoal_emb)
            pads.append(gv[:, :, None].expand(B, G, cfg.tokens_per_image).reshape(B, -1))
            ar = torch.zeros(B, subgoal_emb.shape[1], dtype=torch.bool)
            ar[:, 0] = True
            ars.append(ar)
            seg["subgoal"] = (n, n + subgoal_emb.shape[1])
            n += subgoal_emb.shape[1]
        txt = F.embedding(tokens, self.w["lm.embed_tokens.weight"]) * math.sqrt(cfg.width)
        parts.append(txt)
        pads.append(token_mask.bool())
        ars.append(torch.ones(B, txt.shape[1], dtype=torch.bool))
        seg["text"] = (n, n + txt.shape[1])
        n += txt.shape[1]
        st = F.linear(states.float(), self.w["state_proj.weight"], self.w["state_proj.bias"])
        sv = torch.ones(B, st.shape[1], dtype=torch.bool) if state_valid is None else state_valid.bool()
        parts.append(st)
        pads.append(sv)
        ars.append(torch.ones(B, st.shape[1], dtype=torch.bool))
        seg["state"] = (n, n + st.shape[1])
        return torch.cat(parts, 1), torch.cat(pads, 1), torch.cat(ars, 1), seg

    # ---- expert with per-token time (RTC)
    def _ada(self, x, cond, w, b, gate=True):
        """adaRMS with a per-token condition: cond [B, H, E]."""
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.cfg.eps)
        ch = F.linear(cond, w, b).chunk(3 if gate else 2, dim=-1)
        out = (xf * (1.0 + ch[0]) + ch[1]).to(x.dtype)
        return (out, ch[2]) if gate else out

    def velocity_tok(self, x_t, t_tok, kvs, masks, ropes):
        """velocity() with a time per action token. t_tok [B, H]; with every token at the same t this is velocity().
        RTC paper, change 1: scale, shift and gate differ per token, with no new parameters."""
        cfg, w = self.cfg, self.w
        B, H = t_tok.shape
        cond = self.time_cond(t_tok.reshape(-1)).view(B, H, -1)
        x = F.linear(x_t, w["action_in_proj.weight"], w["action_in_proj.bias"])
        for i in range(cfg.depth):
            p = f"expert.layers.{i}."
            g = cfg.is_global(i)
            cos, sin = ropes[g]
            h, gate = self._ada(x, cond, w[p + "input_layernorm.dense.weight"], w[p + "input_layernorm.dense.bias"])
            q, k, v = qkv(h, w, p, cfg, cos, sin)
            k, v = torch.cat([kvs[i][0], k], 2), torch.cat([kvs[i][1], v], 2)
            a = attend(q, k, v, masks[g], w, p, cfg)
            x = x + gate * rms_norm(a, w[p + "post_attention_layernorm.weight"], cfg.eps)
            h, gate = self._ada(
                x, cond, w[p + "pre_feedforward_layernorm.dense.weight"], w[p + "pre_feedforward_layernorm.dense.bias"]
            )
            x = x + gate * rms_norm(gelu_mlp(h, w, p), w[p + "post_feedforward_layernorm.weight"], cfg.eps)
        x = self._ada(x, cond, w["expert.norm.dense.weight"], w["expert.norm.dense.bias"], gate=False)
        return F.linear(x, w["action_out_proj.weight"], w["action_out_proj.bias"])

    def prefix_kv(self, emb, pad, ar):
        kvs, _ = self.prefix_forward(emb, pad, ar)
        masks, pos = self.suffix_masks(pad)
        return kvs, masks, self._ropes(pos)

    @torch.no_grad()
    def sample_actions_full(self, prefix, noise, prefix_actions=None, delay=0, uncond_prefix=None, beta=0.0):
        """prefix / uncond_prefix: (emb, pad, ar) from embed_prefix_full. noise [B, 50, action_dim].
        Training-time RTC (arXiv 2512.05964): the first `delay` tokens are prefix_actions (clean) and stay fixed,
        with the clean flow time. That paper integrates tau 0 (noise) -> 1 (data), so its "tau = 1" is our t = 0.
        This sampler goes t = 1 (noise) -> t = 0 (data) with x += dt * v and v ~ noise - action, as openpi does.
        CFG (paper VII) runs on the uncond prefix (metadata dropped) when uncond_prefix is given."""
        cfg = self.cfg
        cond = self.prefix_kv(*prefix)
        unc = self.prefix_kv(*uncond_prefix) if uncond_prefix is not None else None
        x, dt = noise.float().clone(), -1.0 / cfg.num_steps
        B, H, _ = x.shape
        fixed = torch.zeros(B, H, dtype=torch.bool)
        if delay:
            assert 0 < delay <= cfg.max_rtc_delay
            fixed[:, :delay] = True
            x[:, :delay] = prefix_actions[:, :delay].float()
        for s in range(cfg.num_steps):
            t = torch.where(fixed, 0.0, 1.0 + s * dt)
            v = self.velocity_tok(x, t, *cond)
            if unc is not None:
                vu = self.velocity_tok(x, t, *unc)
                v = v + beta * (v - vu) if cfg.cfg_form == "paper" else vu + beta * (v - vu)
            x = torch.where(fixed[..., None], x, x + dt * v)
        return x

    # ---- CFG in one prefix pass
    def prefix_forward_att(self, emb, att, pos):
        """prefix_forward with an explicit attention mask [B, S, S] and positions [B, S]."""
        cfg = self.cfg
        masks = (att & window_mask(pos, pos, cfg.sliding_window), att)
        ropes = self._ropes(pos)
        x, kvs = emb, []
        for i in range(cfg.depth):
            x, kv = self.backbone_layer(x, i, ropes, masks)
            kvs.append(kv)
        return kvs, x

    def cfg_one_pass(self, emb_c, pad_c, ar_c, emb_u_tail, shared, n_meta):
        """Cond and uncond prefixes in ONE pass: the uncond prompt equals the cond prompt minus its n_meta metadata
        tokens (rows [shared, shared + n_meta)), so only the rows after the metadata (control mode, states) differ.
        Those uncond tail rows are appended as extra rows that see the shared rows and themselves, never the
        metadata or the cond tail, at the positions they have in the uncond prompt.
        -> kvs over [cond rows | uncond tail rows], expert (masks, ropes) for cond and for uncond. B = 1."""
        cfg = self.cfg
        S, U = emb_c.shape[1], emb_u_tail.shape[1]
        assert emb_c.shape[0] == 1 and pad_c.all(), "sketch: batch 1, no padding"
        att_c = make_att_2d(pad_c, ar_c)[0]
        att = torch.zeros(S + U, S + U, dtype=torch.bool)
        att[:S, :S] = att_c
        att[S:, :shared] = True  # the tail is causal after everything shared
        att[S:, S:] = torch.ones(U, U, dtype=torch.bool).tril()
        pos_c = torch.arange(S)
        pos = torch.cat([pos_c, shared + torch.arange(U)])  # uncond positions skip the metadata
        kvs, _ = self.prefix_forward_att(torch.cat([emb_c, emb_u_tail], 1), att[None], pos[None])
        H = cfg.action_horizon

        def expert_masks(key_ok, n_pre):
            a = torch.cat([key_ok[None, None, :].expand(1, H, -1), torch.ones(1, H, H, dtype=torch.bool)], 2)
            p = n_pre + torch.arange(H)[None]
            kp = torch.cat([pos[None], p], 1)
            return (a & window_mask(p, kp, cfg.sliding_window), a), self._ropes(p)

        ok_c = torch.zeros(S + U, dtype=torch.bool)
        ok_c[:S] = True
        ok_u = torch.zeros(S + U, dtype=torch.bool)
        ok_u[:shared] = True
        ok_u[S:] = True
        return kvs, expert_masks(ok_c, S), expert_masks(ok_u, S - n_meta)
