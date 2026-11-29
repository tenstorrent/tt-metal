# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""AngelSpec's DFly2 drafter for V4.1-Flash (``AngelSlim/DS-V4.1-Flash-DFly2-B6``) as a CPU fp32 reference.

Written from AngelSpec's ``angelspec/models/draft/{dflash,dsv41_mla,dsv41_mhc,dsv41_attentive_correction}.py`` and
``angelspec/models/dflash.py`` (``_add_mtp_fusion``, ``_served_draft_chain``, ``_create_dflash_sparse_kv_indices``):

* The block is ``[x_A, mask x5]`` at positions ``A .. A + 5`` (``A`` the anchor, the round's bonus token). Slot 0 gets
  the MTP fusion ``gate * eh_proj(enorm(E(x_A)) :: hnorm(h_{A-1}))``, ``h_{A-1}`` the target's final-normed hidden at the
  last accepted row.
* Three V4.1 blocks (mHC with the carried pre-mix, latent MQA, a 128-expert top-3 MoE with a shared expert). Draft
  layer ``i`` reads target layer ``(28, 32, 36)[i]``'s latents: its sliding window (positions ``A - 128 .. A - 1``)
  and the global (compressed) rows that layer's indexer picked at row ``A - 1``, plus the block's own 6 latents
  (bidirectional). RoPE: ``compress_rope_theta`` with YaRN, adjacent pairs, as the target's compressed layers.
* ``final_norm``, then the served chain over slots ``j = 0 .. 5``: ``prev_j`` is ``x_{A-1}``, ``x_A``, then the
  previous slot's proposal; ``h' = h + SwiGLU(hn :: en) + attentive_read(hn :: en)``, proposal ``argmax(head(h'))``.
  The attentive read attends the last draft layer's context (layer 36's) and, causally over the block's slots, keys
  ``kv_in(hn :: en)`` through a tanh gate. The drafts are slots 1..5's proposals.

The target's latents and picks are inputs (the device's own caches), so the reference checks the drafter alone.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open

FP4_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])

BLOCK = int(os.environ.get("DFLY2_REF_BLOCK", "6"))  # trained block 6; smaller blocks drop trailing masks
TARGET_LAYERS = (28, 32, 36)
WINDOW = 128
EPS = 1e-20
HC_EPS = 1e-6
HC_ITERS = 20
N_HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
O_GROUPS = 8
TOPK_EXPERTS = 3
ROUTE_SCALE = 1.5
SWIGLU_LIMIT = 10.0
MASK_TOKEN = 128799
MAX_BLOCK_SLOTS = 16


def rms(x: torch.Tensor, w: Optional[torch.Tensor], eps: float = EPS) -> torch.Tensor:
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return x if w is None else x * w.float()


def rope_inv_freq(theta=160000.0, original_seq_len=65536, factor=16.0, beta_fast=32.0, beta_slow=1.0, dim=ROPE_DIM):
    """DeepSeek-V4's YaRN frequencies (``dsv41_mla.rope_inv_freq``)."""
    pos_freqs = theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    extrapolation = 1.0 / pos_freqs
    interpolation = 1.0 / (factor * pos_freqs)

    def turning(rot):
        return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(theta))

    low = max(math.floor(turning(beta_fast)), 0)
    high = min(math.ceil(turning(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    keep = 1 - ramp
    return interpolation * (1 - keep) + extrapolation * keep


_INV_FREQ = rope_inv_freq()


def cos_sin(positions: torch.Tensor):
    angles = positions.float().unsqueeze(-1) * _INV_FREQ
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Rotate the last ``ROPE_DIM`` channels, adjacent pairs as (real, imag). ``cos`` broadcasts against x[..., :32]."""
    tail = x[..., -ROPE_DIM:].float().unflatten(-1, (-1, 2))
    re, im = tail[..., 0], tail[..., 1]
    if inverse:
        sin = -sin
    rot = torch.stack([re * cos - im * sin, re * sin + im * cos], dim=-1).flatten(-2)
    return torch.cat([x[..., :-ROPE_DIM].float(), rot], dim=-1)


def hc_mixes(h: torch.Tensor, fn, scale, base):
    """``h`` [n, hc, D] -> pre [n, hc], post [n, hc], comb [n, hc, hc] (``dsv41_mhc.hc_mixes``)."""
    hc = h.shape[-2]
    x = h.flatten(-2).float()
    r = torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    mixes = (x @ fn.float().T) * r
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + HC_EPS
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(HC_ITERS - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    return pre, post, comb


def hc_pre(h, pre):
    return torch.einsum("nk,nkd->nd", pre.float(), h.float())


def hc_post(x, residual, post, comb):
    mixed = torch.einsum("njk,njd->nkd", comb, residual.float())
    return post.unsqueeze(-1) * x.float().unsqueeze(-2) + mixed


def latent_attention(q, keys, sink, scale=HEAD_DIM**-0.5):
    """``q`` [n, H, d] over ``keys`` [m, d] (each key is every head's key and value), per-head sink."""
    s = torch.einsum("nhd,md->nhm", q.float(), keys.float()) * scale
    s = torch.cat([s, sink.float().view(1, -1, 1).expand(s.shape[0], -1, 1)], dim=-1)
    p = s.softmax(-1)[..., :-1]
    return torch.einsum("nhm,md->nhd", p, keys.float())


def grouped_output(out, cos, sin, wo_a, wo_b):
    """Inverse RoPE, the grouped ``wo_a`` (8 groups) and ``wo_b`` (``dsv41_mla.grouped_output``)."""
    n = out.shape[0]
    out = apply_rope(out, cos.unsqueeze(1), sin.unsqueeze(1), inverse=True).view(n, O_GROUPS, -1)
    wa = wo_a.float().view(O_GROUPS, wo_a.shape[0] // O_GROUPS, -1)
    return torch.einsum("ngd,grd->ngr", out, wa).flatten(1) @ wo_b.float().T


class _Weights:
    def __init__(self, path: str):
        self.path = path
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            self.map = json.load(f)["weight_map"]
        self._h = {}

    def __call__(self, key: str) -> torch.Tensor:
        key = "model." + key
        f = self.map[key]
        if f not in self._h:
            self._h[f] = safe_open(os.path.join(self.path, f), "pt")
        return self._h[f].get_tensor(key)

    def expert(self, key: str) -> torch.Tensor:
        """Packed FP4 e2m1 (low nibble first) with one E8M0 scale per 32 along K -> bf16."""
        w = self(key + ".weight").view(torch.uint8)
        s = self(key + ".scale").float()
        v = torch.stack([FP4_E2M1[(w & 0x0F).long()], FP4_E2M1[(w >> 4).long()]], dim=-1).flatten(-2)
        return (v * s.repeat_interleave(32, 1)[:, : v.shape[1]]).to(torch.bfloat16)


@dataclass
class DraftContext:
    """Target state a draft reads at anchor ``A``: per target layer, its keys (window rows, then the picked global rows,
    latents as the target cached them); the target's final-normed hidden at ``A - 1``; ``x_{A-1}``."""

    keys: Sequence[torch.Tensor]  # 3 x [m_i, 512]
    hidden: torch.Tensor  # [5120]
    prev_token: int


def block_float(w: torch.Tensor, mantissa_bits: int) -> torch.Tensor:
    """``w`` ([out, in]) as the device's bfloat8_b / bfloat4_b (``mantissa_bits`` 7 / 3) stores it: 16 consecutive
    outputs of one input (a tile face row of the [in, out] device weight) share the largest one's exponent."""
    out, inp = w.shape
    x = w.float().T.reshape(inp, out // 16, 16)
    e = torch.floor(torch.log2(x.abs().amax(-1, keepdim=True).clamp_min(1e-30)))
    scale = torch.exp2(e - (mantissa_bits - 1))
    top = 2**mantissa_bits - 1
    q = (x / scale).round().clamp(-top, top) * scale
    return q.reshape(inp, out).T.contiguous().to(torch.bfloat16)


# DEEPSEEK_V41_DFLY2_REF_QUANT: bf4 / bf8 emulates the device's block-float attention weights (layers' q/kv/o and the
# correction's o_a / o_b) in the reference; empty keeps them bf16.
_REF_QUANT = {"bf4": 3, "bf8": 7}.get(os.environ.get("DEEPSEEK_V41_DFLY2_REF_QUANT", ""))


class DFly2Reference:
    def __init__(self, dfly_dir: str, embed: torch.Tensor, head: torch.Tensor, layers=(0, 1, 2)):
        w = _Weights(dfly_dir)
        self.embed = embed  # [V, D] (the target's, tied)
        self.head = head  # [V, D] (the target's lm_head)
        self.L = []
        for i in layers:
            p = f"layers.{i}."
            g = lambda k: w(p + k).float()  # noqa: E731
            lw = {
                k: g(k)
                for k in (
                    "hc_attn_fn",
                    "hc_attn_scale",
                    "hc_attn_base",
                    "hc_ffn_fn",
                    "hc_ffn_scale",
                    "hc_ffn_base",
                    "attn_norm.weight",
                    "ffn_norm.weight",
                )
            }
            for k in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
                lw[k] = w(p + f"attn.{k}.weight").to(torch.bfloat16)
                if _REF_QUANT:
                    lw[k] = block_float(lw[k], _REF_QUANT)
            lw["q_norm"] = g("attn.q_norm.weight")
            lw["kv_norm"] = g("attn.kv_norm.weight")
            lw["sink"] = g("attn.attn_sink")
            lw["gate"] = g("ffn.gate.weight")
            lw["gate_bias"] = g("ffn.gate.bias")
            lw["shared"] = [w(p + f"ffn.shared_experts.{k}.weight").to(torch.bfloat16) for k in ("w1", "w2", "w3")]
            lw["experts"] = [[w.expert(p + f"ffn.experts.{e}.{k}") for k in ("w1", "w2", "w3")] for e in range(128)]
            self.L.append(lw)
        f = lambda k: w(k).float()  # noqa: E731
        self.final_norm = f("final_norm.weight")
        self.fusion = {k: f(f"mtp_fusion.{k}") for k in ("enorm.weight", "hnorm.weight", "gate")}
        self.fusion["eh_proj"] = w("mtp_fusion.eh_proj.weight").to(torch.bfloat16)
        hc = "hidden_correction."
        self.hc = {k: f(hc + k + ".weight") for k in ("hidden_norm", "embed_norm")}
        for k in ("gate_proj", "up_proj", "down_proj"):
            self.hc[k] = w(hc + k + ".weight").to(torch.bfloat16)
        a = hc + "attention."
        self.ac = {
            k: w(a + k + ".weight").to(torch.bfloat16) for k in ("q_in", "wq_b", "kv_in", "wo_a", "wo_b", "block_gate")
        }
        for k in ("q_norm", "kv_norm"):
            self.ac[k] = f(a + k + ".weight")
        if _REF_QUANT:
            for k in ("wo_a", "wo_b"):
                self.ac[k] = block_float(self.ac[k], _REF_QUANT)
        for k in ("attn_sink", "block_gate_bias", "block_rel_bias", "block_sink"):
            self.ac[k] = f(a + k)

    # ---- backbone -------------------------------------------------------------------------------------------------
    @staticmethod
    def _mm(x, w):
        return x.float() @ w.float().T

    def _moe(self, lw, x):
        scores = F.softplus(x.float() @ lw["gate"].T).sqrt()
        idx = (scores + lw["gate_bias"]).topk(TOPK_EXPERTS, dim=-1).indices
        wts = scores.gather(1, idx)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * ROUTE_SCALE
        y = torch.zeros_like(x, dtype=torch.float32)

        def expert(ws, xr, scale=None):
            gate = self._mm(xr, ws[0])
            up = self._mm(xr, ws[2]).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
            gate = gate.clamp(max=SWIGLU_LIMIT)
            h = F.silu(gate) * up
            if scale is not None:
                h = h * scale
            return self._mm(h, ws[1])

        for n in range(x.shape[0]):
            for t in range(TOPK_EXPERTS):
                y[n] += expert(lw["experts"][int(idx[n, t])], x[n : n + 1], wts[n, t])[0]
        return y + expert(lw["shared"], x), idx

    def _attention(self, lw, x, positions, ctx_keys):
        cos, sin = cos_sin(positions)
        lat = apply_rope(rms(self._mm(x, lw["wkv"]), lw["kv_norm"]), cos, sin)
        q = self._mm(rms(self._mm(x, lw["wq_a"]), lw["q_norm"]), lw["wq_b"]).view(-1, N_HEADS, HEAD_DIM)
        q = apply_rope(q, cos.unsqueeze(1), sin.unsqueeze(1))
        keys = torch.cat([ctx_keys.float(), lat], dim=0)  # bidirectional block: every row sees all 6 block keys
        out = latent_attention(q, keys, lw["sink"])
        return grouped_output(out, cos, sin, lw["wo_a"], lw["wo_b"])

    def backbone(self, anchor: int, A: int, ctx: DraftContext, taps: Optional[dict] = None) -> torch.Tensor:
        """The final-normed draft hidden ``[6, D]`` for the block at ``A``."""
        ids = torch.tensor([anchor] + [MASK_TOKEN] * (BLOCK - 1))
        x = self.embed[ids].float()
        fz = self.fusion
        fused = self._mm(torch.cat([rms(x[0], fz["enorm.weight"]), rms(ctx.hidden, fz["hnorm.weight"])]), fz["eh_proj"])
        x[0] = x[0] + fz["gate"] * fused
        if taps is not None:
            taps["block_in"] = x.clone()
        positions = torch.arange(A, A + BLOCK)
        h = x.unsqueeze(1).repeat(1, 4, 1)  # [6, hc, D]
        collapsed = x
        for i, lw in enumerate(self.L):
            a_pre, a_post, a_comb = hc_mixes(h, lw["hc_attn_fn"], lw["hc_attn_scale"], lw["hc_attn_base"])
            if taps is not None:
                taps[f"layer{i}.attn_in"] = rms(collapsed, lw["attn_norm.weight"])
            out = self._attention(lw, rms(collapsed, lw["attn_norm.weight"]), positions, ctx.keys[i])
            hid = hc_post(out, h, a_post, a_comb)
            f_pre, f_post, f_comb = hc_mixes(hid, lw["hc_ffn_fn"], lw["hc_ffn_scale"], lw["hc_ffn_base"])
            mlp_out, idx = self._moe(lw, rms(hc_pre(hid, a_pre), lw["ffn_norm.weight"]))
            h = hc_post(mlp_out, hid, f_post, f_comb)
            collapsed = hc_pre(h, f_pre)
            if taps is not None:
                taps[f"layer{i}.attn_out"] = out
                taps[f"layer{i}.experts"] = idx
                taps[f"layer{i}.collapsed"] = collapsed
        out = rms(collapsed, self.final_norm)
        if taps is not None:
            taps["hidden"] = out
        return out

    # ---- served chain ---------------------------------------------------------------------------------------------
    def _correction(self, hn, en, j, positions, ctx_keys, block_keys):
        """Slot ``j``'s correction delta (SwiGLU + attentive read); appends its block key to ``block_keys``."""
        inputs = torch.cat([hn, en])[None]  # [1, 2D]
        c = self.hc
        delta = self._mm(F.silu(self._mm(inputs, c["gate_proj"])) * self._mm(inputs, c["up_proj"]), c["down_proj"])
        a = self.ac
        cos, sin = cos_sin(positions[j : j + 1])
        q = self._mm(rms(self._mm(inputs, a["q_in"]), a["q_norm"]), a["wq_b"]).view(1, N_HEADS, HEAD_DIM)
        q = apply_rope(q, cos.unsqueeze(1), sin.unsqueeze(1))
        block_keys.append(apply_rope(rms(self._mm(inputs, a["kv_in"]), a["kv_norm"]), cos, sin)[0])
        read = latent_attention(q, ctx_keys, a["attn_sink"])  # [1, H, d]
        # Gated causal read over the block's slots 0..j.
        keys = torch.stack(block_keys)  # [j + 1, d]
        logits = torch.einsum("hd,kd->hk", q[0].float(), keys) * HEAD_DIM**-0.5
        back = j - torch.arange(j + 1)
        logits = logits + a["block_rel_bias"][:, back]
        total = torch.logaddexp(torch.logsumexp(logits, -1, keepdim=True), a["block_sink"].view(-1, 1))
        block_read = torch.exp(logits - total) @ keys  # [H, d]
        gate = torch.tanh(self._mm(inputs, a["block_gate"])[0] + a["block_gate_bias"][:, j])
        read = read[0] + block_read * gate.unsqueeze(-1)
        out = grouped_output(read[None], cos, sin, a["wo_a"], a["wo_b"])
        return delta[0] + out[0]

    def draft(self, anchor: int, A: int, ctx: DraftContext, k: int = BLOCK - 1, topk: int = 0, taps=None):
        """``k`` greedy drafts for positions ``A + 1 .. A + k``. ``topk > 0``: each slot's argmax over the uncorrected
        logits' top-``topk`` only (the correction's served top-k form, an approximation for this drafter)."""
        hidden = self.backbone(anchor, A, ctx, taps)
        positions = torch.arange(A, A + BLOCK)
        base = None
        if topk:
            base = hidden @ self.head.float().T
        c = self.hc
        prev = [ctx.prev_token, anchor]
        block_keys, drafts = [], []
        for j in range(k + 1):
            hn = rms(hidden[j], c["hidden_norm"])
            en = rms(self.embed[prev[j]].float(), c["embed_norm"])
            corrected = hidden[j] + self._correction(hn, en, j, positions, ctx.keys[-1], block_keys)
            if j == 0:
                continue  # slot 0's proposal is not a draft; its block key is read by the slots after it
            if topk:
                cand = base[j].topk(topk).indices
                tok = int(cand[(self.head[cand].float() @ corrected).argmax()])
            else:
                tok = int((self.head.float() @ corrected).argmax())
            drafts.append(tok)
            prev.append(tok)
            if taps is not None:
                taps[f"slot{j}.corrected"] = corrected
        return drafts


def draft_jacobi(
    ref: "DFly2Reference", anchor: int, A: int, ctx: DraftContext, k: int, passes: int, guess: str = "mask"
):
    """The served chain as ``passes`` parallel (Jacobi) sweeps over slots ``0 .. k`` instead of ``k`` sequential steps:
    every slot of a sweep takes the previous sweep's drafts as its ``en`` tokens (the first sweep guesses them: ``mask``
    the mask token, ``base`` the uncorrected head's argmax of the slot before). Slots ``1 .. passes`` come out exact."""
    hidden = ref.backbone(anchor, A, ctx)
    positions = torch.arange(A, A + BLOCK)
    c = ref.hc
    if guess == "base":
        base = (hidden @ ref.head.float().T).argmax(-1).tolist()
        prev = [ctx.prev_token, anchor] + [base[j - 1] for j in range(2, k + 1)]
    else:
        prev = [ctx.prev_token, anchor] + [MASK_TOKEN] * (k - 1)
    drafts = []
    for _ in range(passes):
        block_keys, drafts = [], []
        for j in range(k + 1):
            hn = rms(hidden[j], c["hidden_norm"])
            en = rms(ref.embed[prev[j]].float(), c["embed_norm"])
            corrected = hidden[j] + ref._correction(hn, en, j, positions, ctx.keys[-1], block_keys)
            if j:
                drafts.append(int((ref.head.float() @ corrected).argmax()))
        prev = [ctx.prev_token, anchor] + drafts[: k - 1]
    return drafts
