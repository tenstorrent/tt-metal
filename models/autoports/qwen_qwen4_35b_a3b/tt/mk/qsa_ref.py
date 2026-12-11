# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Torch fp32 oracle of one QSA (Qwen sparse attention) decode step on ONE chip's shard (TP=4), written from the
official HF code (transformers 5.26 qwen4_moe: Qwen4MoeTextAttention.forward, Qwen4MoeTextQSAIndexer.forward,
prepare_compression_groups, select_compression_indices, apply_rotary_pos_emb, Qwen4MoeTextRotaryEmbedding;
masking_utils.build_attention_mask_from_topk; cache_utils.update_compressed_states / get_compression_tail).
No ttnn import: usable from any env.

Chip c owns q-heads 4c..4c+3 (+ their gates) and KV head c // 2; the indexer is replicated (every chip computes the
same selection). Per chip and user (one decode token at position `pos`, 0-based = tokens already in the cache):
  x [B, 3200] per user row (the matvec stage's output, fp32):
      [0, 2048)    q_proj slice: head h at 512 h: q (256) | gate (256)
      [2048, 2304) k (raw k_proj of KV head c // 2)
      [2304, 2560) v
      [2560, 3072) indexer q: 4 heads x 128 (raw)
      [3072, 3200) indexer k (raw, 128)
Math (HF): q, k = RMSNorm(1 + w) per head (eps 1e-6); partial RoPE on dims 0..63 (rotate_half within those 64; theta
1e7; cos = cat(f, f) with f = pos * inv_freq, 32 frequencies); KV cache <- (k, v); indexer: q_i = RMSNorm(1 + w_q) +
RoPE(pos); raw k_i joins the user's incomplete group (the tail); when the group of 4 completes (pos % 4 == 3):
kc = RoPE_{4 g}(RMSNorm(1 + w_k)(mean of the 4 raw keys)) is appended to the compressed-key cache (group g =
(pos + 1) / 4 - 1). Scores over the cg = (pos + 1) // 4 complete groups: s_g = sum_h relu(q_i,h . kc_g) / sqrt(128);
top 512 groups (all when cg <= 512) -> 4 tokens each, plus the incomplete group's tokens 4 cg .. pos (0..3 of them,
incl. the current one). Attention of the 4 q heads (GQA on the one KV head) over the selected tokens, scale 1/16,
softmax fp32; out_h * sigmoid(gate_h) -> [B, 1024].

Storage precision: the KV cache and the compressed keys are bf16 on device; the oracle stores them rounded the same
way (store_dtype) so the device can be compared exactly on the selection and tightly on the output. The tail (raw
indexer keys of the incomplete group) is fp32.
"""

from __future__ import annotations

import math

import torch

NQ, HD, ROT, NIX, IXD = 4, 256, 64, 4, 128  # per chip: q heads, head dim, rotary dims, indexer heads, indexer dim
GROUP, TOPK_TOK = 4, 2048
TOPK_G = TOPK_TOK // GROUP  # 512 groups
THETA = 1.0e7
EPS = 1e-6
SCALE = HD**-0.5  # 1/16
XW = 3200
Q0, K0, V0, IQ0, IK0 = 0, 2048, 2304, 2560, 3072


def inv_freq():
    return 1.0 / (THETA ** (torch.arange(0, ROT, 2, dtype=torch.int64).float() / ROT))  # [32], as HF (fp32)


def rope_cos_sin(pos):
    """pos: int tensor [...] -> cos, sin [..., 32] fp32 exactly as HF (fp32 product, then cos/sin)."""
    f = pos.float()[..., None] * inv_freq()
    return f.cos(), f.sin()


def rope_table(max_pos):
    """[max_pos, 64] fp32: cos (32) | sin (32) per position (the device table)."""
    c, s = rope_cos_sin(torch.arange(max_pos))
    return torch.cat([c, s], dim=-1).contiguous()


def rms(x, w):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w.float())


def rope(x, c, s):
    """x [..., D] with D >= 64; c, s [..., 32] broadcastable to x[..., :32]."""
    c2, s2 = torch.cat([c, c], -1), torch.cat([s, s], -1)
    xr, xp = x[..., :ROT], x[..., ROT:]
    rh = torch.cat([-xr[..., ROT // 2 :], xr[..., : ROT // 2]], -1)
    return torch.cat([xr * c2 + rh * s2, xp], -1)


def rnd(t, dtype):
    return t.to(dtype).float() if dtype is not None else t.float()


KV_ROUND = None  # tests (K1, tbperf): the cache format's rounding of kv rows [.., 512] after store_dtype (bfp8_b)


def _kvr(t):
    return KV_ROUND(t) if KV_ROUND is not None else t


class Weights:
    """Per-chip QSA norm weights (fp32): q_norm, k_norm [256]; indexer q_layernorm, k_layernorm [128]."""

    def __init__(self, q_norm, k_norm, iq_norm, ik_norm):
        self.q_norm, self.k_norm, self.iq_norm, self.ik_norm = (t.float() for t in (q_norm, k_norm, iq_norm, ik_norm))

    @staticmethod
    def random(seed=0, scale=0.3):
        g = torch.Generator().manual_seed(seed)
        r = lambda n: torch.randn(n, generator=g) * scale  # noqa: E731
        return Weights(r(HD), r(HD), r(IXD), r(IXD))

    @staticmethod
    def from_checkpoint(layer: dict):
        """layer: Checkpoint.layer(idx) dict (keys relative to the layer)."""
        p = "self_attn."
        return Weights(
            layer[p + "q_norm.weight"],
            layer[p + "k_norm.weight"],
            layer[p + "indexer.q_layernorm.weight"],
            layer[p + "indexer.k_layernorm.weight"],
        )


class UserCache:
    """One user's per-layer, per-chip state (oracle form, unpaged):
    kv   [n, 512]  token t: k (normed + roped, 256) | v (256)   (store_dtype-rounded)
    kc   [cg, 128] complete groups' compressed keys             (store_dtype-rounded)
    tail [4, 128]  raw indexer keys of the incomplete group, slot = position % 4 (fp32; slots >= n % 4 unused)
    n = number of tokens in the cache (the next position)."""

    def __init__(self, kv, kc, tail, n):
        self.kv, self.kc, self.tail, self.n = kv, kc, tail, n


def compress(kraw4, gstart, w: Weights, store_dtype=torch.bfloat16):
    """kraw4 [..., 4, 128] raw keys of complete groups, gstart [...] group-start positions -> [..., 128]."""
    m = kraw4.float().mean(-2)
    c, s = rope_cos_sin(gstart)
    return rnd(rope(rms(m, w.ik_norm), c, s), store_dtype)


def prefill_user(k_raw, v, kix_raw, w: Weights, store_dtype=torch.bfloat16):
    """The PREFILL WRITER CONTRACT (per user, per QSA layer, per chip), for tokens 0..L-1:
    k_raw [L, 256] raw k_proj (KV head c // 2), v [L, 256], kix_raw [L, 128] raw indexer key ->
      kv[t]   = rope_t(rms(k_raw[t], 1 + k_norm)) | v[t]                       (bf16)
      kc[g]   = rope_{4g}(rms(mean(kix_raw[4g:4g+4]), 1 + k_layernorm)), g < L // 4   (bf16)
      tail[s] = kix_raw[4 (L // 4) + s] for s < L % 4                           (fp32; other slots: don't care)"""
    L = k_raw.shape[0]
    c, s = rope_cos_sin(torch.arange(L))
    k = rope(rms(k_raw, w.k_norm), c, s)
    kv = _kvr(rnd(torch.cat([k, v.float()], -1), store_dtype))
    cg = L // GROUP
    kc = compress(kix_raw[: cg * GROUP].reshape(cg, GROUP, IXD), torch.arange(cg) * GROUP, w, store_dtype)
    tail = torch.zeros(GROUP, IXD)
    tail[: L - cg * GROUP] = kix_raw[cg * GROUP :].float()
    return UserCache(kv, kc, tail, L)


def select_groups(scores, cg):
    """HF select_compression_indices on one query: scores [n_groups_alloc] fp32 (only [0, cg) valid) -> selected
    group ids (all of them when cg <= 512). Ties: HF's select_topk_indices(deterministic=True) order (stable
    descending sort = among equal scores the LOWER group index wins), which is also the device's rule. HF's default
    torch.topk breaks ties arbitrarily (CPU: partition order), so a tie at the 512th score is implementation-defined."""
    k = min(TOPK_G, cg)
    if k == 0:
        return torch.zeros(0, dtype=torch.long)
    return scores[:cg].sort(descending=True, stable=True).indices[:k]


def decode_step(x, caches, w: Weights, store_dtype=torch.bfloat16, sel_override=None):
    """One decode step for B users. x [B, 3200]; caches: list of UserCache (advanced in place: position n = the
    current token). sel_override: optional per-user selected group ids (None entries: own top-k), e.g. a device's
    selection that differs only at near-ties of the threshold. Returns out [B, 1024] fp32 and per-user extras: selected group ids, attended token ids (sorted),
    scores [cg], q (normed+roped, [4, 256]), q_idx [4, 128]."""
    B = x.shape[0]
    x = x.float()
    outs, extras = [], []
    for b in range(B):
        uc = caches[b]
        p = uc.n
        c, s = rope_cos_sin(torch.tensor(p))
        qg = x[b, Q0 : Q0 + 2048].reshape(NQ, 2 * HD)
        q, gate = qg[:, :HD], qg[:, HD:]
        q = rope(rms(q, w.q_norm), c, s)
        k = rope(rms(x[b, K0 : K0 + HD], w.k_norm), c, s)
        v = x[b, V0 : V0 + HD]
        uc.kv = torch.cat([uc.kv, _kvr(rnd(torch.cat([k, v]), store_dtype))[None]], 0)
        # indexer
        qi = rope(rms(x[b, IQ0 : IQ0 + NIX * IXD].reshape(NIX, IXD), w.iq_norm), c, s)
        uc.tail = uc.tail.clone()
        uc.tail[p % GROUP] = x[b, IK0 : IK0 + IXD]
        if p % GROUP == GROUP - 1:
            g = p // GROUP
            kc_new = compress(uc.tail[None], torch.tensor([GROUP * g]), w, store_dtype)
            uc.kc = torch.cat([uc.kc, kc_new], 0)
        uc.n = p + 1
        cg = uc.n // GROUP
        assert uc.kc.shape[0] == cg
        scores = (qi @ uc.kc.T).relu().sum(0) / math.sqrt(IXD) if cg > 0 else torch.zeros(0)
        sel = select_groups(scores, cg)
        if sel_override is not None and sel_override[b] is not None:
            sel = torch.as_tensor(sel_override[b], dtype=torch.long)
        toks = (sel[:, None] * GROUP + torch.arange(GROUP)).flatten()
        toks = torch.cat([toks, torch.arange(cg * GROUP, uc.n)]).sort().values
        kk, vv = uc.kv[toks, :HD], uc.kv[toks, HD:]
        att = torch.softmax((q @ kk.T) * SCALE, dim=-1, dtype=torch.float32)
        o = (att @ vv) * torch.sigmoid(gate)
        outs.append(o.reshape(-1))
        extras.append(dict(sel=sel, toks=toks, scores=scores, q=q, qi=qi, pos=p))
    return torch.stack(outs), extras


def make_inputs(B, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, XW, generator=g) * scale
