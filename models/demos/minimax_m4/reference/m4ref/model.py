"""Full-sequence (prefill) torch reference for MiniMax-M4. It follows the decode synthetic contract exactly.

Decode host math this mirrors (repos/tt-blaze-m4-dev @ 0a1f6bf388):
  - attention/O-proj: tests/blaze/fused_ops/minimax_m4/test_decoder_layer.py (rotate, softmax over selected tokens)
  - indexer:          blaze/models/minimax_m4/decoder/indexer.py (MiniMaxM4Indexer.step, select_index_blocks)
  - scores:           blaze/ops/m4_indexer_scores/op.py::golden
  - FFN:              tests/blaze/fused_ops/minimax_m4/test_ffn.py::_golden
  - KV quantization:  tests/.../test_attention.py::_cache_quantize (E4M3 by truncation, |x| < 2^-6 -> 0)

Running forward() on T+1 tokens gives, in the last row, what a decode step at position T must produce after
prefill(T). That identity is the prefill->decode check.

Everything here is in *logical* channel order: rope channels in split-half order, KV row = [rope64 | V192].
Use `device_order` (decode's rotary_permutation) to convert to decode's interleaved-pair layout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .config import M4Config
from .weights import SyntheticM4Weights


# ---------------------------------------------------------------- helpers
def yarn_inv_freq(cfg: M4Config, dim: int) -> torch.Tensor:
    """DeepseekV3YarnRotaryEmbedding inv_freq (mscale 1), float32, [dim/2]."""
    base = cfg.rope_theta

    def corr_dim(rot):
        return (dim * math.log(cfg.rope_orig_max / (rot * 2 * math.pi))) / (2 * math.log(base))

    low = max(math.floor(corr_dim(cfg.rope_beta_fast)), 0)
    high = min(math.ceil(corr_dim(cfg.rope_beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ar = torch.arange(0, dim, 2, dtype=torch.float32)
    freq_extra = 1.0 / (base ** (ar / dim))
    freq_inter = 1.0 / (cfg.rope_factor * base ** (ar / dim))
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    mask = 1.0 - ramp
    return freq_inter * (1 - mask) + freq_extra * mask


def rope_cos_sin(cfg: M4Config, dim: int, positions: torch.Tensor):
    """cos/sin [len(positions), dim/2] (= blaze's Meta-duplicated table [pos, ::2])."""
    freqs = positions.to(torch.float32)[:, None] * yarn_inv_freq(cfg, dim)[None, :]
    return freqs.cos(), freqs.sin()


def rope_split_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot: int) -> torch.Tensor:
    """x [..., D]; cos/sin broadcastable to [..., rot/2]. Rotates x[..., :rot] in split-half order."""
    h = rot // 2
    a, b = x[..., :h], x[..., h:rot]
    return torch.cat((a * cos - b * sin, b * cos + a * sin, x[..., rot:]), dim=-1)


def gemma_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + weight.float())).to(dt)


def rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def e4m3_truncate(x: torch.Tensor) -> torch.Tensor:
    """Decode's E4M3 cache quantization (truncate mantissa to 3 bits, flush |x| < 2^-6). Returns float32 values."""
    v = x.float().contiguous()
    t = (v.view(torch.int32) & ~((1 << 20) - 1)).view(torch.float32)
    return torch.where(v.abs() < 2**-6, torch.copysign(torch.zeros_like(v), v), t)


def rotary_permutation(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """Decode's device column order: split-half rope pairs -> adjacent pairs (blaze attention.py)."""
    half = rotary_dim // 2
    pairs = torch.arange(rotary_dim).reshape(2, half).T.flatten()
    return torch.cat((pairs, torch.arange(rotary_dim, head_dim)))


def device_order(x: torch.Tensor, rotary_dim: int = 64) -> torch.Tensor:
    return x[..., rotary_permutation(x.shape[-1], rotary_dim)]


# ---------------------------------------------------------------- outputs
@dataclass
class LayerOut:
    out: torch.Tensor  # [T, H] bf16, the residual after the FFN
    pre_ffn: torch.Tensor  # [T, H] bf16, after O-proj + residual (lookahead source for layer + 2)
    kv_rows: torch.Tensor  # [T, 256] float32 E4M3-truncated values, logical [rope64 split-half | V192]
    index_keys: torch.Tensor  # [T // 4, 128] bf16, logical split-half order
    pending_keys: torch.Tensor  # [T % 4, 128] float32 raw projected keys of the incomplete group (logical order)
    block_ids: torch.Tensor  # [T, 128] int64, decode order (ranked + forced [0, cur]), -1 padded
    router_ids: torch.Tensor | None = None  # [T, k]
    router_weights: torch.Tensor | None = None  # [T, k]
    stats: dict = field(default_factory=dict)


# ---------------------------------------------------------------- layer
class M4Reference:
    def __init__(self, cfg: M4Config, weights: SyntheticM4Weights, *, q_chunk: int = 128, score_chunk: int = 256):
        self.cfg, self.w = cfg, weights
        self.q_chunk, self.score_chunk = q_chunk, score_chunk

    # ---- indexer ----
    def index_keys(self, layer: int, x: torch.Tensor):
        """Raw keys, pooled + normed + roped compressed keys, pending tail."""
        c, iw = self.cfg, self.w.indexer(layer)
        T = x.shape[0]
        raw = x.float() @ iw["key"].float().T  # [T, 128] (no input norm, per the decode contract)
        G = T // c.pool_ratio
        groups = raw[: G * c.pool_ratio].reshape(G, c.pool_ratio, c.idx_dim)
        logits = (groups @ iw["pool_query"].float()) * c.idx_dim**-0.5  # [G, 4]
        pooled = (groups * logits.softmax(-1)[..., None]).sum(1)  # [G, 128]
        normed = gemma_norm(pooled, iw["k_norm"], c.eps)
        anchor = torch.arange(G) * c.pool_ratio  # the group's first position
        cos, sin = rope_cos_sin(c, c.idx_rotary_dim, anchor)
        keys = rope_split_half(normed, cos, sin, c.idx_rotary_dim).bfloat16()
        return keys, raw[G * c.pool_ratio :].clone(), logits

    def index_queries(self, layer: int, src: torch.Tensor) -> torch.Tensor:
        c, iw = self.cfg, self.w.indexer(layer)
        T = src.shape[0]
        q = (src.float() @ iw["query"].float().T).reshape(T, c.idx_heads, c.idx_dim)
        q = gemma_norm(q, iw["q_norm"], c.eps)
        cos, sin = rope_cos_sin(c, c.idx_rotary_dim, torch.arange(T))
        return rope_split_half(q, cos[:, None], sin[:, None], c.idx_rotary_dim)

    def block_scores(self, q: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """[T, nblocks] signed max over heads and the 4 keys of each block, x 128^-0.5. Not causal-masked."""
        c = self.cfg
        kpb = c.block // c.pool_ratio
        nb = keys.shape[0] // kpb
        kf = keys[: nb * kpb].float()
        out = []
        for s in range(0, q.shape[0], self.score_chunk):
            sc = (q[s : s + self.score_chunk] @ kf.T) * q.shape[-1] ** -0.5  # [t, 16, G]
            sc = sc.amax(1)
            out.append(sc.reshape(sc.shape[0], nb, kpb).amax(-1))
        return torch.cat(out) if out else q.new_zeros((0, nb))

    def select_blocks(self, scores: torch.Tensor) -> torch.Tensor:
        """Per token p: ranked top (topk - forced) of historical blocks 1..cur-1, then forced [0, cur]."""
        c = self.cfg
        assert c.init_blocks == 1 and c.local_blocks == 1
        T = scores.shape[0]
        ids = torch.full((T, c.topk_blocks), -1, dtype=torch.int64)
        cur = torch.arange(T) // c.block
        nb = scores.shape[1]
        b = torch.arange(nb)
        valid = (b[None, :] >= 1) & (b[None, :] < cur[:, None])
        masked = torch.where(valid, scores[:, :nb].float(), torch.full_like(scores[:, :nb].float(), -torch.inf))
        limit = c.topk_blocks - 2
        order = torch.sort(masked, dim=1, descending=True, stable=True).indices[:, :limit]
        for p in range(T):
            n = int(min(limit, max(int(cur[p]) - 1, 0)))
            row = order[p, :n].tolist()
            row += [0, int(cur[p])] if cur[p] > 0 else [0]
            ids[p, : len(row)] = torch.tensor(row)
        return ids

    # ---- attention ----
    def attention(self, layer: int, x: torch.Tensor, block_ids: torch.Tensor):
        c, aw = self.cfg, self.w.attention(layer)
        T = x.shape[0]
        xn = rms(x, c.eps) * aw["input_gain"]
        q = (xn @ aw["q"].float().T).reshape(T, c.n_heads, c.head_dim)
        kv = xn @ aw["kv"].float().T  # [T, 256]
        cos, sin = rope_cos_sin(c, c.rotary_dim, torch.arange(T))
        q = rope_split_half(rms(q, c.eps) * aw["q_gain"], cos[:, None], sin[:, None], c.rotary_dim)
        kv = rope_split_half(rms(kv, c.eps) * aw["kv_gain"], cos, sin, c.rotary_dim)
        kv_q = e4m3_truncate(kv)  # attention reads the cache, as decode does

        off = torch.arange(c.block)
        heads = torch.empty(T, c.n_heads, c.v_head_dim)
        for s in range(0, T, self.q_chunk):
            e = min(T, s + self.q_chunk)
            bid = block_ids[s:e]  # [t, 128]
            tok = (bid[..., None] * c.block + off).reshape(e - s, -1)  # [t, 2048]
            pos = torch.arange(s, e)[:, None]
            ok = (bid.repeat_interleave(c.block, 1) >= 0) & (tok <= pos)
            k = kv_q[tok.clamp(0, T - 1)]  # [t, 2048, 256]; masked entries are ignored
            logits = torch.einsum("thd,tkd->thk", q[s:e], k) * c.head_dim**-0.5
            logits = logits.masked_fill(~ok[:, None, :], -torch.inf)
            heads[s:e] = torch.einsum("thk,tkd->thd", logits.softmax(-1), k[..., c.rotary_dim :])
        attn = heads.reshape(T, -1) @ aw["o"].float().T
        return (attn + x.float()).bfloat16(), kv_q

    # ---- FFN ----
    def _swiglu(self, n, gate, up, down):
        c = self.cfg
        g = (n @ gate.float()).clamp(max=c.swiglu_limit)
        u = (n @ up.float()).clamp(-c.swiglu_limit, c.swiglu_limit)
        return ((g * torch.sigmoid(c.swiglu_alpha * g)) * (u + 1)) @ down.float()

    def ffn(self, layer: int, h: torch.Tensor):
        c = self.cfg
        n = rms(h, c.eps) * self.w.ffn_gamma(layer)
        if not c.is_moe(layer):
            return (self._swiglu(n, *self.w.ffn_expert(layer, "")) + h.float()).bfloat16(), None, None
        router, bias = self.w.router(layer)
        probs = torch.sigmoid(n @ router.float())
        ids = (probs + bias.float()).topk(c.topk_experts, dim=-1).indices
        picked = probs.gather(1, ids)
        wts = c.routed_scale * picked / picked.sum(-1, keepdim=True)
        out = self._swiglu(n, *self.w.ffn_expert(layer, "shared_"))
        for e in ids.unique().tolist():
            rows, slot = (ids == e).nonzero(as_tuple=True)
            out[rows] += self._swiglu(n[rows], *self.w.ffn_expert(layer, "routed_", e)) * wts[rows, slot][:, None]
        return (out + h.float()).bfloat16(), ids, wts

    # ---- one layer over the whole sequence ----
    @torch.no_grad()
    def layer(self, layer: int, x: torch.Tensor, lookahead: torch.Tensor | None) -> LayerOut:
        c = self.cfg
        x = x.bfloat16()
        src = x if c.query_source(layer) == layer else lookahead
        assert src is not None and src.shape == x.shape, "layers >= 2 need layer-2's pre-FFN residual"
        keys, pending, _ = self.index_keys(layer, x)
        scores = self.block_scores(self.index_queries(layer, src), keys)
        block_ids = self.select_blocks(scores)
        pre_ffn, kv_rows = self.attention(layer, x, block_ids)
        out, rid, rw = self.ffn(layer, pre_ffn)
        return LayerOut(out, pre_ffn, kv_rows, keys, pending, block_ids, rid, rw)

    @torch.no_grad()
    def forward_layers(self, x: torch.Tensor, layers: range, lookahead: dict[int, torch.Tensor] | None = None):
        """Run consecutive layers. `lookahead` supplies the pre-FFN rows of layers before layers.start."""
        pre = dict(lookahead or {})
        outs = {}
        for l in layers:
            o = self.layer(l, x, pre.get(self.cfg.query_source(l)))
            pre[l] = o.pre_ffn
            outs[l] = o
            x = o.out
        return x, outs

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.w.embedding()[tokens]

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return gemma_norm(x.float(), self.w.final_norm(), self.cfg.eps) @ self.w.lm_head().float().T
