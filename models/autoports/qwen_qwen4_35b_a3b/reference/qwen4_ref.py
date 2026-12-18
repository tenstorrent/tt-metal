#!/usr/bin/env python3
"""Pure-torch fp32 CPU reference for Qwen/Qwen4-35B-A3B (text path only).

This is the sole accuracy reference for the Tenstorrent port. It follows the
computation the checkpoint/config specify (see SPEC.md for the math and the
file:line provenance of every piece).

Design
  * Weights are read zero-copy from the bf16 safetensors via np.memmap (page
    cache, shared between processes, not private RSS). Dense (non-expert)
    weights are upcast to fp32 once per process and cached (~11 GB). Routed
    experts are upcast per expert at use. The 41 GB PLE n-gram table stays
    memory-mapped bf16; only the looked-up rows are read.
  * All math is fp32 (weights upcast, activations, states).
  * Explicit state objects: forward(tokens, state) continues from `state`, so
    one-shot prefill, chunked prefill and teacher-forced decode are the same
    call. decode(token, state) == forward([token], state).
  * Optional per-layer dumps (hyper-states, block inputs/outputs, router ids /
    weights) into a dict for golden files.

Usage
    from qwen4_ref import Qwen4Ref
    m = Qwen4Ref()                      # default checkpoint path
    st = m.new_state()
    logits = m.forward(tokens, st)      # [T, V] fp32 (logits_positions="all")
    nxt = m.decode(tok, st)             # [1, V]
"""

from __future__ import annotations

import json
import math
import os
import struct
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_CKPT = (
    "/home/vkovacevic/bringup-qwen4-p300/hf/hub/models--Qwen--Qwen4-35B-A3B/"
    "snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8"
)
LM = "model.language_model."

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------


@dataclass
class Cfg:
    vocab_size: int = 248320
    hidden: int = 2048
    n_layers: int = 40
    layer_types: list = field(default_factory=list)  # "linear_attention" | "qsa"
    eps: float = 1e-6
    hc: int = 4
    hc_lowrank: int = 256
    # attention (QSA layers)
    n_heads: int = 16
    n_kv: int = 2
    head_dim: int = 256
    rotary_dim: int = 64
    rope_theta: float = 1e7
    idx_heads: int = 4
    idx_dim: int = 128
    idx_budget: int = 2048
    idx_ratio: int = 4
    # GDN
    lk_heads: int = 16
    lv_heads: int = 32
    lk_dim: int = 128
    lv_dim: int = 128
    lconv: int = 4
    out_gate: str = "sigmoid"
    # MoE
    n_experts: int = 256
    topk: int = 8
    moe_inter: int = 512
    shared_inter: int = 512
    norm_topk: bool = True
    # PLE
    ple_layers: list = field(default_factory=list)  # 0-based layer indices
    ple_embed_dim: int = 2048
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ple_conv_k: int = 4
    eos: int = 248044

    @staticmethod
    def from_hf_text_config(tc: dict) -> "Cfg":
        lt = ["linear_attention" if t == "linear_attention" else "qsa" for t in tc["layer_types"]]
        # Resolution of "full_attention": transformers configuration_qwen4_exp.py:180-184
        # maps "full_attention" -> "qwen_sparse_attention" (QSA with indexer).
        for t in tc["layer_types"]:
            assert t in ("linear_attention", "full_attention", "qwen_sparse_attention", "indexed_attention"), t
        rp = tc.get("rope_parameters", {})
        head_dim = tc.get("head_dim", 256)
        prf = rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0))
        eos = tc["eos_token_id"]
        eos = eos[0] if isinstance(eos, list) else eos
        return Cfg(
            vocab_size=tc["vocab_size"],
            hidden=tc["hidden_size"],
            n_layers=tc["num_hidden_layers"],
            layer_types=lt,
            eps=tc["rms_norm_eps"],
            hc=tc["hc_count"],
            hc_lowrank=tc["hc_lowrank"],
            n_heads=tc["num_attention_heads"],
            n_kv=tc["num_key_value_heads"],
            head_dim=head_dim,
            rotary_dim=int(head_dim * prf),
            rope_theta=rp.get("rope_theta", 1e7),
            idx_heads=tc["indexer_n_heads"],
            idx_dim=tc["indexer_head_dim"],
            idx_budget=tc["indexer_budget"],
            idx_ratio=tc["indexer_compress_ratio"],
            lk_heads=tc["linear_num_key_heads"],
            lv_heads=tc["linear_num_value_heads"],
            lk_dim=tc["linear_key_head_dim"],
            lv_dim=tc["linear_value_head_dim"],
            lconv=tc["linear_conv_kernel_dim"],
            out_gate=tc.get("output_gate_type") or tc.get("hidden_act", "silu"),
            n_experts=tc["num_experts"],
            topk=tc["num_experts_per_tok"],
            moe_inter=tc["moe_intermediate_size"],
            shared_inter=tc["shared_expert_intermediate_size"],
            norm_topk=tc.get("norm_topk_prob", True),
            ple_layers=[i - 1 for i in sorted(set(tc.get("ple_layer_ids") or []))],
            ple_embed_dim=tc.get("ple_embed_dim") or tc["hidden_size"],
            ngram_size=tc["ngram_size"],
            heads_per_ngram=tc["heads_per_ngram"],
            ple_conv_k=tc["ple_conv_kernel_size"],
            eos=eos,
        )


# ----------------------------------------------------------------------------
# Weight providers
# ----------------------------------------------------------------------------

_NP_DT = {
    "BF16": (np.int16, torch.bfloat16),
    "F32": (np.float32, torch.float32),
    "I64": (np.int64, torch.int64),
    "F16": (np.float16, torch.float16),
    "I32": (np.int32, torch.int32),
}


class SafetensorsMMap:
    """Zero-copy tensors from a sharded safetensors checkpoint (np.memmap)."""

    def __init__(self, ckpt_dir: str):
        self.dir = ckpt_dir
        self.wmap = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
        self._files: dict = {}

    def _file(self, fname):
        if fname not in self._files:
            path = os.path.join(self.dir, fname)
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            self._files[fname] = (mm, header, 8 + n)
        return self._files[fname]

    def __contains__(self, name):
        return name in self.wmap

    def get(self, name: str) -> torch.Tensor:
        mm, header, base = self._file(self.wmap[name])
        meta = header[name]
        npdt, tdt = _NP_DT[meta["dtype"]]
        s, e = meta["data_offsets"]
        arr = mm[base + s : base + e].view(npdt).reshape(meta["shape"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = torch.from_numpy(arr)
        return t.view(tdt) if tdt == torch.bfloat16 else t


class DictWeights:
    """In-memory provider (used by the tiny-config HF cross-check)."""

    def __init__(self, d: dict):
        self.d = d

    def __contains__(self, name):
        return name in self.d

    def get(self, name):
        return self.d[name]


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------


@dataclass
class GDNState:
    conv: torch.Tensor  # [K-1, conv_dim] fp32: last K-1 pre-conv qkv rows (oldest first)
    rec: torch.Tensor  # [Hv, Dk, Dv] fp32 recurrent state


@dataclass
class QSAState:
    k: torch.Tensor  # [L, n_kv, head_dim] post-norm post-RoPE keys
    v: torch.Tensor  # [L, n_kv, head_dim]
    idx_raw: torch.Tensor  # [L, idx_dim] raw indexer keys (pre-norm, pre-RoPE)
    idx_comp: torch.Tensor  # [L//ratio, idx_dim] compressed keys (mean->norm->RoPE@block start)


@dataclass
class PLEState:
    conv: torch.Tensor  # [(K-1)*dil, hc*H] fp32: last 9 conv inputs (normed gated value), oldest first
    ctx: torch.Tensor  # [ngram_size-1] int64: last 2 token ids (EOS-padded at start)


@dataclass
class ModelState:
    pos: int
    layers: list  # per layer: GDNState | QSAState
    ple: dict  # layer idx -> PLEState
    tokens: list = field(default_factory=list)

    def clone(self) -> "ModelState":
        import copy

        return copy.deepcopy(self)


# ----------------------------------------------------------------------------
# Math helpers (all fp32)
# ----------------------------------------------------------------------------


def rmsnorm_1p(x, w, eps, group=None):
    """Gemma-style RMSNorm with (1 + w); optional grouping along last dim."""
    shp = x.shape
    if group is not None:
        x = x.reshape(*shp[:-1], shp[-1] // group, group)
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    y = y.reshape(shp)
    return y * (1.0 + w)


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def rope_cos_sin(pos: torch.Tensor, rotary_dim: int, theta: float):
    inv = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim))
    fr = pos.to(torch.float64)[:, None] * inv[None, :]
    emb = torch.cat([fr, fr], -1)
    return emb.cos().float(), emb.sin().float()  # [T, rotary_dim]


def apply_rope(x, cos, sin):
    """x [T, H, D]; NeoX rotate-half on the first rotary_dim dims."""
    r = cos.shape[-1]
    xr, xp = x[..., :r], x[..., r:]
    c, s = cos[:, None, :], sin[:, None, :]
    x1, x2 = xr[..., : r // 2], xr[..., r // 2 :]
    rot = torch.cat([-x2, x1], -1)
    return torch.cat([xr * c + rot * s, xp], -1)


def gdn_chunk(q, k, v, g, beta, state, chunk=64):
    """Chunked gated delta rule (same algorithm as HF torch_chunk_gated_delta_rule /
    FLA). q,k [T,H,Dk] already L2-normed and q scaled; v [T,H,Dv]; g,beta [T,H].
    state [H,Dk,Dv]. Returns out [T,H,Dv], new state."""
    T, H, Dk = k.shape
    Dv = v.shape[-1]
    pad = (chunk - T % chunk) % chunk
    q, k, v = [F.pad(x.transpose(0, 1), (0, 0, 0, pad)) for x in (q, k, v)]  # [H, Tp, D]
    beta = F.pad(beta.transpose(0, 1), (0, pad))
    g = F.pad(g.transpose(0, 1), (0, pad))
    Tp = T + pad
    n = Tp // chunk
    vb = v * beta[..., None]
    kb = k * beta[..., None]
    q, k, v, kb, vb = [x.reshape(H, n, chunk, x.shape[-1]) for x in (q, k, v, kb, vb)]
    g = g.reshape(H, n, chunk).cumsum(-1)
    mask_ud = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool), 0)
    decay = (g[..., :, None] - g[..., None, :]).tril().exp().tril()
    attn = -((kb @ k.transpose(-1, -2)) * decay).masked_fill(mask_ud, 0)
    for i in range(1, chunk):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row[..., None] * sub).sum(-2)
    attn = attn + torch.eye(chunk)
    vv = attn @ vb
    kcum = attn @ (kb * g.exp()[..., None])
    S = state.clone()
    out = torch.zeros_like(vv)
    mask_s = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool), 1)
    for i in range(n):
        qi, ki, vi = q[:, i], k[:, i], vv[:, i]
        a = (qi @ ki.transpose(-1, -2) * decay[:, i]).masked_fill(mask_s, 0)
        vnew = vi - kcum[:, i] @ S
        out[:, i] = (qi * g[:, i, :, None].exp()) @ S + a @ vnew
        S = (
            S * g[:, i, -1, None, None].exp()
            + (ki * (g[:, i, -1, None] - g[:, i]).exp()[..., None]).transpose(-1, -2) @ vnew
        )
    out = out.reshape(H, Tp, Dv)[:, :T].transpose(0, 1).contiguous()
    return out, S


def gdn_recurrent(q, k, v, g, beta, state):
    """Token-by-token gated delta rule; same args as gdn_chunk."""
    S = state.clone()
    outs = []
    for t in range(q.shape[0]):
        S = S * g[t].exp()[:, None, None]
        kv_mem = (S * k[t][:, :, None]).sum(-2)  # [H, Dv]
        delta = (v[t] - kv_mem) * beta[t][:, None]
        S = S + k[t][:, :, None] * delta[:, None, :]
        outs.append((S * q[t][:, :, None]).sum(-2))
    return torch.stack(outs, 0), S


# ----------------------------------------------------------------------------
# N-gram hashing (PLE)
# ----------------------------------------------------------------------------


def ngram_ids(
    tokens: torch.Tensor,
    ctx: torch.Tensor,
    mult: torch.Tensor,
    sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos: int,
    ngram_size: int,
    heads_per_ngram: int,
) -> torch.Tensor:
    """tokens [T] int64, ctx [ngram_size-1] int64 (previous tokens, EOS-padded).
    Returns ids [T, (ngram_size-1)*heads_per_ngram] int64 (global table rows).
    Semantics: HF modeling_qwen4_exp.py:1053-1114 == vLLM common/ops/ple.py:25-113."""
    hist = torch.cat([ctx.long(), tokens.long()])
    L = hist.numel()
    posn = torch.arange(L)
    eos_pos = torch.where(hist == eos, posn, torch.full_like(posn, -1))
    prev_eos_incl = torch.cummax(eos_pos, 0).values
    prev_eos = torch.cat([torch.tensor([-1]), prev_eos_incl[:-1]])
    pos_in_seg = posn - prev_eos - 1
    shifted = [hist]
    for s in range(1, ngram_size):
        src = posn - s
        sh = hist[src.clamp_min(0)]
        valid = (src >= 0) & (pos_in_seg >= s)
        shifted.append(torch.where(valid, sh, torch.full_like(sh, eos)))
    blocks = []
    for n in range(2, ngram_size + 1):
        a = (n - 2) * heads_per_ngram
        mixed = shifted[0] * mult[0]  # int64, wraps mod 2^64
        for i in range(1, n):
            mixed = torch.bitwise_xor(mixed, shifted[i] * mult[i])
        ids = (
            torch.remainder(mixed[:, None], sizes[a : a + heads_per_ngram][None, :])
            + offsets[a : a + heads_per_ngram][None, :]
        )
        blocks.append(ids)
    return torch.cat(blocks, -1)[ctx.numel() :]


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------


class Qwen4Ref:
    def __init__(
        self,
        ckpt_dir: str = DEFAULT_CKPT,
        weights=None,
        cfg: Cfg | None = None,
        cache_dense: bool = True,
        threads: int = 12,
        prefix: str = LM,
        attn_q_chunk: int = 256,
        gdn_chunk_size: int = 64,
    ):
        torch.set_num_threads(threads)
        if cfg is None:
            tc = json.load(open(os.path.join(ckpt_dir, "config.json")))
            tc = tc.get("text_config", tc)
            cfg = Cfg.from_hf_text_config(tc)
        self.cfg = cfg
        self.w = weights if weights is not None else SafetensorsMMap(ckpt_dir)
        self.p = prefix
        self.cache_dense = cache_dense
        self._cache: dict = {}
        self.attn_q_chunk = attn_q_chunk
        self.gdn_chunk_size = gdn_chunk_size
        self._ple_tables: dict = {}
        self.lm_head_name = "lm_head.weight"

    # -- weights ---------------------------------------------------------
    def W(self, name: str) -> torch.Tensor:
        """fp32 dense weight (cached)."""
        full = self.p + name if not name.startswith("lm_head") else name
        if full in self._cache:
            return self._cache[full]
        t = self.w.get(full).float()
        if self.cache_dense:
            self._cache[full] = t
        return t

    def raw(self, name):
        full = self.p + name if not name.startswith("lm_head") else name
        return self.w.get(full)

    # -- state -----------------------------------------------------------
    def new_state(self) -> ModelState:
        c = self.cfg
        layers = []
        for lt in c.layer_types:
            if lt == "linear_attention":
                cd = 2 * c.lk_heads * c.lk_dim + c.lv_heads * c.lv_dim
                layers.append(
                    GDNState(conv=torch.zeros(c.lconv - 1, cd), rec=torch.zeros(c.lv_heads, c.lk_dim, c.lv_dim))
                )
            else:
                layers.append(
                    QSAState(
                        k=torch.zeros(0, c.n_kv, c.head_dim),
                        v=torch.zeros(0, c.n_kv, c.head_dim),
                        idx_raw=torch.zeros(0, c.idx_dim),
                        idx_comp=torch.zeros(0, c.idx_dim),
                    )
                )
        ple = {}
        for li in c.ple_layers:
            ple[li] = PLEState(
                conv=torch.zeros((c.ple_conv_k - 1) * c.ngram_size, c.hc * c.hidden),
                ctx=torch.full((c.ngram_size - 1,), c.eos, dtype=torch.long),
            )
        return ModelState(pos=0, layers=layers, ple=ple)

    # -- hyper-connection --------------------------------------------------
    def hc_mix(self, pfx, h, with_inject=True):
        c = self.cfg
        T = h.shape[0]
        xn = rmsnorm_1p(h, self.W(pfx + "hc_norm.weight"), c.eps, group=c.hidden)
        g = F.silu(xn @ self.W(pfx + "input_mix_weight_down.weight").T / c.hc)
        g = torch.sigmoid(g @ self.W(pfx + "input_mix_weight_up.weight").T).view(T, c.hc, c.hidden)
        mixed = (g * xn.view(T, c.hc, c.hidden)).mean(1)
        inj = None
        if with_inject:
            inj = 2.0 * torch.sigmoid(xn @ self.W(pfx + "block_inject_weight.weight").T / c.hc)  # [T, hc]
        return mixed, inj

    def hc_combine(self, h, out, inj):
        c = self.cfg
        T = h.shape[0]
        return (h.view(T, c.hc, c.hidden) + out[:, None, :] * inj[:, :, None]).reshape(T, c.hc * c.hidden)

    # -- PLE ---------------------------------------------------------------
    def _ple_meta(self, li):
        if li not in self._ple_tables:
            c = self.cfg
            pf = f"layers.{li}.ple.ple_embedding."
            mult = self.raw(pf + "layer_multipliers").clone().long()
            sizes = self.raw(pf + "ngram_heads_vocab_sizes").clone().long()
            offs = self.raw(pf + "ngram_heads_offsets").clone().long()
            if (self.p + pf + "ngram_embedding.weight") in self.w:
                shards = [self.raw(pf + "ngram_embedding.weight")]
            else:
                shards, i = [], 0
                while (self.p + pf + f"ngram_embedding.shard_{i}.weight") in self.w:
                    shards.append(self.raw(pf + f"ngram_embedding.shard_{i}.weight"))
                    i += 1
            self._ple_tables[li] = (mult, sizes, offs, shards, shards[0].shape[0])
        return self._ple_tables[li]

    def ple_lookup(self, li, ids):
        _, _, _, shards, ssz = self._ple_meta(li)
        flat = ids.reshape(-1)
        out = torch.empty(flat.numel(), shards[0].shape[1])
        sh = flat // ssz
        loc = flat % ssz
        for s in torch.unique(sh).tolist():
            m = sh == s
            out[m] = shards[s][loc[m]].float()
        return out.view(*ids.shape, -1)

    def ple(self, li, h, tokens, st: PLEState, dump=None):
        c = self.cfg
        T = h.shape[0]
        pf = f"layers.{li}.ple."
        mult, sizes, offs, _, _ = self._ple_meta(li)
        ids = ngram_ids(tokens, st.ctx, mult, sizes, offs, c.eos, c.ngram_size, c.heads_per_ngram)
        emb = self.ple_lookup(li, ids).reshape(T, -1)  # [T, ple_embed_dim]
        key = emb @ self.W(pf + "key_proj.weight").T  # [T, hc*H]
        val = emb @ self.W(pf + "value_proj.weight").T  # [T, H]
        kn = rmsnorm_1p(key, self.W(pf + "norm_key.weight"), c.eps, group=c.hidden).view(T, c.hc, c.hidden)
        qn = rmsnorm_1p(h, self.W(pf + "norm_query.weight"), c.eps, group=c.hidden).view(T, c.hc, c.hidden)
        d = (kn * qn).sum(-1) / math.sqrt(c.hidden)  # [T, hc]
        gate = d.abs().clamp_min(1e-6).sqrt() * d.sign()
        gv = (torch.sigmoid(gate)[..., None] * val[:, None, :]).reshape(T, c.hc * c.hidden)
        cin = rmsnorm_1p(gv, self.W(pf + "norm_conv.weight"), c.eps, group=c.hidden)
        hist = torch.cat([st.conv, cin], 0)  # [9+T, C]
        w = self.W(pf + "conv1d.weight")[:, 0, :]  # [C, K]
        dil = c.ngram_size
        S = st.conv.shape[0]
        conv = torch.zeros(T, hist.shape[1])
        for kk in range(c.ple_conv_k):
            conv += w[:, kk][None, :] * hist[kk * dil : kk * dil + T]
        conv = F.silu(conv)
        out = h + gv + conv
        st.conv = hist[-S:].clone()
        st.ctx = torch.cat([st.ctx, tokens.long()])[-(c.ngram_size - 1) :].clone()
        if dump is not None:
            dump[f"L{li}.ple_ngram_ids"] = ids.clone()
            dump[f"L{li}.ple_out_hyper"] = out
        return out

    # -- GDN ---------------------------------------------------------------
    def gdn(self, li, x, st: GDNState, force_chunk=False):
        c = self.cfg
        T = x.shape[0]
        pf = f"layers.{li}.linear_attn."
        qkv = x @ self.W(pf + "in_proj_qkv.weight").T
        z = (x @ self.W(pf + "in_proj_z.weight").T).view(T, c.lv_heads, c.lv_dim)
        b = x @ self.W(pf + "in_proj_b.weight").T
        a = x @ self.W(pf + "in_proj_a.weight").T
        hist = torch.cat([st.conv, qkv], 0)  # [K-1+T, C]
        w = self.W(pf + "conv1d.weight")[:, 0, :]  # [C, K]
        conv = torch.zeros_like(qkv)
        for kk in range(c.lconv):
            conv += w[:, kk][None, :] * hist[kk : kk + T]
        st.conv = hist[-(c.lconv - 1) :].clone()
        conv = F.silu(conv)
        kd = c.lk_heads * c.lk_dim
        q, k, v = conv.split([kd, kd, c.lv_heads * c.lv_dim], -1)
        q = l2norm(q.view(T, c.lk_heads, c.lk_dim))
        k = l2norm(k.view(T, c.lk_heads, c.lk_dim))
        v = v.view(T, c.lv_heads, c.lv_dim)
        rep = c.lv_heads // c.lk_heads
        q = q.repeat_interleave(rep, 1) * (c.lk_dim**-0.5)
        k = k.repeat_interleave(rep, 1)
        beta = torch.sigmoid(b)
        g = -self.W(pf + "A_log").exp() * F.softplus(a + self.W(pf + "dt_bias"))
        if T == 1 and not force_chunk:
            o, S = gdn_recurrent(q, k, v, g, beta, st.rec)
        else:
            o, S = gdn_chunk(q, k, v, g, beta, st.rec, self.gdn_chunk_size)
        st.rec = S
        nw = self.W(pf + "norm.weight")
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + c.eps) * nw
        act = torch.sigmoid if c.out_gate == "sigmoid" else F.silu
        o = o * act(z)
        return o.reshape(T, -1) @ self.W(pf + "out_proj.weight").T

    # -- QSA ---------------------------------------------------------------
    def qsa(self, li, x, st: QSAState, pos0, dump=None):
        c = self.cfg
        T = x.shape[0]
        pf = f"layers.{li}.self_attn."
        pos = torch.arange(pos0, pos0 + T)
        cos, sin = rope_cos_sin(pos, c.rotary_dim, c.rope_theta)
        qg = (x @ self.W(pf + "q_proj.weight").T).view(T, c.n_heads, 2 * c.head_dim)
        q, gate = qg[..., : c.head_dim], qg[..., c.head_dim :].reshape(T, -1)
        q = rmsnorm_1p(q, self.W(pf + "q_norm.weight"), c.eps)
        k = rmsnorm_1p(
            (x @ self.W(pf + "k_proj.weight").T).view(T, c.n_kv, c.head_dim), self.W(pf + "k_norm.weight"), c.eps
        )
        v = (x @ self.W(pf + "v_proj.weight").T).view(T, c.n_kv, c.head_dim)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        st.k = torch.cat([st.k, k], 0)
        st.v = torch.cat([st.v, v], 0)
        # indexer
        iqk = x @ self.W(pf + "indexer.index_qk_proj.weight").T
        iq, rk = iqk.split([c.idx_heads * c.idx_dim, c.idx_dim], -1)
        iq = apply_rope(
            rmsnorm_1p(iq.view(T, c.idx_heads, c.idx_dim), self.W(pf + "indexer.q_layernorm.weight"), c.eps), cos, sin
        )
        st.idx_raw = torch.cat([st.idx_raw, rk], 0)
        L = st.k.shape[0]
        R = c.idx_ratio
        nb_have, nb_new = st.idx_comp.shape[0], L // R
        if nb_new > nb_have:
            blk = st.idx_raw[nb_have * R : nb_new * R].view(nb_new - nb_have, R, c.idx_dim).mean(1)
            blk = rmsnorm_1p(blk, self.W(pf + "indexer.k_layernorm.weight"), c.eps)
            bpos = torch.arange(nb_have, nb_new) * R
            bc, bs = rope_cos_sin(bpos, c.rotary_dim, c.rope_theta)
            blk = apply_rope(blk[:, None, :], bc, bs)[:, 0]
            st.idx_comp = torch.cat([st.idx_comp, blk], 0)
        block_topk = c.idx_budget // R
        scale = c.head_dim**-0.5
        G = c.n_heads // c.n_kv
        out = torch.empty(T, c.n_heads, c.head_dim)
        nsparse = 0
        for s in range(0, T, self.attn_q_chunk):
            e = min(T, s + self.attn_q_chunk)
            p = pos[s:e]
            Lc = int(p[-1]) + 1
            allowed = torch.arange(Lc)[None, :] <= p[:, None]  # causal [Q, Lc]
            nb = (p + 1) // R
            sp = nb > block_topk
            if sp.any():
                nsparse += int(sp.sum())
                NB = int(nb.max())
                C = st.idx_comp[:NB]
                sc = torch.relu(torch.einsum("qhd,bd->qhb", iq[s:e][sp], C)).sum(1) / math.sqrt(c.idx_dim)
                sc = sc.masked_fill(torch.arange(NB)[None, :] >= nb[sp][:, None], float("-inf"))
                top = sc.topk(block_topk, -1).indices
                bm = torch.zeros(int(sp.sum()), NB, dtype=torch.bool).scatter_(1, top, True)
                tm = torch.zeros(int(sp.sum()), Lc, dtype=torch.bool)
                tm[:, : NB * R] = bm.repeat_interleave(R, 1)
                tail = torch.arange(Lc)[None, :] >= (nb[sp] * R)[:, None]
                allowed[sp] = allowed[sp] & (tm | tail)
                if dump is not None:
                    dump.setdefault(f"L{li}.qsa_selected_blocks", []).append(
                        (p[sp].clone(), top.sort(-1).values.to(torch.int32))
                    )
            qq = q[s:e].view(e - s, c.n_kv, G, c.head_dim)
            Kc, Vc = st.k[:Lc], st.v[:Lc]
            sc = torch.einsum("qkgd,lkd->kgql", qq, Kc) * scale  # [kv, G, Q, L]
            sc = sc.masked_fill(~allowed[None, None], float("-inf"))
            pr = torch.softmax(sc, -1)
            o = torch.einsum("kgql,lkd->qkgd", pr, Vc)
            out[s:e] = o.reshape(e - s, c.n_heads, c.head_dim)
        o = out.reshape(T, -1) * torch.sigmoid(gate)
        if dump is not None:
            dump[f"L{li}.qsa_num_sparse_queries"] = nsparse
        return o @ self.W(pf + "o_proj.weight").T

    # -- MoE ---------------------------------------------------------------
    def moe(self, li, x, dump=None):
        c = self.cfg
        pf = f"layers.{li}.mlp."
        rl = x @ self.W(pf + "gate.weight").T
        probs = torch.softmax(rl, -1)
        topv, topi = probs.topk(c.topk, -1)
        if c.norm_topk:
            topv = topv / topv.sum(-1, keepdim=True)
        sh = (
            F.silu(x @ self.W(pf + "shared_expert.gate_proj.weight").T)
            * (x @ self.W(pf + "shared_expert.up_proj.weight").T)
        ) @ self.W(pf + "shared_expert.down_proj.weight").T
        sh = sh * torch.sigmoid(x @ self.W(pf + "shared_expert_gate.weight").T)
        gu = self.raw(pf + "experts.gate_up_proj")  # [E, 2I, H] bf16 mmap
        dn = self.raw(pf + "experts.down_proj")  # [E, H, I]
        out = torch.zeros_like(x)
        for e in torch.unique(topi).tolist():
            tok, slot = torch.where(topi == e)
            hgu = x[tok] @ gu[e].float().T
            g_, u_ = hgu.chunk(2, -1)
            y = (F.silu(g_) * u_) @ dn[e].float().T
            out.index_add_(0, tok, y * topv[tok, slot, None])
        if dump is not None:
            dump[f"L{li}.router_ids"] = topi.to(torch.int32)
            dump[f"L{li}.router_weights"] = topv.clone()
            dump[f"L{li}.router_logits"] = rl.clone()
            dump[f"L{li}.moe_shared_out"] = sh.clone()
        return out + sh

    # -- full forward --------------------------------------------------------
    def embed(self, tokens):
        return self.raw("embed_tokens.weight")[tokens].float()

    def forward(
        self,
        tokens,
        state: ModelState,
        dump: dict | None = None,
        logits_positions="all",
        force_chunk_gdn=False,
        return_hidden=False,
    ):
        """tokens: 1-D LongTensor (new tokens continuing `state`). Mutates state.
        logits_positions: "all" | "last" | "none" | list/1-D tensor of indices into tokens."""
        c = self.cfg
        tokens = torch.as_tensor(tokens, dtype=torch.long).reshape(-1)
        T = tokens.numel()
        pos0 = state.pos
        with torch.no_grad():
            h = self.embed(tokens).repeat(1, c.hc)  # [T, hc*H]
            for li in range(c.n_layers):
                if dump is not None:
                    dump[f"L{li}.in_hyper"] = h
                if li in state.ple:
                    h = self.ple(li, h, tokens, state.ple[li], dump)
                xa, inj = self.hc_mix(f"layers.{li}.attn_hyper_connection.", h)
                if c.layer_types[li] == "linear_attention":
                    ya = self.gdn(li, xa, state.layers[li], force_chunk=force_chunk_gdn)
                else:
                    ya = self.qsa(li, xa, state.layers[li], pos0, dump)
                h = self.hc_combine(h, ya, inj)
                xm, inj = self.hc_mix(f"layers.{li}.mlp_hyper_connection.", h)
                ym = self.moe(li, xm, dump)
                if dump is not None:
                    dump[f"L{li}.attn_in"] = xa
                    dump[f"L{li}.attn_out"] = ya
                    dump[f"L{li}.mid_hyper"] = h
                    dump[f"L{li}.moe_in"] = xm
                    dump[f"L{li}.moe_out"] = ym
                h = self.hc_combine(h, ym, inj)
            if dump is not None:
                dump["final_hyper"] = h
            state.pos += T
            state.tokens.extend(tokens.tolist())
            if logits_positions == "none":
                return None
            if logits_positions == "last":
                sel = torch.tensor([T - 1])
            elif logits_positions == "all":
                sel = torch.arange(T)
            else:
                sel = torch.as_tensor(logits_positions, dtype=torch.long)
            hs, _ = self.hc_mix("hyper_connection_mixer.", h[sel], with_inject=False)
            if dump is not None:
                dump["final_mixed"] = hs
            logits = hs @ self.W("lm_head.weight").T
            if return_hidden:
                return logits, hs
            return logits

    def prefill(self, tokens, state=None, **kw):
        if state is None:
            state = self.new_state()
        return self.forward(tokens, state, **kw), state

    def decode(self, token, state, **kw):
        return self.forward(torch.tensor([int(token)]), state, **kw)


def load_tokenizer(ckpt_dir=DEFAULT_CKPT):
    import logging

    from transformers import AutoTokenizer

    logging.getLogger("transformers").setLevel(logging.ERROR)
    return AutoTokenizer.from_pretrained(ckpt_dir, trust_remote_code=True)


def chat_ids(tok, messages, add_generation_prompt=True, **kw):
    ids = tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=True, **kw)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)
