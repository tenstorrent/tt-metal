"""CPU fp32 reference for mistralai/NemoChonk-Nano-95B-A7B-Preview (text path).

Pure PyTorch, no ttnn. Implements doc/ARCH.md exactly. Weights stay in their stored form (mmapped safetensors) and are
dequantized on use: dense (non-expert) weights are dequantized once per block to fp32 and cached (~20 GB in total),
routed experts are dequantized per expert, per use, from the packed MXFP4 bytes.

Usage:
    m = Reference()                       # weights="deployed", fp32 activations
    st = m.new_state()
    logits = m.forward(ids, st)           # prefill (any chunk; continues from st)
    logits = m.forward([next_id], st)     # one decode step

Options (RefOptions):
    weights      "deployed": BF16+qscale linears rounded to MXFP8 exactly as the fork loads them (default);
                 "bf16": use the stored BF16 values as they are.
    act_quant    apply the deployed activation fake-quant (MXFP8 1x32 dynamic act quant at every MXFP8 linear and the
                 routed experts (SM100 w4a8 path), FP8 indexer q/k). Default False = fp32 activations.
    kv_fp8       store MQA K/V as fp8_ds_mla (e4m3, pow2 scale per 128). Default False (the fork's default).
    act_bf16     round every activation entering a matmul to bf16 (device emulation).
    gdp_state_bf16  round the GDP recurrent state to bf16 after every token (state stored in bf16).
    dense_xform  callable(category, name, W_fp32[out,in]) -> W, applied to dense weights after dequant.
    expert_xform callable(W1[4096,768], W2[768,4096]) -> (W1, W2), applied to each dequantized routed expert.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F
from safetensors import safe_open

CKPT = os.environ.get(
    "NEMOCHONK_CKPT",
    "/home/ttuser/bringup-nemochonk-claude/hf/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/"
    "734979ee6f2e51b194a223139ce58b00f7a6dde2",
)

D = 3072
NS = 3  # residual streams
EPS = 1e-5
# GDP
G_H, G_K, G_V, G_U = 24, 128, 64, 3
G_QD, G_KD, G_VD = G_H * G_K, G_H * G_U * G_K, G_H * G_U * G_V
G_C = G_QD + G_KD + G_VD  # 16896 conv channels
# MQA
A_H, A_D = 16, 256
I_H, I_D, I_TOPK, I_EPS = 4, 128, 2048, 1e-6
# MoE
E_N, E_K, E_HID, E_LAT, E_SCALE = 512, 10, 4096, 768, 3.16
CLAMP = 16.0
MAX_FORGET = 0.1
PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
# byte -> (low nibble value, high nibble value): even element in the low nibble
_LUT2 = torch.stack([E2M1[torch.arange(256) & 0xF], E2M1[torch.arange(256) >> 4]], dim=-1)  # [256, 2]


def parse_blocks(pattern: str = PATTERN):
    """[(mixer 'M'|'*', mixer_sublayer, ffn None|'-'|'E', ffn_sublayer)] for the 40 blocks."""
    blocks = []
    for i, c in enumerate(pattern):
        if c in "M*":
            blocks.append([c, i, None, None])
        else:
            blocks[-1][2], blocks[-1][3] = c, i
    return [tuple(b) for b in blocks]


BLOCKS = parse_blocks()
N_BLOCKS = len(BLOCKS)


# ----------------------------------------------------------------------------- numerics helpers
def rmsnorm(x, w, eps=EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def layernorm(x, w, b, eps):
    mu = x.mean(-1, keepdim=True)
    var = (x - mu).pow(2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + eps) * w + b


def relu2c(x):
    return torch.relu(CLAMP * torch.tanh(x / CLAMP)).square()


def pow2_ceil_scale(amax, fp8_max=448.0, floor=None):
    amax = amax.clamp_min(torch.finfo(torch.float32).tiny if floor is None else floor)
    return torch.exp2(torch.ceil(torch.log2(amax / fp8_max)))


def fp8_qdq_groups(x, group, floor=None):
    """e4m3 quant-dequant with a power-of-two (ue8m0, rounded up) scale per `group` elements of the last dim."""
    shp = x.shape
    xg = x.reshape(*shp[:-1], shp[-1] // group, group)
    s = pow2_ceil_scale(xg.abs().amax(-1, keepdim=True), floor=floor)
    q = (xg / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * s).reshape(shp)


def mxfp8_act(x):
    return fp8_qdq_groups(x, 32)


def dequant_mxfp8_weight(w_bf16, qscale):
    """The fork's load path: W_fp8 = e4m3(clamp(W/s, +-448)), deployed W = W_fp8 * s (N/model.py:152-181)."""
    m, n = qscale.shape
    w = w_bf16.float().view(m, w_bf16.shape[0] // m, n, w_bf16.shape[1] // n)
    s = qscale.float().view(m, 1, n, 1)
    q = (w / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * s).reshape(w_bf16.shape)


def dequant_mxfp4(packed_u8, scale_u8):
    """[N, K/2] uint8 (even element low nibble) + [N, K/32] e8m0 -> fp32 [N, K]."""
    vals = _LUT2[packed_u8.long()]  # [N, K/2, 2]
    n = packed_u8.shape[0]
    vals = vals.view(n, scale_u8.shape[1], 32)
    sc = torch.exp2(scale_u8.float() - 127.0).unsqueeze(-1)
    return (vals * sc).view(n, -1)


# ----------------------------------------------------------------------------- checkpoint
class Checkpoint:
    def __init__(self, path: str = CKPT):
        self.path = path
        self.params = json.load(open(os.path.join(path, "params.json")))
        assert self.params["hybrid_layer_pattern"] == PATTERN
        wm = json.load(open(os.path.join(path, "consolidated.safetensors.index.json")))["weight_map"]
        self.weight_map = wm
        self._handles = {f: safe_open(os.path.join(path, f), "pt") for f in sorted(set(wm.values()))}

    def has(self, name):
        return name in self.weight_map

    def get(self, name) -> torch.Tensor:
        return self._handles[self.weight_map[name]].get_tensor(name)


# ----------------------------------------------------------------------------- options/state
@dataclass
class RefOptions:
    weights: str = "deployed"
    act_quant: bool = False
    kv_fp8: bool = False
    act_bf16: bool = False
    gdp_state_bf16: bool = False
    dense_xform: Callable | None = None
    expert_xform: Callable | None = None
    q_chunk: int = 512  # query chunk for the MQA/indexer score matrices


@dataclass
class State:
    pos: int = 0
    gdp_S: dict = field(default_factory=dict)  # block -> [24, 64, 128] fp32
    gdp_conv: dict = field(default_factory=dict)  # block -> [3, 16896] raw qkv history
    kv_K: dict = field(default_factory=dict)  # block -> [L, 256]
    kv_V: dict = field(default_factory=dict)
    idx_K: dict = field(default_factory=dict)  # block -> [L, 128] (normed indexer keys, as stored)

    def clone(self) -> "State":
        c = State(pos=self.pos)
        for name in ("gdp_S", "gdp_conv", "kv_K", "kv_V", "idx_K"):
            setattr(c, name, {k: v.clone() for k, v in getattr(self, name).items()})
        return c


class Capture:
    """Records named fp32 tensors; `prefix` is set per block by the model."""

    def __init__(self, names: set[str] | None = None):
        self.data: dict[str, torch.Tensor] = {}
        self.prefix = ""
        self.names = names

    def __call__(self, name, t):
        if self.names is not None and name not in self.names:
            return
        self.data[self.prefix + name] = t.detach().float().clone()


# ----------------------------------------------------------------------------- model
_MX_CATS = {"mqa", "indexer_q", "dense_ffn", "shared"}  # MXFP8 linears (act quant applies)


class Reference:
    def __init__(self, opts: RefOptions | None = None, ckpt: Checkpoint | None = None, threads: int | None = None):
        torch.set_num_threads(threads or int(os.environ.get("REF_THREADS", "12")))
        self.opts = opts or RefOptions()
        self.ck = ckpt or Checkpoint()
        self.sub2block = []
        b = -1
        for c in PATTERN:
            if c in "M*":
                b += 1
            self.sub2block.append(b)
        self._block_w: dict[int, dict] = {}
        self._ecache: dict[int, tuple] = {}  # dequantized experts of the block last used (per-block cache)
        self._ecache_prefix = None
        self.cache_experts = False  # set True for layer-major multi-sequence runs (<= 12.8 GB per block)
        self._emb = self.ck.get("tok_embeddings.weight")  # bf16, gathered per token
        self._head = None
        self.final_norm = self.ck.get("norm.weight").float()
        self.readout = self.ck.get("wide_residual_readout.read_logit").float()

    # ---- weights
    def _names_of_block(self, b):
        subs = [i for i, bb in enumerate(self.sub2block) if bb == b]
        return [n for n in self.ck.weight_map if (m := re.match(r"layers\.(\d+)\.", n)) and int(m.group(1)) in subs]

    def _dense(self, name, cat):
        w = self.ck.get(name + ".weight")
        qs = name + ".qscale_weight"
        if self.ck.has(qs) and self.opts.weights == "deployed":
            w = dequant_mxfp8_weight(w, self.ck.get(qs))
        else:
            w = w.float()
        if self.opts.dense_xform is not None:
            w = self.opts.dense_xform(cat, name, w)
        return w

    def block_weights(self, b):
        if b in self._block_w:
            return self._block_w[b]
        mix, ms, ffn, fs = BLOCKS[b]
        P = f"layers.{ms}."
        W = {}
        g = lambda n: self.ck.get(n).float()  # noqa: E731
        W["attn_read"] = g(P + "attention_connection.reader.read_logit")
        W["attn_write"] = g(P + "attention_connection.writer.write_logit")
        W["attn_ret"] = g(P + "attention_connection.writer.discount.retention_logit")
        W["attn_norm"] = g(P + "attention_norm.weight")
        A = P + "attention."
        if mix == "M":
            W["wqkv"] = torch.cat([self._dense(A + "wq", "gdp"), self._dense(A + "wk", "gdp"), self._dense(A + "wv", "gdp")])
            W["wgate"] = self._dense(A + "wo_gate", "gdp")
            W["wdecay"] = self._dense(A + "w_decay", "gdp")
            W["wbeta"] = self._dense(A + "w_beta", "gdp")
            W["conv"] = torch.cat([g(A + "q_conv1d.weight"), g(A + "k_conv1d.weight"), g(A + "v_conv1d.weight")])
            W["A_log"] = g(A + "decay.A_log")
            W["dt_bias"] = g(A + "decay.dt_bias")
            W["o_norm"] = g(A + "o_norm.weight")
            W["wo"] = self._dense(A + "wo", "gdp")
        else:
            W["wq"] = self._dense(A + "wq", "mqa")
            W["wk"] = self._dense(A + "wk", "mqa")
            W["wv"] = self._dense(A + "wv", "mqa")
            W["wo"] = self._dense(A + "wo", "mqa")
            I = A + "indexer."
            W["i_qn_w"], W["i_qn_b"] = g(I + "q_input_norm.weight"), g(I + "q_input_norm.bias")
            W["i_wq"] = self._dense(I + "wq_b", "indexer_q")
            W["i_wk"] = self._dense(I + "wk", "indexer_kw")
            W["i_ww"] = self._dense(I + "weights_proj", "indexer_kw")
            W["i_kn_w"], W["i_kn_b"] = g(I + "k_norm.weight"), g(I + "k_norm.bias")
        if ffn is not None:
            FP = f"layers.{ms if ffn == 'E' else fs}."
            W["ffn_read"] = g(FP + "ffn_connection.reader.read_logit")
            W["ffn_write"] = g(FP + "ffn_connection.writer.write_logit")
            W["ffn_ret"] = g(FP + "ffn_connection.writer.discount.retention_logit")
            W["ffn_norm"] = g(FP + "ffn_norm.weight")
            if ffn == "-":
                W["w1"] = self._dense(FP + "ffn.ffn.w1", "dense_ffn")
                W["w2"] = self._dense(FP + "ffn.ffn.w2", "dense_ffn")
            else:
                W["sc_read"] = g(FP + "shortcut_moe_reader.read_logit")
                W["sc_norm"] = g(FP + "shortcut_moe_pre_norm.weight")
                W["gate"] = self._dense(FP + "gate", "gate")
                W["router_bias"] = g(FP + "router_biases")
                W["down"] = self._dense(FP + "routed_expert_down_proj", "latent")
                W["up"] = self._dense(FP + "routed_expert_up_proj", "latent")
                W["lat_norm"] = g(FP + "routed_expert_norm.weight")
                W["s1"] = self._dense(FP + "shared_experts.w1", "shared")
                W["s2"] = self._dense(FP + "shared_experts.w2", "shared")
                W["expert_prefix"] = FP + "experts."
        self._block_w[b] = W
        return W

    def expert(self, prefix, e):
        if prefix != self._ecache_prefix:
            self._ecache.clear()
            self._ecache_prefix = prefix
        if e in self._ecache:
            return self._ecache[e]
        p = f"{prefix}{e}."
        w1 = dequant_mxfp4(self.ck.get(p + "w1.weight"), self.ck.get(p + "w1.weight_scale"))
        w2 = dequant_mxfp4(self.ck.get(p + "w2.weight"), self.ck.get(p + "w2.weight_scale"))
        if self.opts.expert_xform is not None:
            w1, w2 = self.opts.expert_xform(w1, w2)
        if self.cache_experts:
            self._ecache[e] = (w1, w2)
        return w1, w2

    def head(self):
        if self._head is None:
            w = self.ck.get("output.weight").float()
            if self.opts.dense_xform is not None:
                w = self.opts.dense_xform("lm_head", "output", w)
            self._head = w
        return self._head

    def drop_cache(self):
        self._block_w.clear()
        self._head = None
        self._ecache.clear()
        self._ecache_prefix = None

    # ---- linear with activation treatment
    def lin(self, x, w, cat):
        if self.opts.act_bf16:
            x = x.bfloat16().float()
        if self.opts.act_quant and cat in _MX_CATS:
            x = mxfp8_act(x)
        return x @ w.T

    def expert_lin(self, x, w):
        if self.opts.act_bf16:
            x = x.bfloat16().float()
        if self.opts.act_quant:
            x = mxfp8_act(x)
        return x @ w.T

    # ---- wide residual
    @staticmethod
    def read(X, logits):
        return torch.einsum("s,tsd->td", torch.sigmoid(logits), X)

    @staticmethod
    def write(X, u, wlog, rlog):
        wr = 2.0 * torch.sigmoid(wlog)
        ret = 1.0 - MAX_FORGET * torch.sigmoid(-rlog)
        return X * ret.view(1, NS, 1) + u.unsqueeze(1) * wr.view(1, NS, 1)

    # ---- state
    def new_state(self) -> State:
        st = State()
        for b, (mix, *_r) in enumerate(BLOCKS):
            if mix == "M":
                st.gdp_S[b] = torch.zeros(G_H, G_V, G_K)
                st.gdp_conv[b] = torch.zeros(3, G_C)
            else:
                st.kv_K[b] = torch.zeros(0, A_D)
                st.kv_V[b] = torch.zeros(0, A_D)
                st.idx_K[b] = torch.zeros(0, I_D)
        return st

    # ---- mixers
    def gdp(self, b, h, st: State, cap):
        W = self.block_weights(b)
        T = h.shape[0]
        qkv = self.lin(h, W["wqkv"], "gdp")
        z = self.lin(h, W["wgate"], "gdp")
        dlog = self.lin(h, W["wdecay"], "gdp")
        blog = self.lin(h, W["wbeta"], "gdp")
        hist = torch.cat([st.gdp_conv[b], qkv], 0)  # [T+3, C]
        cw = W["conv"]
        c = hist[0:T] * cw[:, 0] + hist[1 : T + 1] * cw[:, 1] + hist[2 : T + 2] * cw[:, 2] + hist[3 : T + 3] * cw[:, 3]
        c = F.silu(c)
        st.gdp_conv[b] = hist[-3:].clone()
        q = c[:, :G_QD].view(T, G_H, G_K)
        k = c[:, G_QD : G_QD + G_KD].view(T, G_H, G_U, G_K)
        v = c[:, G_QD + G_KD :].view(T, G_H, G_U, G_V)
        q = q / torch.sqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * (G_K**-0.5)
        k = k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        sp = dlog + W["dt_bias"]
        sp = torch.where(sp <= 20.0, torch.log1p(torch.exp(sp)), sp)
        gdec = torch.exp(-torch.exp(W["A_log"]) * sp)  # [T, 24] decay factor
        beta = torch.sigmoid(blog).view(T, G_H, G_U)
        S = st.gdp_S[b]
        o = torch.empty(T, G_H, G_V)
        bf16_state = self.opts.gdp_state_bf16
        for t in range(T):
            S = S * gdec[t].view(G_H, 1, 1)
            for j in range(G_U):
                kj = k[t, :, j]  # [24,128]
                pred = torch.bmm(S, kj.unsqueeze(-1)).squeeze(-1)  # [24,64]
                du = beta[t, :, j].unsqueeze(-1) * (v[t, :, j] - pred)
                S = S + du.unsqueeze(-1) * kj.unsqueeze(1)
            o[t] = torch.bmm(S, q[t].unsqueeze(-1)).squeeze(-1)
            if bf16_state:
                S = S.bfloat16().float()
        st.gdp_S[b] = S
        p = o * F.silu(z.view(T, G_H, G_V))
        p = p * torch.rsqrt(p.pow(2).mean(-1, keepdim=True) + EPS)
        p = p.reshape(T, G_H * G_V) * W["o_norm"]
        y = self.lin(p, W["wo"], "gdp")
        if cap is not None:
            cap("gdp_qkv_raw", qkv)
            cap("gdp_gate", z)
            cap("gdp_decay_logit", dlog)
            cap("gdp_beta_logit", blog)
            cap("gdp_core_out", o.reshape(T, -1))
            cap("gdp_normed_out", p)
        return y

    def mqa(self, b, h, st: State, cap):
        W = self.block_weights(b)
        o = self.opts
        T = h.shape[0]
        p0 = st.pos
        Q = self.lin(h, W["wq"], "mqa").view(T, A_H, A_D)
        K = self.lin(h, W["wk"], "mqa")
        V = self.lin(h, W["wv"], "mqa")
        if o.kv_fp8:
            K, V = fp8_qdq_groups(K, 128), fp8_qdq_groups(V, 128)
        st.kv_K[b] = Kc = torch.cat([st.kv_K[b], K], 0)
        st.kv_V[b] = Vc = torch.cat([st.kv_V[b], V], 0)
        # indexer
        qI = self.lin(layernorm(h, W["i_qn_w"], W["i_qn_b"], I_EPS), W["i_wq"], "indexer_q").view(T, I_H, I_D)
        kI = layernorm(self.lin(h, W["i_wk"], "indexer_kw"), W["i_kn_w"], W["i_kn_b"], I_EPS)
        wI = self.lin(h, W["i_ww"], "indexer_kw") * (I_D**-0.5 * I_H**-0.5)
        if o.act_quant:  # deployed FP8 indexer: per-head q, per-token k, pow2 scales
            qI = fp8_qdq_groups(qI, I_D, floor=1e-10)
            kI = fp8_qdq_groups(kI.bfloat16().float(), I_D, floor=1e-10)
        st.idx_K[b] = kIc = torch.cat([st.idx_K[b], kI], 0)
        L = p0 + T
        out = torch.empty(T, A_H, A_D)
        sel_counts = []
        keypos = torch.arange(L)
        for c0 in range(0, T, o.q_chunk):
            c1 = min(T, c0 + o.q_chunk)
            qpos = torch.arange(p0 + c0, p0 + c1)  # absolute positions of the queries
            causal = keypos.view(1, L) <= qpos.view(-1, 1)  # [cq, L]
            mask = causal
            if int(qpos[-1]) + 1 > I_TOPK:
                sc = torch.einsum("thd,sd->ths", qI[c0:c1], kIc).relu()
                sc = torch.einsum("ths,th->ts", sc, wI[c0:c1])
                sc = sc.masked_fill(~causal, float("-inf"))
                top = torch.topk(sc, I_TOPK, dim=-1).indices
                sel = torch.zeros_like(causal)
                sel.scatter_(1, top, True)
                mask = sel & causal
            att = torch.einsum("thd,sd->ths", Q[c0:c1], Kc) * (A_D**-0.5)
            att = att.masked_fill(~mask.unsqueeze(1), float("-inf")).softmax(-1)
            out[c0:c1] = torch.einsum("ths,sd->thd", att, Vc)
            sel_counts.append(mask.sum(-1))
        y = self.lin(out.reshape(T, A_H * A_D), W["wo"], "mqa")
        if cap is not None:
            cap("mqa_q", Q.reshape(T, -1))
            cap("mqa_k", K)
            cap("mqa_v", V)
            cap("idx_q", qI.reshape(T, -1))
            cap("idx_k", kI)
            cap("idx_w", wI)
            cap("mqa_attn_out", out.reshape(T, -1))
        return y

    # ---- ffn
    def moe(self, b, u, g, cap):
        W = self.block_weights(b)
        T = u.shape[0]
        r = u @ W["gate"].T  # fp32 router (GateLinear force_fp32_compute)
        p = torch.sigmoid(r)
        keys = p + W["router_bias"]
        ids = torch.topk(keys, E_K, dim=-1).indices  # [T,10]
        wts = p.gather(1, ids)
        wts = wts / wts.sum(-1, keepdim=True) * E_SCALE
        x = self.lin(u, W["down"], "latent")  # [T,768]
        acc = torch.zeros(T, E_LAT)
        flat = ids.reshape(-1)
        order = torch.argsort(flat, stable=True)
        experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
        start = 0
        for e, n in zip(experts.tolist(), counts.tolist()):
            sel = order[start : start + n]
            start += n
            tok = sel // E_K
            w1, w2 = self.expert(W["expert_prefix"], e)
            a = relu2c(self.expert_lin(x[tok], w1))
            y = self.expert_lin(a, w2)
            acc.index_add_(0, tok, y * wts.reshape(-1)[sel].unsqueeze(-1))
        rn = rmsnorm(acc, W["lat_norm"])
        routed = self.lin(rn, W["up"], "latent")
        shared = self.lin(relu2c(self.lin(g, W["s1"], "shared")), W["s2"], "shared")
        if cap is not None:
            cap("router_logits", r)
            cap("topk_ids", ids)
            cap("topk_weights", wts)
            cap("latent_in", x)
            cap("latent_out", acc)
            cap("routed_out", routed)
            cap("shared_out", shared)
        return routed + shared

    def dense_ffn(self, b, g):
        W = self.block_weights(b)
        return self.lin(relu2c(self.lin(g, W["w1"], "dense_ffn")), W["w2"], "dense_ffn")

    # ---- block / forward
    def block(self, b, X, st: State, cap=None):
        mix, _, ffn, _ = BLOCKS[b]
        W = self.block_weights(b)
        if cap is not None:
            cap.prefix = f"b{b:02d}."
            cap("in_streams", X)
        h = rmsnorm(self.read(X, W["attn_read"]), W["attn_norm"])
        u = rmsnorm(self.read(X, W["sc_read"]), W["sc_norm"]) if ffn == "E" else None
        y = self.gdp(b, h, st, cap) if mix == "M" else self.mqa(b, h, st, cap)
        X = self.write(X, y, W["attn_write"], W["attn_ret"])
        if cap is not None:
            cap("attn_normed_in", h)
            cap("mixer_out", y)
            cap("mid_streams", X)
            if u is not None:
                cap("shortcut_normed_in", u)
        if ffn is not None:
            g = rmsnorm(self.read(X, W["ffn_read"]), W["ffn_norm"])
            z = self.moe(b, u, g, cap) if ffn == "E" else self.dense_ffn(b, g)
            X = self.write(X, z, W["ffn_write"], W["ffn_ret"])
            if cap is not None:
                cap("ffn_normed_in", g)
                cap("ffn_out", z)
        if cap is not None:
            cap("out_streams", X)
        return X

    @torch.no_grad()
    def hidden(self, ids, st: State, cap=None, keep_weights=True):
        ids = torch.as_tensor(ids, dtype=torch.long)
        X = self._emb[ids].float().unsqueeze(1).repeat(1, NS, 1)
        for b in range(N_BLOCKS):
            X = self.block(b, X, st, cap)
            if not keep_weights:
                self._block_w.pop(b, None)
        st.pos += ids.numel()
        o = rmsnorm(self.read(X, self.readout), self.final_norm)
        if cap is not None:
            cap.prefix = ""
            cap("final_normed", o)
        return o

    @torch.no_grad()
    def hidden_multi(self, seqs, states, caps=None, keep_weights=True):
        """Layer-major run of several independent sequences (each a chunk continuing its own State): block b runs on
        every sequence before block b+1, so each routed expert is dequantized once per block for all of them.
        Same math as calling hidden() per sequence."""
        caps = caps or [None] * len(seqs)
        ids = [torch.as_tensor(i, dtype=torch.long) for i in seqs]
        Xs = [self._emb[i].float().unsqueeze(1).repeat(1, NS, 1) for i in ids]
        old = self.cache_experts
        self.cache_experts = True
        try:
            for b in range(N_BLOCKS):
                for j in range(len(Xs)):
                    Xs[j] = self.block(b, Xs[j], states[j], caps[j])
                if not keep_weights:
                    self._block_w.pop(b, None)
        finally:
            self.cache_experts = old
            self._ecache.clear()
            self._ecache_prefix = None
        outs = []
        for j, X in enumerate(Xs):
            states[j].pos += ids[j].numel()
            o = rmsnorm(self.read(X, self.readout), self.final_norm)
            if caps[j] is not None:
                caps[j].prefix = ""
                caps[j]("final_normed", o)
            outs.append(o)
        return outs

    @torch.no_grad()
    def logits(self, o):
        x = o.bfloat16().float() if self.opts.act_bf16 else o
        return x @ self.head().T

    @torch.no_grad()
    def forward(self, ids, st: State, cap=None, keep_weights=True):
        return self.logits(self.hidden(ids, st, cap, keep_weights))
