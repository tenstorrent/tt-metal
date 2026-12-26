# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU fp32 reference of the Muse-Glimmer-1.5-30B text decoder (torch only, no ttnn, no HF model code).

Two ways to run it, same math (``decoder_layer``):

* ``run_layerwise``: teacher forcing. Layer-major: upcast one layer to fp32, push every text through it, go on.
  RAM = one layer (1.9 GB) + hidden states (26.6 KB per token). This is the reference.
* ``Model``: weights kept in RAM (fp32, or bf16 for quick text generation) with a KV cache, chunked prefill and
  batched one-token steps.

Attention sees, for the token at absolute position i:
* full_attention layers (3, 7, ..., 51; no rope): positions 0..i.
* sliding_attention layers (all others; rope): positions max(0, i-2047)..i, that is 2048 positions including i itself
  (HF: ``kv_idx > q_idx - sliding_window`` and ``kv_idx <= q_idx``).
"""

import ctypes
import glob
import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

HF_HOME = os.environ.get("HF_HOME", "/home/ttuser/bringup-muse-opus56/hf")


THREADS = int(os.environ.get("REF_THREADS", 6))  # leaves cores to the server and the evals

BUILD = Path("/home/ttuser/bringup-muse-opus56/work/ref/build")  # compiled attn.cpp


def snapshot_dir():
    return sorted(glob.glob(f"{HF_HOME}/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*"))[0]


@dataclass
class Cfg:
    dim: int = 6656
    n_layers: int = 52
    n_heads: int = 32
    n_kv: int = 2
    head_dim: int = 128
    ffn: int = 19968
    vocab: int = 202048
    window: int = 2048
    rope_theta: float = 500000.0
    eps: float = 1e-5
    post_eps: float = 1e-8
    q_scale: float = 3.87
    out_mult: float = 0.19611613513818404
    softcap: float = 20.0

    def is_full(self, layer):
        return layer % 4 == 3


CFG = Cfg()

# short name -> checkpoint suffix
LAYER_TENSORS = {
    "q": "self_attn.q_proj.weight",
    "k": "self_attn.k_proj.weight",
    "v": "self_attn.v_proj.weight",
    "attn_gate": "self_attn.gate_proj.weight",
    "o": "self_attn.o_proj.weight",
    "gate": "mlp.gate_proj.weight",
    "up": "mlp.up_proj.weight",
    "down": "mlp.down_proj.weight",
    "n_in": "input_layernorm.weight",
    "n_post_attn": "post_attention_layernorm.weight",
    "n_pre_ffn": "pre_feedforward_layernorm.weight",
    "n_post_ffn": "post_feedforward_layernorm.weight",
}
MATMULS = ("q", "k", "v", "attn_gate", "o", "gate", "up", "down")


class Weights:
    """Lazy reader. Matmul weights are returned as stored by HF: [out_features, in_features]."""

    def __init__(self, path=None, dtype=torch.float32):
        self.path = path or snapshot_dir()
        self.map = json.load(open(f"{self.path}/model.safetensors.index.json"))["weight_map"]
        cfg = json.load(open(f"{self.path}/config.json"))["text_config"]
        for i, t in enumerate(cfg["layer_types"]):
            assert (t == "full_attention") == CFG.is_full(i) == (cfg["layer_rope_theta"][i] == 0)
        self.dtype = dtype
        self.files = {}

    def get(self, name, dtype=None):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(f"{self.path}/{f}", "pt")
        return self.files[f].get_tensor(name).to(dtype or self.dtype)

    def layer(self, i, transform=None, fold=False):
        """transform(layer, short_name, W) -> W, for matmul weights only (quantization studies)."""
        w = {s: self.get(f"model.language_model.layers.{i}.{n}") for s, n in LAYER_TENSORS.items()}
        if fold:
            fold_gains(w)
        if transform is not None:
            for s in MATMULS:
                w[s] = transform(i, s, w[s])
        return w

    def embed(self, ids):
        if not hasattr(self, "_emb"):
            self._emb = self.get("model.language_model.embed_tokens.weight", torch.bfloat16)
        x = self._emb[ids].float()
        return x * torch.pow(x.pow(2).mean(-1, keepdim=True) + CFG.eps, -0.5)

    def lm_head(self):
        return self.get("lm_head.weight")

    def final_norm(self):
        return self.get("model.language_model.norm.weight", torch.float32)


def fold_gains(w):
    """The form the device stores (tt/layout.py): the gains of the two input norms multiplied into the matmuls that read
    them, as fp32, before any block-float rounding. Changes w in place."""
    for gain, names in (("n_in", ("q", "k", "v", "attn_gate")), ("n_pre_ffn", ("gate", "up"))):
        for s in names:
            w[s] = w[s] * (1.0 + w[gain].float())[None]
        w[gain] = torch.zeros_like(w[gain])
    return w


def matmul_t(x, w):
    """x @ w.T with oneDNN (2.3x MKL's speed on Zen 5). x: [n, in], w: [out, in]."""
    if x.dtype == torch.float32 and x.dim() == 2 and x.shape[0] * w.shape[0] > 4096:
        return torch._C._nn.mkldnn_linear(x.contiguous().to_mkldnn(), w.contiguous().to_mkldnn()).to_dense()
    return torch.nn.functional.linear(x, w)


def lin(x, w):
    """fp32 in, fp32 out. bf16 weights: the matmul runs in bf16 (only for generating texts, never for goldens)."""
    if w.dtype == torch.bfloat16:
        return torch.nn.functional.linear(x.bfloat16(), w).float()
    return matmul_t(x, w)


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def centered_norm(x, w, eps):
    return rms(x, eps) * (1.0 + w.float())


def rope_tables(pos, theta=CFG.rope_theta, dim=CFG.head_dim):
    """cos, sin [T, 64], in fp32 exactly as HF computes them. HF layout: pair (i, i+64), not (2i, 2i+1)."""
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    ang = pos.float()[:, None] * inv[None]
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: [H, T, 128]"""
    a, b = x[..., :64], x[..., 64:]
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def attention_torch(q, k, v, q0, k0, window=None, qblk=128, kblk=1024):
    """Masked softmax attention, one sequence.

    q: [32, T, 128] at absolute positions q0.., k/v: [2, N, 128] at positions k0... Returns [T, 32, 128].
    Scores are bounded: |q| = 3.87*sqrt(128), |k| = sqrt(128), so |q.k|/sqrt(128) <= 43.8 and exp() never overflows
    fp32. The softmax is therefore accumulated over key blocks without subtracting the maximum.
    """
    H, T, D = q.shape
    G, N, _ = k.shape
    r = H // G
    scale = D**-0.5
    out = torch.empty(T, H, D)
    for a in range(0, T, qblk):
        b = min(a + qblk, T)
        hi = min(q0 + b - k0, N)  # keys any query in the block may see
        lo = 0 if window is None else max(0, q0 + a - window + 1 - k0)
        for g in range(G):
            Q = q[g * r : (g + 1) * r, a:b].reshape(-1, D) * scale
            num = torch.zeros(Q.shape[0], D)
            den = torch.zeros(Q.shape[0], 1)
            for c in range(lo, hi, kblk):
                d = min(c + kblk, hi)
                s = matmul_t(Q, k[g, c:d]).exp_()
                below = d + k0 <= q0 + a + 1  # all keys at or before the first query
                above = window is None or c + k0 > q0 + b - 1 - window
                if not (below and above):
                    qp = torch.arange(q0 + a, q0 + b)[:, None]
                    kp = torch.arange(c + k0, d + k0)[None]
                    m = kp <= qp
                    if window is not None:
                        m &= kp > qp - window
                    s = (s.view(r, b - a, d - c) * m.float()).view(-1, d - c)
                den += s.sum(-1, keepdim=True)
                num += matmul_t(s, v[g, c:d].T)
            out[a:b, g * r : (g + 1) * r] = (num / den).view(r, b - a, D).transpose(0, 1)
    return out


_libs = {}


def native(name):
    """The C++ file name.cpp of this folder as a library, compiled on first use and cached by its source."""
    if name not in _libs:
        src = Path(__file__).with_name(f"{name}.cpp")
        so = BUILD / f"{name}_{hashlib.sha1(src.read_bytes()).hexdigest()[:12]}.so"
        so.parent.mkdir(parents=True, exist_ok=True)
        if not so.exists():
            tmp = so.with_suffix(f".{os.getpid()}")
            cmd = [
                "g++",
                "-O3",
                "-march=native",
                "-std=c++20",
                "-shared",
                "-fPIC",
                "-pthread",
                str(src),
                "-o",
                str(tmp),
            ]
            subprocess.run(cmd, check=True)
            tmp.rename(so)
        _libs[name] = ctypes.CDLL(str(so))
    return _libs[name]


def attention(q, k, v, q0, k0, window=None):
    """attention_torch with the AVX-512 kernel of attn.cpp."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    (H, T, D), (G, N, _) = q.shape, k.shape
    out = torch.empty(T, H, D)
    ptr = [ctypes.c_void_p(t.data_ptr()) for t in (q, k, v, out)]
    dims = [ctypes.c_long(x) for x in (H, T, G, N, q0, k0, window or 0)]
    native("attn").attention(*ptr, *dims, ctypes.c_int(torch.get_num_threads()))
    return out


def qkv(x_norm, w, layer, pos):
    T = x_norm.shape[0]
    q = lin(x_norm, w["q"]).view(T, CFG.n_heads, CFG.head_dim).transpose(0, 1)
    k = lin(x_norm, w["k"]).view(T, CFG.n_kv, CFG.head_dim).transpose(0, 1)
    v = lin(x_norm, w["v"]).view(T, CFG.n_kv, CFG.head_dim).transpose(0, 1).contiguous()
    q = rms(q, CFG.eps) * CFG.q_scale
    k = rms(k, CFG.eps)
    if not CFG.is_full(layer):
        cos, sin = rope_tables(pos)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    return q.contiguous(), k.contiguous(), v


def ffn(x, w, tap=None, blk=4096):
    """x + post_norm(mlp(pre_norm(x))), row-blocked: positions are independent."""
    out = torch.empty_like(x)
    parts = []
    for a in range(0, x.shape[0], blk):
        h = x[a : a + blk]
        n = centered_norm(h, w["n_pre_ffn"], CFG.eps)
        g = lin(n, w["gate"])
        u = lin(n, w["up"])
        p = torch.nn.functional.silu(g).mul_(u)
        d = lin(p, w["down"])
        out[a : a + blk] = h + centered_norm(d, w["n_post_ffn"], CFG.post_eps)
        if tap is not None:
            parts.append(dict(ffn_norm=n, ffn_gate=g, ffn_up=u, ffn_gated=p, ffn_down=d))
    if tap is not None:
        for key in parts[0]:
            tap[key] = torch.cat([q[key] for q in parts])
    return out


def attn_block(x, w, layer, q0=0, past=None, tap=None, blk=2048, kv_transform=None):
    """x + post_norm(attn(in_norm(x))). past: None or (k, v, k0). Returns (h, (k, v, k0)) with this chunk appended."""
    T = x.shape[0]
    pos = torch.arange(q0, q0 + T)
    x_norm = centered_norm(x, w["n_in"], CFG.eps)
    qs, ks, vs = [], [], []
    for a in range(0, T, blk):
        q, k, v = qkv(x_norm[a : a + blk], w, layer, pos[a : a + blk])
        qs.append(q), ks.append(k), vs.append(v)
    q, k, v = torch.cat(qs, 1), torch.cat(ks, 1), torch.cat(vs, 1)
    if tap is not None:
        tap.update(attn_norm=x_norm, q=q, k=k, v=v)
    if kv_transform is not None:
        k, v = kv_transform("k", k), kv_transform("v", v)
    k0 = q0
    if past is not None:
        k, v, k0 = torch.cat((past[0], k), 1), torch.cat((past[1], v), 1), past[2]
    window = None if CFG.is_full(layer) else CFG.window
    a_out = attention(q, k, v, q0, k0, window).reshape(T, -1)
    out = torch.empty_like(x)
    parts = []
    for a in range(0, T, blk):
        s = slice(a, a + blk)
        gl = lin(x_norm[s], w["attn_gate"])
        gated = a_out[s] * torch.sigmoid(gl)
        o = lin(gated, w["o"])
        out[s] = x[s] + centered_norm(o, w["n_post_attn"], CFG.post_eps)
        if tap is not None:
            parts.append(dict(attn_gate_logits=gl, attn_gated=gated, attn_o=o))
    if tap is not None:
        tap["attn_out"] = a_out
        for key in parts[0]:
            tap[key] = torch.cat([p[key] for p in parts])
        tap["resid_mid"] = out
    if window is not None and k.shape[1] > window:  # keep what later tokens can still see
        cut = k.shape[1] - (window - 1)
        k, v, k0 = k[:, cut:], v[:, cut:], k0 + cut
    return out, (k, v, k0)


def decoder_layer(x, w, layer, q0=0, past=None, tap=None, kv_transform=None):
    if tap is not None:
        tap["input"] = x
    h, kv = attn_block(x, w, layer, q0, past, tap, kv_transform=kv_transform)
    y = ffn(h, w, tap)
    if tap is not None:
        tap["output"] = y
    return y, kv


def softcap(raw):
    return CFG.softcap * torch.tanh(raw * CFG.out_mult / CFG.softcap)


def raw_logits(h, w_norm, w_head, blk=1024):
    """lm_head output before output_multiplier and softcap. h: hidden after the last layer."""
    out = []
    for a in range(0, h.shape[0], blk):
        out.append(lin(rms(h[a : a + blk], CFG.eps) * w_norm, w_head))
    return torch.cat(out)


@torch.no_grad()
def run_layerwise(
    seqs,
    weights,
    layers=None,
    transform=None,
    fold=False,
    kv_transform=None,
    on_layer=None,
    hidden=None,
    first=0,
    verbose=False,
):
    """Teacher-force every id sequence through layers first..; returns the list of hidden states after the last one.

    on_layer(layer, seq_index, x_in, x_out) is called per layer and text. hidden: start states (default: embeddings).
    """
    n = CFG.n_layers if layers is None else layers
    xs = hidden if hidden is not None else [weights.embed(torch.as_tensor(s)) for s in seqs]
    xs = list(xs)
    for i in range(first, n):
        t = time.time()
        w = weights.layer(i, transform, fold)
        t1 = time.time()
        for j in range(len(xs)):
            y, _ = decoder_layer(xs[j], w, i, kv_transform=kv_transform)
            if on_layer is not None:
                on_layer(i, j, xs[j], y)
            xs[j] = y
        if verbose:
            print(f"layer {i}: load {t1 - t:.1f} s, run {time.time() - t1:.1f} s", flush=True)
    return xs


class Model:
    """All weights in RAM, KV cache, chunked prefill, batched decode steps (batch = independent sequences)."""

    def __init__(self, dtype=torch.float32, layers=None):
        self.w = Weights(dtype=dtype)
        self.n = layers or CFG.n_layers
        self.layers = [self.w.layer(i) for i in range(self.n)]
        self.norm, self.head = self.w.final_norm(), self.w.lm_head()

    @torch.no_grad()
    def prefill(self, ids, cache=None, chunk=2048, all_logits=False):
        """cache: {'pos': int, 'kv': [per layer]}. Returns (softcapped logits, cache)."""
        cache = cache or dict(pos=0, kv=[None] * self.n)
        ids = torch.as_tensor(ids)
        outs = []
        for a in range(0, len(ids), chunk):
            x = self.w.embed(ids[a : a + chunk])
            for i, w in enumerate(self.layers):
                x, cache["kv"][i] = decoder_layer(x, w, i, cache["pos"], cache["kv"][i])
            cache["pos"] += x.shape[0]
            if all_logits or a + chunk >= len(ids):
                outs.append(softcap(raw_logits(x if all_logits else x[-1:], self.norm, self.head)))
        return torch.cat(outs), cache

    def join(self, caches, room):
        """Batch cache for ``step`` from per-sequence caches, with room for that many more tokens."""
        kv, B = [], len(caches)
        for i in range(self.n):
            n = max(c["kv"][i][0].shape[1] for c in caches) + room
            K, V = torch.zeros(B, CFG.n_kv, n, 128), torch.zeros(B, CFG.n_kv, n, 128)
            start = torch.zeros(B, dtype=torch.long)  # absolute position of slot 0
            for b, c in enumerate(caches):
                k, v, start[b] = c["kv"][i]
                K[b, :, : k.shape[1]], V[b, :, : v.shape[1]] = k, v
            kv.append((K, V, start))
        return dict(pos=torch.tensor([c["pos"] for c in caches]), kv=kv)

    @staticmethod
    def leave(batch, b):
        """The cache of sequence b as ``prefill`` takes it."""
        p, kv = int(batch["pos"][b]), []
        for i, (K, V, start) in enumerate(batch["kv"]):
            k0 = int(start[b])
            lo = k0 if CFG.is_full(i) else max(k0, p - CFG.window + 1)
            kv.append((K[b, :, lo - k0 : p - k0].clone(), V[b, :, lo - k0 : p - k0].clone(), lo))
        return dict(pos=p, kv=kv)

    @torch.no_grad()
    def step(self, tokens, batch, rows=None):
        """One token for the sequences ``rows`` (default all) of a joined cache. Returns [len(rows), vocab]."""
        rows = torch.arange(len(tokens)) if rows is None else torch.as_tensor(rows)
        B, pos = len(tokens), batch["pos"][rows]
        x = self.w.embed(torch.as_tensor(tokens))
        cos, sin = (t[:, None, None] for t in rope_tables(pos))
        for i, w in enumerate(self.layers):
            xn = centered_norm(x, w["n_in"], CFG.eps)
            q = rms(lin(xn, w["q"]).view(B, CFG.n_kv, -1, 128), CFG.eps) * CFG.q_scale
            k = rms(lin(xn, w["k"]).view(B, CFG.n_kv, 1, 128), CFG.eps)
            v = lin(xn, w["v"]).view(B, CFG.n_kv, 128)
            if not CFG.is_full(i):
                q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            K, V, start = batch["kv"][i]
            slot = pos - start[rows]
            K[rows, :, slot], V[rows, :, slot] = k[:, :, 0], v
            n = int(slot.max()) + 1
            sel = slice(None) if B == K.shape[0] else rows
            s = q @ K[sel, :, :n].transpose(-1, -2) * 128**-0.5
            at = torch.arange(n)[None]
            m = at <= slot[:, None]
            if not CFG.is_full(i):
                m &= at > slot[:, None] - CFG.window
            s = torch.softmax(s.masked_fill_(~m[:, None, None], float("-inf")), -1)
            a_out = (s @ V[sel, :, :n]).reshape(B, -1)
            g = a_out * torch.sigmoid(lin(xn, w["attn_gate"]))
            x = x + centered_norm(lin(g, w["o"]), w["n_post_attn"], CFG.post_eps)
            n_ = centered_norm(x, w["n_pre_ffn"], CFG.eps)
            p = torch.nn.functional.silu(lin(n_, w["gate"])) * lin(n_, w["up"])
            x = x + centered_norm(lin(p, w["down"]), w["n_post_ffn"], CFG.post_eps)
        batch["pos"][rows] += 1
        return softcap(raw_logits(x, self.norm, self.head))
