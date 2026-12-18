"""Standalone fp32 CPU reference of the gemma-4-12B-it text model (pure torch, no transformers).

Layer-by-layer callable with an explicit KV cache and query-chunked attention (no [S,S] score matrices).
Conventions: hidden states are [S, H] (single sequence); K/V caches are [kv_heads, S, head_dim].

embed_scale: "exact" -> sqrt(3840)=61.9677 in fp32 (what HF does when the model runs in fp32);
             "bf16"  -> bf16(sqrt(3840))=62.0 (what HF does for the bf16 checkpoint: the scale buffer is cast to the
                        weight dtype before the multiply; the embedding row is bf16 and the product is rounded to bf16).
"""
import json
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

SNAP = "/home/ttuser/bringup-gemma4-12b-p300/hf/hub/models--google--gemma-4-12B-it/snapshots/43c9d014b231474fa7212dbb48a762566c2b255d"
EPS = 1e-6


def rms(x, w=None, eps=EPS):
    x = x.float()
    y = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    return y if w is None else y * w


def rot_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def inv_freq(head_dim, theta, partial=1.0):
    """default rope (partial=1) or HF 'proportional': rotate first partial*head_dim/2 freqs (exponent over full
    head_dim), remaining freqs are 0 (identity). Pairing is rotate_half style (i, i+head_dim/2)."""
    angles = int(partial * head_dim // 2)
    f = 1.0 / (theta ** (torch.arange(0, 2 * angles, 2, dtype=torch.int64).float() / head_dim))
    nope = head_dim // 2 - angles
    if nope > 0:
        f = torch.cat((f, torch.zeros(nope)))
    return f


class RefModel:
    def __init__(self, snap=SNAP, embed_scale="exact", dtype=torch.float32, layers=None):
        cfg = json.load(open(os.path.join(snap, "config.json")))["text_config"]
        self.cfg = cfg
        self.n_layers = cfg["num_hidden_layers"]
        self.types = cfg["layer_types"]
        self.H = cfg["hidden_size"]
        self.window = cfg["sliding_window"]
        self.softcap = cfg["final_logit_softcapping"]
        self.embed_scale_mode = embed_scale
        self.dtype = dtype
        f = safe_open(os.path.join(snap, "model.safetensors"), "pt")
        p = "model.language_model."
        self.emb_bf16 = f.get_tensor(p + "embed_tokens.weight")  # bf16 [V,H]
        self.emb = self.emb_bf16.to(dtype)
        self.norm_w = f.get_tensor(p + "norm.weight").to(dtype)
        self.layers = {}
        for i in range(self.n_layers) if layers is None else layers:
            self.layers[i] = {k: f.get_tensor(f"{p}layers.{i}.{k}").to(dtype) for k in self._keys(i)}
        # rope tables
        self.invf = {
            "sliding_attention": inv_freq(cfg["head_dim"], cfg["rope_parameters"]["sliding_attention"]["rope_theta"]),
            "full_attention": inv_freq(
                cfg["global_head_dim"],
                cfg["rope_parameters"]["full_attention"]["rope_theta"],
                cfg["rope_parameters"]["full_attention"]["partial_rotary_factor"],
            ),
        }

    def _keys(self, i):
        ks = [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "layer_scalar",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
        ]
        if self.types[i] == "sliding_attention":
            ks.append("self_attn.v_proj.weight")
        return ks

    # ---- pieces
    def embed(self, ids):
        ids = torch.as_tensor(ids)
        if self.embed_scale_mode == "bf16":
            e = self.emb_bf16[ids]
            return (e * torch.tensor(self.H**0.5).to(torch.bfloat16)).float()
        return self.emb[ids] * (self.H**0.5)

    def rope(self, layer_type, pos):
        fr = pos.float()[:, None] * self.invf[layer_type][None, :]
        emb = torch.cat((fr, fr), -1)
        return emb.cos(), emb.sin()  # [S, hd]

    def new_cache(self, trim_sliding=False):
        return {
            "K": [None] * self.n_layers,
            "V": [None] * self.n_layers,
            "pos0": [0] * self.n_layers,
            "trim": trim_sliding,
        }

    def attn_qkv(self, i, x, start_pos):
        """x: normed hidden [S,H] -> q [nh,S,hd] (norm+rope), k [nkv,S,hd] (norm+rope), v [nkv,S,hd] (v_norm)."""
        L = self.layers[i]
        lt = self.types[i]
        S = x.shape[0]
        glob = lt == "full_attention"
        hd = self.cfg["global_head_dim"] if glob else self.cfg["head_dim"]
        nkv = self.cfg["num_global_key_value_heads"] if glob else self.cfg["num_key_value_heads"]
        nh = self.cfg["num_attention_heads"]
        pos = torch.arange(start_pos, start_pos + S)
        cos, sin = self.rope(lt, pos)
        q = F.linear(x, L["self_attn.q_proj.weight"]).view(S, nh, hd)
        q = rms(q, L["self_attn.q_norm.weight"])
        q = (q * cos[:, None] + rot_half(q) * sin[:, None]).transpose(0, 1)
        kp = F.linear(x, L["self_attn.k_proj.weight"]).view(S, nkv, hd)
        vp = kp if glob else F.linear(x, L["self_attn.v_proj.weight"]).view(S, nkv, hd)  # attention_k_eq_v on global
        k = rms(kp, L["self_attn.k_norm.weight"])
        k = (k * cos[:, None] + rot_half(k) * sin[:, None]).transpose(0, 1)
        v = rms(vp, None).transpose(0, 1)  # unscaled RMSNorm
        return q, k, v

    def attention(self, i, q, K, V, start_pos, qchunk=512):
        """q [nh,S,hd] at absolute positions start_pos..; K,V [nkv, Skv, hd] whose first row is absolute kpos0.
        K/V passed as (tensor, kpos0) tuples. scaling = 1.0."""
        (K, kpos0), V = K, V
        nh, S, hd = q.shape
        nkv = K.shape[0]
        g = nh // nkv
        sliding = self.types[i] == "sliding_attention"
        out = torch.empty(nh, S, hd, dtype=q.dtype)
        Skv = K.shape[1]
        for c0 in range(0, S, qchunk):
            c1 = min(S, c0 + qchunk)
            qa0, qa1 = start_pos + c0, start_pos + c1  # absolute q positions [qa0, qa1)
            klo = max(kpos0, qa0 - self.window + 1) if sliding else kpos0
            khi = qa1  # exclusive, absolute
            Kc = K[:, klo - kpos0 : khi - kpos0]
            Vc = V[:, klo - kpos0 : khi - kpos0]
            qc = q[:, c0:c1].reshape(nkv, g, c1 - c0, hd)
            s = torch.einsum("kgqd,kmd->kgqm", qc, Kc)
            qp = torch.arange(qa0, qa1)[:, None]
            kp = torch.arange(klo, khi)[None, :]
            ok = kp <= qp
            if sliding:
                ok &= kp > qp - self.window
            s = s.masked_fill(~ok, float("-inf"))
            a = torch.softmax(s, -1)
            out[:, c0:c1] = torch.einsum("kgqm,kmd->kgqd", a, Vc).reshape(nh, c1 - c0, hd)
        return out

    def layer(self, i, h, cache, start_pos=0, return_qkv=False, qchunk=512, mlp_chunk=2048):
        """One decoder layer. h [S,H] fp32 -> [S,H]. Appends this chunk's K,V to cache (positions start_pos..)."""
        L = self.layers[i]
        S = h.shape[0]
        res = h
        x = rms(h, L["input_layernorm.weight"])
        q, k, v = self.attn_qkv(i, x, start_pos)
        if cache["K"][i] is None:
            cache["K"][i], cache["V"][i], cache["pos0"][i] = k, v, start_pos
        else:
            cache["K"][i] = torch.cat((cache["K"][i], k), 1)
            cache["V"][i] = torch.cat((cache["V"][i], v), 1)
        a = self.attention(i, q, (cache["K"][i], cache["pos0"][i]), cache["V"][i], start_pos, qchunk)
        a = a.transpose(0, 1).reshape(S, -1)
        a = F.linear(a, L["self_attn.o_proj.weight"])
        h = res + rms(a, L["post_attention_layernorm.weight"])
        res = h
        outs = []
        for c0 in range(0, S, mlp_chunk):
            x = rms(h[c0 : c0 + mlp_chunk], L["pre_feedforward_layernorm.weight"])
            m = F.linear(
                F.gelu(F.linear(x, L["mlp.gate_proj.weight"]), approximate="tanh")
                * F.linear(x, L["mlp.up_proj.weight"]),
                L["mlp.down_proj.weight"],
            )
            outs.append(rms(m, L["post_feedforward_layernorm.weight"]))
        h = (res + torch.cat(outs)) * L["layer_scalar"]
        if cache["trim"] and self.types[i] == "sliding_attention":
            keep = self.window - 1
            n = cache["K"][i].shape[1]
            if n > keep:
                cache["pos0"][i] += n - keep
                cache["K"][i] = cache["K"][i][:, -keep:].clone()
                cache["V"][i] = cache["V"][i][:, -keep:].clone()
        return (h, q) if return_qkv else h

    def head(self, h):
        """h [S,H] (pre final norm) -> softcapped logits [S,V]."""
        x = rms(h, self.norm_w)
        lg = F.linear(x, self.emb)
        return torch.tanh(lg / self.softcap) * self.softcap

    @torch.no_grad()
    def forward(self, ids, cache=None, start_pos=0, head_rows=None):
        """Full forward of ids [S]; returns logits for head_rows (index tensor into S) or all rows."""
        cache = cache or self.new_cache()
        h = self.embed(ids)
        for i in range(self.n_layers):
            h = self.layer(i, h, cache, start_pos)
        if head_rows is not None:
            h = h[head_rows]
        return self.head(h), cache
