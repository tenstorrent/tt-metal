# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill weights from the shared synthetic reference (m4ref), in prefill's layouts.

Channel order (the P/D byte contract, COORD 2026-12-10): the shared KV latent is [V192 | rope64 interleaved pairs],
so `ttnn.transformer.sparse_sdpa` reads V as the leading 192 columns and the rope pairs are decode's
`m4ref.rotary_permutation` order. Decode adopts the same V-first layout. Q heads get the same permutation, which
leaves q.k unchanged. The pooled index keys (and index queries) are in decode's channel order too:
`m4ref.rotary_permutation(idx_dim, idx_rotary_dim)` (rope pairs leading). RoPE on device is x*cos + (x@R)*sin with
R the adjacent-pair rotation and cos/sin repeated per pair.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace

import torch

from models.demos.minimax_m4.reference.m4ref import M4Config, SyntheticM4Weights
from models.demos.minimax_m4.reference.m4ref.fold import fold_rows


def _pairs(rotary_dim: int) -> torch.Tensor:
    """Split-half rope columns -> adjacent pairs (x0, x32), (x1, x33), ... (m4ref.rotary_permutation's rope part)."""
    return torch.arange(rotary_dim).reshape(2, rotary_dim // 2).T.flatten()


def latent_perm(head_dim: int = 256, rotary_dim: int = 64) -> torch.Tensor:
    """Logical [rope split-half | V] -> device [V | rope interleaved pairs]. Device column j = logical perm[j]."""
    return torch.cat((torch.arange(rotary_dim, head_dim), _pairs(rotary_dim)))


def index_perm(idx_dim: int = 128, idx_rotary_dim: int = 64) -> torch.Tensor:
    """Logical index key/query [rope split-half | rest] -> device [rope interleaved pairs | rest] (decode's order)."""
    return torch.cat((_pairs(idx_rotary_dim), torch.arange(idx_rotary_dim, idx_dim)))


def m3_hf_config(cfg: M4Config) -> SimpleNamespace:
    """The hf_config attributes M3's DenseMLP / MLP / TopKRouter read."""
    return SimpleNamespace(
        hidden_size=cfg.hidden,
        intermediate_size=cfg.moe_inter,
        shared_intermediate_size=cfg.moe_inter,
        num_local_experts=cfg.n_experts,
        num_experts_per_tok=cfg.topk_experts,
        n_shared_experts=1,
        scoring_func="sigmoid",
        routed_scaling_factor=cfg.routed_scale,
        swiglu_alpha=cfg.swiglu_alpha,
        swiglu_limit=cfg.swiglu_limit,
        rms_norm_eps=cfg.eps,
        moe_layer_freq=list(cfg.moe_layers),
        norm_topk_prob=True,
    )


class _LazyExperts(Mapping):
    """experts.{e}.w{1,3,2}.weight in HF [out, in] layout, generated on demand (all 384 is ~84 GB bf16)."""

    def __init__(self, w: SyntheticM4Weights, layer: int, n: int, gain: torch.Tensor):
        self.w, self.layer, self.n, self.gain = w, layer, n, gain
        self._keys = [f"{e}.{k}.weight" for e in range(n) for k in ("w1", "w3", "w2")]
        self._cached = (None, None)  # one expert: substate() reads w1/w3/w2 of an expert back to back

    def _expert(self, e: int):
        if self._cached[0] != e:
            gate, up, down = self.w.ffn_expert(self.layer, "routed_", e)
            gate, up = fold_rows(gate, self.gain), fold_rows(up, self.gain)  # decode's fold (shared m4ref.fold)
            self._cached = (e, {"w1": gate.T.contiguous(), "w3": up.T.contiguous(), "w2": down.T.contiguous()})
        return self._cached[1]

    def __getitem__(self, key):
        e, k, _ = key.split(".")
        return self._expert(int(e))[k]

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)


class _Prefixed(Mapping):
    """A flat view {prefix + key: value} over a nested mapping, so M3's substate() finds the experts."""

    def __init__(self, base: dict, prefix: str, nested: Mapping):
        self.base, self.prefix, self.nested = base, prefix, nested

    def __getitem__(self, key):
        if key in self.base:
            return self.base[key]
        if key.startswith(self.prefix):
            return self.nested[key[len(self.prefix) :]]
        raise KeyError(key)

    def __iter__(self):
        yield from self.base
        for k in self.nested:
            yield self.prefix + k

    def __len__(self):
        return len(self.base) + len(self.nested)


def ffn_norm_gain(w: SyntheticM4Weights, layer: int) -> torch.Tensor:
    return w.ffn_gamma(layer)


def dense_state_dict(w: SyntheticM4Weights, layer: int) -> dict:
    """M3 DenseMLP keys (gate_proj/up_proj/down_proj, HF [out, in]); the FFN norm gain folded into gate/up."""
    gate, up, down = w.ffn_expert(layer, "")
    g = w.ffn_gamma(layer)
    gate, up = fold_rows(gate, g), fold_rows(up, g)
    return {
        "gate_proj.weight": gate.T.contiguous(),
        "up_proj.weight": up.T.contiguous(),
        "down_proj.weight": down.T.contiguous(),
    }


def moe_state_dict(w: SyntheticM4Weights, layer: int, cfg: M4Config) -> Mapping:
    """M3 MLP keys: gate.weight [E,H], e_score_correction_bias [E], shared_experts.*, experts.{e}.w1/w3/w2."""
    router, bias = w.router(layer)  # [H, E], [E]
    sg, su, sd = w.ffn_expert(layer, "shared_")
    # The FFN norm gain (1 + ffn_norm) is folded into every consumer of the normed activation, exactly as decode
    # does (shared m4ref.fold): router (stays bf16), shared + routed gate/up. Down projections and the bias: unfolded.
    g = w.ffn_gamma(layer)
    router, sg, su = fold_rows(router, g), fold_rows(sg, g), fold_rows(su, g)
    base = {
        "gate.weight": router.T.contiguous(),
        "e_score_correction_bias": bias,
        "shared_experts.gate_proj.weight": sg.T.contiguous(),
        "shared_experts.up_proj.weight": su.T.contiguous(),
        "shared_experts.down_proj.weight": sd.T.contiguous(),
    }
    return _Prefixed(base, "experts.", _LazyExperts(w, layer, cfg.n_experts, g))


def attention_host_weights(c, aw: dict, iw: dict) -> dict:
    """The bf16 [K, N] matrices the attention / indexer projections are converted from (bfloat8_b), in decode's
    column order and with decode's folds (shared m4ref.fold): Q / KV carry the attention-norm gain (fp32 multiply,
    one RNE to bf16), O and the indexer Q / K are unfolded. The bfp8 groups run along N, so equal inputs here mean
    bit-identical device weights on both sides (the contract test checks this function against m4ref.fold)."""
    perm = latent_perm(c.head_dim, c.rotary_dim)
    q = aw["q"].reshape(c.n_heads, c.head_dim, c.hidden)[:, perm].reshape(-1, c.hidden)
    kv = aw["kv"][perm]
    gain = aw["input_gain"]
    d, ip = c.idx_dim, index_perm(c.idx_dim, c.idx_rotary_dim)  # keys and queries in decode's channel order
    wq_idx = iw["query"].reshape(c.idx_heads, d, c.hidden)[:, ip].reshape(-1, c.hidden)
    return {
        "wq": fold_rows(q.T, gain),
        "wkv": fold_rows(kv.T, gain),
        "wo": aw["o"].T.contiguous().bfloat16(),
        "wk_idx": iw["key"][ip].T.contiguous().bfloat16(),
        "wq_idx": wq_idx.T.contiguous().bfloat16(),
    }


def device_inputs(cfg: M4Config, w, layer: int) -> dict:
    """Prefill's layout function for the shared bfp contract test (shared/m4ref/test_bfp4_contract.py): every bf16
    [K, N] matrix prefill hands to the ttnn conversion for `layer`, from the code paths that feed it
    (attention_host_weights; the M3 state dicts, transposed to [in, out] as M3's DenseMLP / TtRoutedExpert / router
    do). [8,1] SP8 x TP1: no N split, so these are the per-chip tensors (routed: chip c holds experts 48c..48c+47).
    Keys follow m4ref.fold: qkv.q, qkv.kv, o, index_q, index_k, router, {shared,dense}_{gate,up,down},
    routed<e>_{gate,up,down}. Torch only (no ttnn import)."""
    hw = attention_host_weights(cfg, w.attention(layer), w.indexer(layer))
    out = {"qkv.q": hw["wq"], "qkv.kv": hw["wkv"], "o": hw["wo"], "index_q": hw["wq_idx"], "index_k": hw["wk_idx"]}
    if cfg.is_moe(layer):
        sd = moe_state_dict(w, layer, cfg)
        out["router"] = sd["gate.weight"].T
        for p in ("gate", "up", "down"):
            out[f"shared_{p}"] = sd[f"shared_experts.{p}_proj.weight"].T
        for e in range(cfg.n_experts):
            for p, k in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
                out[f"routed{e}_{p}"] = sd[f"experts.{e}.{k}.weight"].T
    else:
        sd = dense_state_dict(w, layer)
        for p in ("gate", "up", "down"):
            out[f"dense_{p}"] = sd[f"{p}_proj.weight"].T
    return out
