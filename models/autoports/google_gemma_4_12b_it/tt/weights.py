# SPDX-License-Identifier: Apache-2.0
"""Weights for google/gemma-4-12B-it on one Blackhole chip, shared by prefill (ttnn ops) and decode (fused programs).

Layout: every projection is a ttnn tensor [K, N] (input dim first), TILE layout, DRAM *interleaved*. With N tiles a
multiple of 8, tile page p = k*Nt + n lives in DRAM bank p % 8 = n % 8 at bank offset (p // 8) * page_size, so bank b
holds the columns n = b (mod 8) of every row contiguously: a decode reader next to bank b streams its columns as one
contiguous run per K row, while prefill uses the same tensor through ttnn.matmul.

Folding (in fp32, before rounding): input_layernorm.weight into q/k/v rows, pre_feedforward_layernorm.weight into
gate/up rows, final norm weight into the LM head rows, sqrt(hidden) into the embedding table. post_attention and
post_feedforward norm weights stay vectors (they act after the normalisation of a matmul output, before the residual).
"""
import json
import math
import os
from dataclasses import dataclass, field

import torch
from safetensors import safe_open

import ttnn

HF_MODEL = "google/gemma-4-12B-it"
HF_REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
PREFIX = "model.language_model."


def snapshot_dir():
    if os.environ.get("GEMMA4_MODEL_PATH"):
        return os.environ["GEMMA4_MODEL_PATH"]
    home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    return os.path.join(home, "hub", "models--google--gemma-4-12B-it", "snapshots", HF_REVISION)


@dataclass
class Gemma4Config:
    hidden: int = 3840
    inter: int = 15360
    n_layers: int = 48
    n_heads: int = 16
    sl_kv_heads: int = 8
    sl_head_dim: int = 256
    fa_kv_heads: int = 1
    fa_head_dim: int = 512
    window: int = 1024
    vocab: int = 262144
    eps: float = 1e-6
    softcap: float = 30.0
    sl_theta: float = 10000.0
    fa_theta: float = 1000000.0
    fa_partial: float = 0.25
    max_context: int = 262144
    layer_types: list = field(default_factory=list)

    @classmethod
    def from_snapshot(cls, path=None):
        path = path or snapshot_dir()
        tc = json.load(open(os.path.join(path, "config.json")))["text_config"]
        c = cls(
            hidden=tc["hidden_size"],
            inter=tc["intermediate_size"],
            n_layers=tc["num_hidden_layers"],
            n_heads=tc["num_attention_heads"],
            sl_kv_heads=tc["num_key_value_heads"],
            sl_head_dim=tc["head_dim"],
            fa_kv_heads=tc["num_global_key_value_heads"],
            fa_head_dim=tc["global_head_dim"],
            window=tc["sliding_window"],
            vocab=tc["vocab_size"],
            eps=tc["rms_norm_eps"],
            softcap=tc["final_logit_softcapping"],
            sl_theta=tc["rope_parameters"]["sliding_attention"]["rope_theta"],
            fa_theta=tc["rope_parameters"]["full_attention"]["rope_theta"],
            fa_partial=tc["rope_parameters"]["full_attention"]["partial_rotary_factor"],
            max_context=tc["max_position_embeddings"],
            layer_types=list(tc["layer_types"]),
        )
        assert tc["attention_k_eq_v"] and not tc["enable_moe_block"] and tc["hidden_size_per_layer_input"] == 0
        assert tc["num_kv_shared_layers"] == 0 and tc["tie_word_embeddings"]
        return c

    def is_full(self, i):
        return self.layer_types[i] == "full_attention"

    def head_dim(self, i):
        return self.fa_head_dim if self.is_full(i) else self.sl_head_dim

    def kv_heads(self, i):
        return self.fa_kv_heads if self.is_full(i) else self.sl_kv_heads


# Precision policy: dtype per weight kind. Changed only through measured accuracy (REPORT.md).
DEFAULT_PRECISION = {
    "wq": "bfp8",
    "wk": "bfp8",
    "wv": "bfp8",
    "wo": "bfp8",
    "wg": "bfp8",
    "wu": "bfp8",
    "wd": "bfp8",
    "lm_head": "bfp8",
}
DT = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b, "bf16": ttnn.bfloat16}


def precision_from_env():
    p = dict(DEFAULT_PRECISION)
    if os.environ.get("GEMMA4_PRECISION"):
        p.update(json.loads(os.environ["GEMMA4_PRECISION"]))
    return p


def rope_inv_freq(cfg, full):
    if full:
        hd = cfg.fa_head_dim
        n_rot = int(cfg.fa_partial * hd // 2)
        inv = 1.0 / (cfg.fa_theta ** (torch.arange(0, 2 * n_rot, 2, dtype=torch.int64).float() / hd))
        return inv  # the remaining hd//2 - n_rot frequencies are zero (identity)
    hd = cfg.sl_head_dim
    return 1.0 / (cfg.sl_theta ** (torch.arange(0, hd, 2, dtype=torch.int64).float() / hd))


def rope_cos_sin(cfg, full, positions):
    """fp32 cos/sin [len(positions), n_rot] exactly as HF computes them (inv_freq @ pos in fp32)."""
    inv = rope_inv_freq(cfg, full)
    f = positions.float()[:, None] @ inv[None, :]
    return f.cos(), f.sin()


class Checkpoint:
    def __init__(self, path=None):
        self.path = path or snapshot_dir()
        self.f = safe_open(os.path.join(self.path, "model.safetensors"), "pt")

    def get(self, name):
        return self.f.get_tensor(PREFIX + name)


def _to_dev(t, dtype, dev, cache=None, layout=ttnn.TILE_LAYOUT):
    """Host fp32 [K, N] -> device tensor, DRAM interleaved. Optional on-disk cache (ttnn tensor cache)."""
    kw = dict(dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if cache is not None:
        return ttnn.as_tensor(t, cache_file_name=cache, **kw)
    return ttnn.from_torch(t, **kw)


def cache_dir():
    d = os.environ.get("GEMMA4_TENSOR_CACHE", "/home/ttuser/bringup-gemma4-12b-p150/work/tensor_cache")
    os.makedirs(d, exist_ok=True)
    return d


def layer_host_weights(ck, cfg, i):
    """fp32 host tensors for layer i with norms folded. Shapes [K, N]."""
    g = lambda n: ck.get(f"layers.{i}.{n}").float()
    w_in = g("input_layernorm.weight")
    w_pf = g("pre_feedforward_layernorm.weight")
    out = {
        "wq": (g("self_attn.q_proj.weight").T * w_in[:, None]),
        "wk": (g("self_attn.k_proj.weight").T * w_in[:, None]),
        "wo": g("self_attn.o_proj.weight").T.contiguous(),
        "wg": (g("mlp.gate_proj.weight").T * w_pf[:, None]),
        "wu": (g("mlp.up_proj.weight").T * w_pf[:, None]),
        "wd": g("mlp.down_proj.weight").T.contiguous(),
        "q_norm": g("self_attn.q_norm.weight"),
        "k_norm": g("self_attn.k_norm.weight"),
        "post_attn": g("post_attention_layernorm.weight"),
        "post_ff": g("post_feedforward_layernorm.weight"),
        "scalar": float(g("layer_scalar")[0]),
    }
    if not cfg.is_full(i):
        out["wv"] = g("self_attn.v_proj.weight").T * w_in[:, None]
    return out


class Gemma4Weights:
    """Device weights. self.layers[i] is a dict of ttnn tensors plus host vectors; see layer_host_weights."""

    def __init__(self, dev, cfg=None, precision=None, n_layers=None, load_lm_head=True, use_cache=True):
        self.dev = dev
        self.cfg = cfg or Gemma4Config.from_snapshot()
        self.precision = precision or precision_from_env()
        ck = Checkpoint()
        cd = cache_dir() if use_cache else None
        tag = lambda name, kind: (os.path.join(cd, f"{name}_{self.precision.get(kind, 'bf16')}") if cd else None)
        self.layers = []
        # GEMMA4_BF16_LAYERS="12-23,30": every matrix of these layers in bf16 (accuracy-sensitive layers)
        bf16_layers = set()
        for part in filter(None, os.environ.get("GEMMA4_BF16_LAYERS", "").split(",")):
            a, _, b = part.partition("-")
            bf16_layers.update(range(int(a), int(b or a) + 1))
        self.bf16_layers = sorted(bf16_layers)
        for i in range(n_layers if n_layers is not None else self.cfg.n_layers):
            hw = layer_host_weights(ck, self.cfg, i)
            L = {}
            for k in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                if k in hw:
                    kind = "bf16" if i in bf16_layers else self.precision[k]
                    L[k] = _to_dev(hw[k], DT[kind], dev, (os.path.join(cd, f"l{i}_{k}_{kind}") if cd else None))
            for k in ("q_norm", "k_norm", "post_attn", "post_ff", "scalar"):
                L[k] = hw[k]
            self.layers.append(L)
            del hw
        emb = ck.get("embed_tokens.weight").float()
        self.final_norm = ck.get("norm.weight").float()
        # Embedding table, row-major bf16, sqrt(hidden) folded in fp32.
        self.embed = _to_dev(
            (emb * math.sqrt(self.cfg.hidden)).to(torch.bfloat16),
            ttnn.bfloat16,
            dev,
            tag("embed_scaled", "embed"),
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        self.lm_head = None
        if load_lm_head:
            self.lm_head = _to_dev(
                (emb * self.final_norm[None, :]).T.contiguous(),
                DT[self.precision["lm_head"]],
                dev,
                tag("lm_head", "lm_head"),
            )
        del emb
