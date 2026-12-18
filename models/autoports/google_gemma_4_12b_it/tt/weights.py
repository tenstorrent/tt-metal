"""Host-side weight preparation (fp32 math, then the caller picks the device dtype).

Folds that are exact in real arithmetic:
- input_layernorm gamma -> rows of W_qkv^T. The input RMSNorm's per-row scale 1/rms(x) is dropped: q_norm, k_norm and
  v_norm (all RMSNorms over the head dim) are invariant to a per-row scale of their input (up to eps).
- pre_feedforward_layernorm gamma -> rows of W_gate^T and W_up^T; the per-row 1/rms(x) is applied to the gate/up
  outputs before gelu (decode) or by an RMSNorm without weight (prefill).
- final norm gamma -> rows of the LM head (tied embedding)^T; 1/rms applied to the logits row.
All matrices are returned in [in, out] (x @ W) orientation, split for chip c of TP=2.
"""
from functools import lru_cache

import torch
from safetensors import safe_open

from .model_config import Gemma4Config, checkpoint_dir

P = "model.language_model."


@lru_cache(maxsize=1)
def _file():
    import glob
    import os

    files = sorted(glob.glob(os.path.join(checkpoint_dir(), "*.safetensors")))
    assert len(files) == 1, files
    return safe_open(files[0], "pt")


def get(name):
    return _file().get_tensor(P + name).float()


def layer_weights(i, cfg: Gemma4Config, chip: int):
    """Per-chip fp32 weights of layer i (x @ W orientation)."""
    tp = cfg.tp
    L = f"layers.{i}."
    g_in = get(L + "input_layernorm.weight")
    g_ff = get(L + "pre_feedforward_layernorm.weight")
    wq = get(L + "self_attn.q_proj.weight").T * g_in[:, None]  # [H, nh*hd]
    wk = get(L + "self_attn.k_proj.weight").T * g_in[:, None]
    wo = get(L + "self_attn.o_proj.weight").T  # [nh*hd, H]
    hd = cfg.head_dim(i)
    qh = cfg.n_heads // tp
    q_cols = slice(chip * qh * hd, (chip + 1) * qh * hd)
    out = {}
    if cfg.is_global(i):
        out["wq"] = wq[:, q_cols].contiguous()
        out["wk"] = wk.contiguous()  # single kv head, replicated; V derived from it
        out["wv"] = None
    else:
        wv = get(L + "self_attn.v_proj.weight").T * g_in[:, None]
        kvh = cfg.s_kv_heads // tp
        kv_cols = slice(chip * kvh * hd, (chip + 1) * kvh * hd)
        out["wq"] = wq[:, q_cols].contiguous()
        out["wk"] = wk[:, kv_cols].contiguous()
        out["wv"] = wv[:, kv_cols].contiguous()
    out["wo"] = wo[q_cols, :].contiguous()
    ic = cfg.inter // tp
    cols = slice(chip * ic, (chip + 1) * ic)
    out["wg"] = (get(L + "mlp.gate_proj.weight").T * g_ff[:, None])[:, cols].contiguous()
    out["wu"] = (get(L + "mlp.up_proj.weight").T * g_ff[:, None])[:, cols].contiguous()
    out["wd"] = get(L + "mlp.down_proj.weight").T[cols, :].contiguous()
    out["q_norm"] = get(L + "self_attn.q_norm.weight")
    out["k_norm"] = get(L + "self_attn.k_norm.weight")
    out["post_attn_norm"] = get(L + "post_attention_layernorm.weight")
    out["post_ff_norm"] = get(L + "post_feedforward_layernorm.weight")
    out["layer_scalar"] = float(get(L + "layer_scalar").item())
    return out


def embedding_scaled():
    """[V, H] bf16 table with HF's embed scale applied (bf16 x bf16 product, as HF does)."""
    e = _file().get_tensor(P + "embed_tokens.weight")  # bf16
    return e * torch.tensor(Gemma4Config().embed_scale_bf16, dtype=torch.bfloat16)


def lm_head(cfg: Gemma4Config, chip: int):
    """[H, V/tp] fp32 with the final norm gamma folded into rows."""
    g = get("norm.weight")
    e = _file().get_tensor(P + "embed_tokens.weight")
    vc = cfg.vocab // cfg.tp
    w = e[chip * vc : (chip + 1) * vc].float().T * g[:, None]
    return w.contiguous()


def rope_tables(cfg: Gemma4Config, kind: str, max_pos: int):
    """cos, sin [max_pos, head_dim] fp32 in HF rotate_half convention (dims d and d+hd/2 pair)."""
    if kind == "sliding":
        hd, theta = cfg.s_head_dim, cfg.s_rope_theta
        inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float) / hd))
    else:
        hd, theta = cfg.g_head_dim, cfg.g_rope_theta
        rope_angles = int(cfg.g_partial_rotary * hd // 2)
        inv_rot = 1.0 / (theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float) / hd))
        inv = torch.cat([inv_rot, torch.zeros(hd // 2 - rope_angles)])
    pos = torch.arange(max_pos, dtype=torch.float)
    f = torch.outer(pos, inv)
    emb = torch.cat([f, f], dim=-1)
    return emb.cos(), emb.sin()
