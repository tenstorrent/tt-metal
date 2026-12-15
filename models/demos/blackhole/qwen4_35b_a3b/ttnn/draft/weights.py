# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: the Dflash2 draft checkpoint -> per-rank weight shards (torch, bf16, ``x @ W`` orientation). No ttnn import.

``load_raw(dir)`` reads ``<dir>/model.safetensors`` (790 MB bf16, tensor names pinned by ``g0/eval_al.Draft``); ``shard_weights(raw, cfg, tp, rank)``
cuts rank ``rank``'s slice (``config.Shard``). Every tensor of the checkpoint lands in exactly one field (``used`` check), so a renamed or new
tensor of a future draft fails loudly. The draft does NOT ship an embedding or an lm_head: it uses the target's (``TokenEmbedding`` /
``FinalHead`` of ``embedding_head.py``), so none appears here.

Per-layer field layout (columns, ``x @ W``):  w_qkv = [q heads of this rank | k of the rank's KV head | v of the rank's KV head]  (768 at tp = 4),
w_o rows = the rank's q-head slice, w_gu = [gate slice | up slice]  (2 x 1536), w_down rows = the same inter slice; conv weights replicated:
kp [hidden, 512] with output columns (pre/post conv, tap, group) = ``eval_al._conv_prepare``'s ``view(t, 2, taps, ngroups)``; base [2, taps, hidden].
Context path (plan D5): ``w_kv_all`` = the per-layer [k | v] slice of every layer concatenated: ONE matmul [hidden -> layers x 2 x kv_heads x hd].
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import DraftConfig, Shard

DT = torch.bfloat16


def load_raw(draft_dir, dtype=DT) -> dict:
    from safetensors import safe_open

    out = {}
    with safe_open(str(Path(draft_dir) / "model.safetensors"), "pt") as f:
        for k in f.keys():
            # clone: safetensors hands out views of the mmap'd FILE; ttnn.from_torch on file-backed pages spends minutes in the kernel pinning them (G-E1 window 1: 30 min, 1 GB table)
            out[k] = f.get_tensor(k).to(dtype).contiguous().clone()
    return out


@dataclass
class LayerShard:
    in_ln: torch.Tensor  # [hidden]
    post_ln: torch.Tensor
    w_qkv: torch.Tensor  # [hidden, qkv_cols]
    q_norm: torch.Tensor  # [hd]
    k_norm: torch.Tensor
    w_o: torch.Tensor  # [q_heads * hd, hidden]
    w_gu: torch.Tensor  # [hidden, 2 * inter_per]
    w_down: torch.Tensor  # [inter_per, hidden]
    a_kp: torch.Tensor  # [hidden, conv_proj]
    m_kp: torch.Tensor
    a_base: torch.Tensor  # [2, taps, hidden]
    m_base: torch.Tensor


@dataclass
class RankShard:
    shard: Shard
    fc: torch.Tensor  # [ntaps * hidden, hidden]
    hidden_norm: torch.Tensor
    norm: torch.Tensor
    sel_proj: torch.Tensor  # [hidden, rank]
    pred_cb: torch.Tensor  # [vocab_per, rank]   vocab shard (rows vocab_lo ..)
    succ_cb: torch.Tensor
    layers: list
    w_kv_all: torch.Tensor  # [hidden, layers * 2 * kv_heads * hd]  (per layer: k cols then v cols)

    def nbytes(self) -> int:
        n = sum(
            t.numel()
            for t in (self.fc, self.hidden_norm, self.norm, self.sel_proj, self.pred_cb, self.succ_cb, self.w_kv_all)
        )
        for L in self.layers:
            n += sum(getattr(L, f).numel() for f in L.__dataclass_fields__)
        return 2 * n


def shard_weights(raw: dict, cfg: DraftConfig, tp: int, rank: int, *, keep_codebooks=True) -> RankShard:
    s = Shard(cfg, tp, rank)
    s.check_gqa()
    used = set()

    def T(k):
        used.add(k)
        return raw[k]

    hd, qh, kvh = cfg.hd, s.q_heads, s.kv_heads
    k_lo, k_hi = s.kv_lo * hd, (s.kv_lo + kvh) * hd
    q_lo, q_hi = s.q_lo * hd, (s.q_lo + qh) * hd
    i_lo, i_hi = rank * s.inter_per, (rank + 1) * s.inter_per
    layers, kv_cols = [], []
    for i in range(cfg.layers):
        p = f"layers.{i}."
        q, k, v = T(p + "self_attn.q_proj.weight"), T(p + "self_attn.k_proj.weight"), T(p + "self_attn.v_proj.weight")
        w_k, w_v = k[k_lo:k_hi].t(), v[k_lo:k_hi].t()
        kv_cols += [w_k, w_v]
        layers.append(
            LayerShard(
                in_ln=T(p + "input_layernorm.weight"),
                post_ln=T(p + "post_attention_layernorm.weight"),
                w_qkv=torch.cat([q[q_lo:q_hi].t(), w_k, w_v], 1).contiguous(),
                q_norm=T(p + "self_attn.q_norm.weight"),
                k_norm=T(p + "self_attn.k_norm.weight"),
                w_o=T(p + "self_attn.o_proj.weight")[:, q_lo:q_hi].t().contiguous(),
                w_gu=torch.cat(
                    [T(p + "mlp.gate_proj.weight")[i_lo:i_hi].t(), T(p + "mlp.up_proj.weight")[i_lo:i_hi].t()], 1
                ).contiguous(),
                w_down=T(p + "mlp.down_proj.weight")[:, i_lo:i_hi].t().contiguous(),
                a_kp=T(p + "attention_conv.kernel_projection.weight").t().contiguous(),
                m_kp=T(p + "mlp_conv.kernel_projection.weight").t().contiguous(),
                a_base=T(p + "attention_conv.base_kernel"),
                m_base=T(p + "mlp_conv.base_kernel"),
            )
        )
    v_lo, v_hi = s.vocab_lo, s.vocab_lo + s.vocab_per
    pred, succ = T("candidate_selector.predecessor_codebook"), T("candidate_selector.successor_codebook")
    rs = RankShard(
        shard=s,
        fc=T("fc.weight").t().contiguous(),
        hidden_norm=T("hidden_norm.weight"),
        norm=T("norm.weight"),
        sel_proj=T("candidate_selector.hidden_projection.weight").t().contiguous(),
        pred_cb=pred[v_lo:v_hi].contiguous() if keep_codebooks else pred[:0],
        succ_cb=succ[v_lo:v_hi].contiguous() if keep_codebooks else succ[:0],
        layers=layers,
        w_kv_all=torch.cat(kv_cols, 1).contiguous(),
    )
    assert used == set(raw), f"draft tensors with no home: {sorted(set(raw) - used)}"
    return rs


# ----------------------------------------------------------------------------------------------------------------------------------
def synth_draft(out_dir, cfg: DraftConfig, seed: int = 0, base_config: str | None = None, scale: float = 0.05):
    """A random draft checkpoint of shape ``cfg`` in ``out_dir`` (config.json + model.safetensors) that ``g0/eval_al.Draft`` loads: the tiny
    fixture of the host tests (no 790 MB read). ``base_config`` = the real config.json (copied, dims overridden)."""
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)

    def R(*shape, sc=scale):
        return (torch.randn(*shape, generator=g) * sc).to(DT)

    c = json.loads(Path(base_config).read_text()) if base_config else {}
    d = c.setdefault("dflash_config", {})
    c.update(
        hidden_size=cfg.hidden,
        vocab_size=cfg.vocab,
        draft_vocab_size=cfg.vocab,
        num_hidden_layers=cfg.layers,
        intermediate_size=cfg.inter,
        num_attention_heads=cfg.nh,
        num_key_value_heads=cfg.nkv,
        head_dim=cfg.hd,
        sliding_window=cfg.window,
        rms_norm_eps=cfg.eps,
        rope_parameters={
            "rope_theta": cfg.theta,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": False,
        },
        layer_types=["sliding_attention"] * cfg.layers,
        is_causal=True,
        use_gemma_norm=False,
        attention_bias=False,
        partial_rotary_factor=1.0,
        block_size=cfg.block,
    )
    d.update(
        block_size=cfg.block,
        target_layer_ids=list(cfg.taps),
        mask_token_id=cfg.mask_id,
        attention_mode="gqa",
        conv_kernel_size=cfg.conv_k,
        conv_group_size=cfg.conv_gs,
        selector_rank=cfg.rank,
        selector_top_k=cfg.topk,
        output_multiplier=cfg.mult,
        final_logit_softcapping=None,
        projector_type=None,
        attention_sink_bias=False,
        attention_value_scale=None,
    )
    (out / "config.json").write_text(json.dumps(c))
    h, hd = cfg.hidden, cfg.hd
    t = {
        "fc.weight": R(h, cfg.ntaps * h),
        "hidden_norm.weight": 1 + R(h),
        "norm.weight": 1 + R(h),
        "candidate_selector.hidden_projection.weight": R(cfg.rank, h, sc=0.2),
        "candidate_selector.predecessor_codebook": R(cfg.vocab, cfg.rank, sc=0.3),
        "candidate_selector.successor_codebook": R(cfg.vocab, cfg.rank, sc=0.3),
    }
    for i in range(cfg.layers):
        p = f"layers.{i}."
        t.update(
            {
                p + "input_layernorm.weight": 1 + R(h),
                p + "post_attention_layernorm.weight": 1 + R(h),
                p + "self_attn.q_proj.weight": R(cfg.nh * hd, h, sc=0.1),
                p + "self_attn.k_proj.weight": R(cfg.nkv * hd, h, sc=0.1),
                p + "self_attn.v_proj.weight": R(cfg.nkv * hd, h, sc=0.1),
                p + "self_attn.o_proj.weight": R(h, cfg.nh * hd, sc=0.1),
                p + "self_attn.q_norm.weight": 1 + R(hd),
                p + "self_attn.k_norm.weight": 1 + R(hd),
                p + "mlp.gate_proj.weight": R(cfg.inter, h, sc=0.1),
                p + "mlp.up_proj.weight": R(cfg.inter, h, sc=0.1),
                p + "mlp.down_proj.weight": R(h, cfg.inter, sc=0.1),
                p + "attention_conv.base_kernel": R(2, cfg.conv_k, h, sc=0.5),
                p + "attention_conv.kernel_projection.weight": R(cfg.conv_proj, h, sc=0.1),
                p + "mlp_conv.base_kernel": R(2, cfg.conv_k, h, sc=0.5),
                p + "mlp_conv.kernel_projection.weight": R(cfg.conv_proj, h, sc=0.1),
            }
        )
    save_file({k: v.contiguous() for k, v in t.items()}, str(out / "model.safetensors"))
    return out
