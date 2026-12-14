# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch ground-truth reference for tencent/Hy4's DFly2 drafter (``model.dfly_layers.*``) and for speculative greedy
decoding with it (tenstorrent/tt-metal#68939; specification: hy4_specs/dfly2_device_spec.md sections 1 and 5).

Pure torch, fp32, runs on CPU. Hy4 has no MTP layer (``num_nextn_predict_layers`` 0); its drafter is a separate
5-layer block-parallel model of 82 tensors in shard 245 of the checkpoint, sharing the backbone's embedding, LM
head and the latent KV rows of five backbone layers. Source of the semantics: vLLM main @ 8d4732c
(``vllm/models/hy_v4/``, V/ below), the server; AngelSpec @ 9f11dd0 (``angelspec/models/draft/``), the trainer.

One draft pass of one conversation (spec 1.1 to 1.6). ``a`` = the anchor position = the position of the bonus token
t_a (the last token the backbone chose, which no backbone pass has run yet); ``a - 1`` = the source row; N drafts;
W = N + 1 rows at positions a .. a + N:

    x[0]  = e0 + gate * eh_proj(cat(enorm(e0), hnorm(h)))     e0 = E[t_a], h = the backbone's final normed hidden of
    x[j]  = E[mask]                          j = 1 .. N        the source row (V/nvidia/dfly.py HYV4DFlyFusion; mask
                                                               token 120009; V/common/dfly_inputs.py:94-95)
    for i in 0 .. 4:                                           one residual stream, pre-norm, no iHC
        x = x + attn_i(input_layernorm_i(x))                   (V/nvidia/model.py _forward_normal)
        x = x + mlp_i(post_attention_layernorm_i(x))           dense SwiGLU, no clamp (V/nvidia/moe.py)
    z = final_norm(x)
    prev = t_a
    for s in 0 .. N - 1:                                       serial, the row s + 1 of z each (dfly_speculator.py)
        c = z[s+1] + down(silu(gate(u)) * up(u)),  u = cat(hidden_norm(z[s+1]), embed_norm(E[prev]))
        d[s+1] = argmax lm_head(c)                             the backbone's head, no norm in between
        prev = d[s+1]

``attn_i`` is the backbone's gated MLA with draft layer i's own weights (sink, sigmoid gate, scale 256^-0.5),
bound to the SAME latent store as backbone layer L[i], L = (61, 65, 69, 73, 77) (KV Share): it first writes its own
latent rows for positions a .. a + N into that store (scratch rows, rewritten by the verify that follows), then row j
reads (Index Share)

    history = { p in picks_{L[i]}(source row) : 0 <= p < a }     the same list for every row
    block   = { a, .., a + j }                                   causal, itself included

as the list ``reuse_indices`` builds: a Python transcription of vLLM's ``_build_dfly_reuse_indices_kernel``
(V/common/dfly_inputs.py:161-213). Attention runs in the ABSORBED latent form the engine uses (kv_b_proj's key side
folded into the query, its value side applied after the probabilities, the rows read as 576-wide latents); the
EXPANDED form (keys and values through kv_b_proj, as HF and AngelSpec's dense path) is kept beside it for the proof.

The device's algebraic form (spec 3.4) is ``Folded``: the fusion and the correction as token tables plus a hidden
half scaled by the row's 1 / RMS, either the row's own (``row_scale``, the first form) or one constant (the fallback).

Not loaded: ``confidence_head`` (neither public server reads it: V/nvidia/dfly.py ``_ignored_prefixes``).

Where the sources disagree or are silent:

* The two latent norms (q_a_layernorm, kv_a_layernorm) use ``rms_norm_eps`` 1e-5 for Hy4 (vLLM, transformers
  v5.24.0 hy_v4_vl); the preview's reference/attention.py default 1e-6 is not Hy4's. ``Dfly2Config`` sets 1e-5.
* RoPE: the checkpoint's pairing is interleaved (vLLM, hy_v4_vl). AngelSpec permutes the rope dims to the split
  layout and rotates halves, which is the same rotation in another order of the dims. Passed explicitly here, never
  read from HY4_ROPE_PAIRING.
* M-RoPE: a text token's angle is ``position + delta`` (delta one constant a request, 0 without images; spec 2.3);
  ``rope_delta`` below. The store addresses stay token positions.
* The selection: vLLM filters the history to ``< a``; SGLang (the Hy4-flash class) does not. The source row's picks
  lie below a by construction, so the two agree.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.experimental.hy4_preview.reference.attention import (
    AttentionConfig,
    Hy4Attention,
    apply_rope,
    rms_norm,
    rope_cos_sin,
)

CHECKPOINT_PREFIX = "model.dfly_layers."
SHARD_FILE = "model-00245-of-00245.safetensors"  # every dfly tensor of tencent/Hy4 and nothing else (Hy4.index.json)
# Tensors of the shard the reference does not load (spec 1.7: no public server reads them).
IGNORED = ("confidence_head.proj.weight", "confidence_head.proj.bias")
NONE = -1  # an unused slot of a selection list (vLLM's -1)


@dataclass
class Dfly2Config:
    """DFly2 hyperparameters. Defaults are tencent/Hy4's config.json values (``dfly_*`` and the text backbone's)."""

    hidden_size: int = 6144
    vocab_size: int = 120832
    intermediate_size: int = 18432  # the dense FFN of a draft layer (shard 245: gate_proj [18432, 6144])
    num_layers: int = 5  # dfly_num_hidden_layers
    attention: AttentionConfig = field(default_factory=lambda: AttentionConfig(norm_eps=1e-5))
    norm_eps: float = 1e-5  # rms_norm_eps: every norm of the drafter
    target_layers: tuple = (61, 65, 69, 73, 77)  # dfly_target_index_layer == dfly_target_kv_layers
    target_index_topk: int = 2048  # dfly_target_index_topk
    context_local_window: int = 0  # dfly_context_local_window (null in Hy4's config)
    mask_token_id: int = 120009  # dfly_mask_token_id
    block_size: int = 7  # dfly_block_size: the anchor row + 6 drafts
    hidden_correction_intermediate_size: int | None = None  # None: hidden_size (V/dfly_config.py default)
    rope_pairing: str = "interleaved"

    def __post_init__(self):
        assert self.attention.hidden_size == self.hidden_size, (self.attention.hidden_size, self.hidden_size)
        assert len(self.target_layers) == self.num_layers, self.target_layers

    @property
    def correction_size(self) -> int:
        return self.hidden_correction_intermediate_size or self.hidden_size

    @property
    def num_speculative_tokens(self) -> int:
        """N of the trained block (vLLM's default: dfly_block_size - 1; spec 1.8)."""
        return self.block_size - 1

    @classmethod
    def from_hf(cls, config: dict) -> "Dfly2Config":
        """From a checkpoint's config.json (the top level, or its text_config), with the checks vLLM makes
        (V/dfly_config.py) on the fields this reference relies on."""
        c = config.get("text_config", config)
        get = lambda name: c.get(name, config.get(name))
        assert get("dfly_mtp_fusion") == "slot0" and get("dfly_enable_hidden_correction") is True
        assert get("dfly_mlp_type") == "dense" and get("dfly_enable_ihc") is False
        assert get("dfly_attn_causal") in (None, True)
        index, kv = list(get("dfly_target_index_layer")), list(get("dfly_target_kv_layers"))
        assert index == kv, ("this reference reads a layer's picks and latents from the same layer", index, kv)
        rope = get("rope_parameters") or {}
        attention = AttentionConfig(
            hidden_size=get("hidden_size"),
            num_heads=get("num_attention_heads"),
            q_lora_rank=get("q_lora_rank"),
            kv_lora_rank=get("kv_lora_rank"),
            qk_nope_head_dim=get("qk_nope_head_dim"),
            qk_rope_head_dim=get("qk_rope_head_dim"),
            v_head_dim=get("v_head_dim"),
            norm_eps=get("rms_norm_eps"),
            rope_theta=float(rope.get("rope_theta", get("rope_theta") or 1e7)),
        )
        return cls(
            hidden_size=get("hidden_size"),
            vocab_size=get("vocab_size"),
            intermediate_size=get("dfly_intermediate_size") or get("intermediate_size"),
            num_layers=get("dfly_num_hidden_layers"),
            attention=attention,
            norm_eps=get("rms_norm_eps"),
            target_layers=tuple(index),
            target_index_topk=get("dfly_target_index_topk"),
            context_local_window=get("dfly_context_local_window") or 0,
            mask_token_id=get("dfly_mask_token_id"),
            block_size=get("dfly_block_size"),
            hidden_correction_intermediate_size=get("dfly_hidden_correction_intermediate_size"),
        )


# ---------------------------------------------------------------------------------------------------------------
# The selection list (spec 1.4): vLLM's builder, transcribed
# ---------------------------------------------------------------------------------------------------------------
def reuse_width(target_topk: int, local_window: int, query_width: int) -> int:
    """The list width vLLM gives a draft row: round_up(target_topk + window + W, 128) (V/nvidia/dfly.py:224-229);
    2176 for Hy4 at W = 6 or 7."""
    return -(-(target_topk + (local_window or 0) + query_width) // 128) * 128


def reuse_indices(
    snapshots: torch.Tensor,
    layer_snapshot_slots,
    active,
    source_rows,
    anchors,
    target_topk: int,
    local_window: int,
    query_width: int,
    out_width: int | None = None,
) -> torch.Tensor:
    """``_build_dfly_reuse_indices_kernel`` (V/common/dfly_inputs.py:161-213) in Python, statement by statement.

    snapshots [slots, rows, >= target_topk]: the picks of every row of the backbone pass, one slot per draft layer
    (``topk_snapshot`` of V/nvidia/attention.py:803-808), -1 unused; layer_snapshot_slots [layers]: the slot each
    draft layer reads; active / source_rows / anchors [requests]: per request whether it drafts, the backbone row of
    its last accepted token and its anchor position. Returns int32 [layers, requests * query_width, out_width]:
    row ``req * W + q`` of layer ``l`` is what draft row q of request req may read, as positions, -1 unused:

        cols 0 .. topk - 1            the source row's picks p with 0 <= p < anchor - window, in the snapshot's order
        next ``window`` cols          anchor - window .. anchor - 1 (clamped to -1)
        next cols                     anchor .. anchor + q (the causal block), then -1
    """
    out_width = reuse_width(target_topk, local_window, query_width) if out_width is None else out_width
    assert snapshots.shape[-1] >= target_topk, "the kernel reads target_topk columns of a snapshot row"
    layers, requests = len(layer_snapshot_slots), len(anchors)
    out = torch.full((layers, requests * query_width, out_width), NONE, dtype=torch.int32)
    cols = torch.arange(out_width)
    for layer in range(layers):  # program_id(2)
        slot = int(layer_snapshot_slots[layer])
        for req in range(requests):  # program_id(0)
            is_active = bool(active[req])
            anchor = int(anchors[req])
            source_row = int(source_rows[req])
            window_start = anchor - local_window
            for query_offset in range(query_width):  # program_id(1)
                is_history = cols < target_topk
                loaded = snapshots[slot, source_row, cols.clamp(max=target_topk - 1)].long()
                history = torch.where(is_history & is_active, loaded, torch.full_like(loaded, NONE))
                history = torch.where((history >= 0) & (history < window_start), history, NONE)
                window_col = cols - target_topk
                is_window = (window_col >= 0) & (window_col < local_window)
                window = torch.clamp(window_start + window_col, min=NONE)
                block_col = window_col - local_window
                is_causal = (block_col >= 0) & (block_col <= query_offset)
                value = torch.where(
                    is_history,
                    history,
                    torch.where(is_window, window, torch.where(is_causal, anchor + block_col, NONE)),
                )
                value = torch.where(torch.tensor(is_active), value, NONE)
                out[layer, req * query_width + query_offset] = value.to(torch.int32)
    return out


def block_indices(cfg: Dfly2Config, picks, anchor: int, width: int) -> torch.Tensor:
    """The lists of one conversation's block: picks[i] (int [<= topk], best first, -1 unused) is backbone layer
    L[i]'s selection for the source row. Returns int32 [layers, width, reuse_width]."""
    topk = cfg.target_index_topk
    snapshots = torch.full((len(picks), 1, topk), NONE, dtype=torch.int64)
    for i, p in enumerate(picks):
        p = torch.as_tensor(p).long().reshape(-1)[:topk]
        snapshots[i, 0, : p.numel()] = p
    return reuse_indices(snapshots, range(len(picks)), [True], [0], [anchor], topk, cfg.context_local_window, width)


# ---------------------------------------------------------------------------------------------------------------
# The modules
# ---------------------------------------------------------------------------------------------------------------
class DenseMLP(nn.Module):
    """down(silu(gate(x)) * up(x)): V/nvidia/moe.py HYV4FeedForward, no clamp."""

    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.gate_proj = nn.Parameter(torch.empty(width, hidden))
        self.up_proj = nn.Parameter(torch.empty(width, hidden))
        self.down_proj = nn.Parameter(torch.empty(hidden, width))
        for p in (self.gate_proj, self.up_proj, self.down_proj):
            nn.init.normal_(p, std=0.006)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.silu(F.linear(x, self.gate_proj)) * F.linear(x, self.up_proj), self.down_proj)


class Dfly2Layer(nn.Module):
    def __init__(self, cfg: Dfly2Config):
        super().__init__()
        self.input_layernorm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.post_attention_layernorm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.self_attn = Hy4Attention(cfg.attention)
        self.mlp = DenseMLP(cfg.hidden_size, cfg.intermediate_size)


class Fusion(nn.Module):
    """``mtp_fusion`` (mode slot0): x[0] = e0 + gate * eh_proj(cat(enorm(e0), hnorm(h))), embedding half first."""

    def __init__(self, cfg: Dfly2Config):
        super().__init__()
        d = cfg.hidden_size
        self.enorm = nn.Parameter(torch.ones(d))
        self.hnorm = nn.Parameter(torch.ones(d))
        self.eh_proj = nn.Parameter(torch.empty(d, 2 * d))
        self.gate = nn.Parameter(torch.ones(d))  # a vector, multiplied elementwise, no sigmoid
        nn.init.normal_(self.eh_proj, std=0.006)


class Correction(nn.Module):
    """``hidden_correction``: c = z + down(silu(gate(u)) * up(u)), u = cat(hidden_norm(z), embed_norm(E[prev]))."""

    def __init__(self, cfg: Dfly2Config):
        super().__init__()
        d, width = cfg.hidden_size, cfg.correction_size
        self.hidden_norm = nn.Parameter(torch.ones(d))
        self.embed_norm = nn.Parameter(torch.ones(d))
        self.gate_proj = nn.Parameter(torch.empty(width, 2 * d))
        self.up_proj = nn.Parameter(torch.empty(width, 2 * d))
        self.down_proj = nn.Parameter(torch.empty(d, width))
        for p in (self.gate_proj, self.up_proj, self.down_proj):
            nn.init.normal_(p, std=0.006)


def _parameters(num_layers: int) -> dict:
    """Checkpoint name under ``model.dfly_layers.`` -> parameter path in Hy4Dfly2."""
    names = {}
    for i in range(num_layers):
        for norm in ("input_layernorm", "post_attention_layernorm"):
            names[f"{i}.{norm}.weight"] = f"layers.{i}.{norm}"
        for p in Hy4Attention.PARAMETER_NAMES:
            suffix = "" if p == "learnable_sink_param" else ".weight"
            names[f"{i}.self_attn.{p}{suffix}"] = f"layers.{i}.self_attn.{p}"
        for p in ("gate_proj", "up_proj", "down_proj"):
            names[f"{i}.mlp.{p}.weight"] = f"layers.{i}.mlp.{p}"
    names["final_norm.weight"] = "final_norm"
    for p in ("enorm", "hnorm", "eh_proj"):
        names[f"mtp_fusion.{p}.weight"] = f"mtp_fusion.{p}"
    names["mtp_fusion.gate"] = "mtp_fusion.gate"
    for p in ("hidden_norm", "embed_norm", "gate_proj", "up_proj", "down_proj"):
        names[f"hidden_correction.{p}.weight"] = f"hidden_correction.{p}"
    return names


# Checkpoint name (under ``model.dfly_layers.``) -> parameter path: the 80 tensors the reference loads.
DFLY2_PARAMETERS = _parameters(5)


@dataclass
class LayerRecord:
    """What draft layer i did for a block (``forward_layers(record=...)``)."""

    x_in: torch.Tensor  # [W, hidden] the layer's input
    latent: torch.Tensor  # [W, kv_lora + rope] the scratch rows it wrote at a .. a + N
    attn: torch.Tensor  # [W, hidden] the attention sublayer's output
    x_out: torch.Tensor  # [W, hidden]


class Hy4Dfly2(nn.Module):
    """The drafter. Its forward is ``draft_block``; the pieces are public so a device stage can be checked against
    each."""

    def __init__(self, cfg: Dfly2Config | None = None):
        super().__init__()
        self.cfg = cfg = cfg or Dfly2Config()
        self.layers = nn.ModuleList([Dfly2Layer(cfg) for _ in range(cfg.num_layers)])
        self.mtp_fusion = Fusion(cfg)
        self.hidden_correction = Correction(cfg)
        self.final_norm = nn.Parameter(torch.ones(cfg.hidden_size))

    # ------------------------------------------------------------------------------------------
    # weights
    # ------------------------------------------------------------------------------------------
    @property
    def parameter_map(self) -> dict:
        return _parameters(self.cfg.num_layers)

    def load_one(self, name: str, value: torch.Tensor) -> None:
        """Take one parameter by its name under ``model.dfly_layers.``, cast to the parameter's dtype."""
        p = self.get_parameter(self.parameter_map[name])
        assert tuple(value.shape) == tuple(p.shape), f"{name}: {tuple(value.shape)} vs {tuple(p.shape)}"
        p.data = value.detach().to(p.dtype)

    def load(self, tensors: dict) -> "Hy4Dfly2":
        """Every parameter from ``tensors`` (name under ``model.dfly_layers.`` -> tensor); names in IGNORED are
        skipped, any other unknown name is an error."""
        unknown = set(tensors) - set(self.parameter_map) - set(IGNORED)
        missing = set(self.parameter_map) - set(tensors)
        assert not unknown and not missing, (sorted(unknown), sorted(missing))
        for name in self.parameter_map:
            self.load_one(name, tensors[name])
        return self

    @classmethod
    def from_shard(cls, path, cfg: Dfly2Config | None = None) -> "Hy4Dfly2":
        """The drafter with shard 245's weights in fp32, read one tensor at a time. The shard must hold exactly the
        mapped tensors and the ignored ones under ``model.dfly_layers.``."""
        import safetensors

        model = cls(cfg)
        with safetensors.safe_open(str(path), framework="pt") as f:
            names = [k for k in f.keys() if k.startswith(CHECKPOINT_PREFIX)]
            local = {k[len(CHECKPOINT_PREFIX) :] for k in names}
            assert local == set(model.parameter_map) | set(IGNORED), sorted(
                local ^ (set(model.parameter_map) | set(IGNORED))
            )
            for name in model.parameter_map:
                model.load_one(name, f.get_tensor(CHECKPOINT_PREFIX + name).float())
        return model.eval()

    def rounded(self, weights: Callable[[torch.Tensor], torch.Tensor]) -> "Hy4Dfly2":
        """A copy whose matrices are ``weights(matrix)`` (the device formats' values); norm weights, the fusion gate
        and the sinks stay. The host control of spec section 5; which format each stream gets is WP2's."""
        out = copy.deepcopy(self)
        with torch.no_grad():
            for name, p in out.named_parameters():
                if p.ndim == 2:
                    p.copy_(weights(p.detach()))
        return out

    # ------------------------------------------------------------------------------------------
    # the pieces
    # ------------------------------------------------------------------------------------------
    def fuse(self, e0: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Row 0's input: [R, hidden] embeddings of the bonus tokens and [R, hidden] the source rows' final hidden."""
        f, eps = self.mtp_fusion, self.cfg.norm_eps
        fused = F.linear(
            torch.cat([rms_norm(e0.float(), f.enorm, eps), rms_norm(hidden.float(), f.hnorm, eps)], -1), f.eh_proj
        )
        return e0.float() + f.gate * fused

    def block_input(self, embedding: torch.Tensor, bonus: int, hidden: torch.Tensor, width: int) -> torch.Tensor:
        """x [W, hidden]: the fused bonus row, then W - 1 mask rows."""
        ids = torch.tensor([int(bonus)] + [self.cfg.mask_token_id] * (width - 1))
        x = embedding[ids].float().clone()
        x[0] = self.fuse(x[:1], hidden.reshape(1, -1))[0]
        return x

    def rope(self, positions: torch.Tensor, rope_delta: int = 0):
        """(cos, sin) [W, rope] at the rows' RoPE positions (position + the request's M-RoPE delta)."""
        return rope_cos_sin(positions + int(rope_delta), self.cfg.attention, self.cfg.rope_pairing)

    def latent(self, i: int, a: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Draft layer i on its normed input a [W, hidden] -> (q_resid [W, q_lora], latent [W, kv_lora + rope]): the
        latent is (kv_a_layernorm(kv_pass) | RoPE(k_rope)), the store's row format."""
        attn, c = self.layers[i].self_attn, self.cfg.attention
        q_resid = rms_norm(F.linear(a, attn.q_a_proj), attn.q_a_layernorm, c.norm_eps)
        kv_pass, k_rope = F.linear(a, attn.kv_a_proj_with_mqa).split([c.kv_lora_rank, c.qk_rope_head_dim], dim=-1)
        k_rope = apply_rope(k_rope, cos, sin, self.cfg.rope_pairing)
        return q_resid, torch.cat([rms_norm(kv_pass, attn.kv_a_layernorm, c.norm_eps), k_rope], dim=-1)

    def queries(self, i: int, q_resid: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """[H, W, qk]: (q_nope | RoPE(q_rope)) of every head."""
        attn, c = self.layers[i].self_attn, self.cfg.attention
        q = F.linear(q_resid, attn.q_b_proj).view(-1, c.num_heads, c.qk_head_dim).transpose(0, 1)
        q_nope, q_rope = q.split([c.qk_nope_head_dim, c.qk_rope_head_dim], dim=-1)
        return torch.cat([q_nope, apply_rope(q_rope, cos, sin, self.cfg.rope_pairing)], dim=-1)

    def absorb_weights(self, i: int):
        """kv_b_proj of draft layer i per head: (W_k [H, nope, kv_lora], W_v [H, v, kv_lora])."""
        c = self.cfg.attention
        w = self.layers[i].self_attn.kv_b_proj.view(c.num_heads, c.kv_b_head_dim, c.kv_lora_rank)
        return w[:, : c.qk_nope_head_dim], w[:, c.qk_nope_head_dim :]

    def attend(self, i, a, q_resid, cos, sin, store, indices, form: str = "absorbed") -> torch.Tensor:
        """Draft layer i's attention sublayer. a [W, hidden] the normed input; store [P, kv_lora + rope] the latent
        rows of backbone layer L[i] by position (already holding this block's scratch rows); indices int [W, K]: the
        positions row j reads, -1 unused. Returns [W, hidden] (gate and o_proj applied).

        ``absorbed``: logits = (q_nope W_k | q_rope) . latent, ctx = probs @ k_pass, out = W_v ctx (the engine's form).
        ``expanded``: keys / values = kv_b_proj(k_pass) per head, the dense arithmetic of HF and AngelSpec.
        Both: softmax over the listed keys and one sink logit a head, the sink's share dropped."""
        attn, c = self.layers[i].self_attn, self.cfg.attention
        W = a.shape[0]
        idx = torch.as_tensor(indices).long()
        valid = idx >= 0
        sel = torch.where(valid[..., None], store[idx.clamp(min=0)].float(), torch.zeros(()))  # [W, K, width]
        k_pass, k_rope = sel.split([c.kv_lora_rank, c.qk_rope_head_dim], dim=-1)
        q = self.queries(i, q_resid, cos, sin)  # [H, W, qk]
        q_nope, q_rope = q.split([c.qk_nope_head_dim, c.qk_rope_head_dim], dim=-1)
        w_k, w_v = self.absorb_weights(i)
        if form == "absorbed":
            q_lat = torch.cat([torch.einsum("hwn,hnc->hwc", q_nope, w_k), q_rope], dim=-1)  # [H, W, width]
            logits = torch.einsum("hwc,wkc->hwk", q_lat, sel) * c.scaling
        elif form == "expanded":
            kv = F.linear(k_pass, attn.kv_b_proj).view(W, -1, c.num_heads, c.kv_b_head_dim).permute(2, 0, 1, 3)
            k_nope, values = kv.split([c.qk_nope_head_dim, c.v_head_dim], dim=-1)  # [H, W, K, .]
            keys = torch.cat([k_nope, k_rope[None].expand(c.num_heads, -1, -1, -1)], dim=-1)
            logits = torch.einsum("hwd,hwkd->hwk", q, keys) * c.scaling
        else:
            raise ValueError(form)
        logits = logits.masked_fill(~valid[None], torch.finfo(logits.dtype).min)
        sink = attn.learnable_sink_param.float().reshape(-1, 1, 1).expand(-1, W, 1)
        combined = torch.cat([logits, sink], dim=-1)
        probs = F.softmax(combined - combined.max(dim=-1, keepdim=True).values, dim=-1)[..., :-1]
        if form == "absorbed":
            ctx = torch.einsum("hwk,wkc->hwc", probs, k_pass)  # [H, W, kv_lora]
            out = torch.einsum("hvc,hwc->hwv", w_v, ctx)
        else:
            out = torch.einsum("hwk,hwkv->hwv", probs, values)
        out = out.transpose(0, 1).reshape(W, -1)  # [W, H * v], head-major
        return F.linear(out * torch.sigmoid(F.linear(a, attn.linear_gate)), attn.o_proj)

    def forward_layers(
        self, x, positions, stores, indices, rope_delta=0, form="absorbed", record=None, latents=None, count=None
    ):
        """The five layers and the final norm: x [W, hidden] at ``positions`` [W] -> z [W, hidden].

        stores[i]: backbone layer L[i]'s latent rows by position; draft layer i WRITES its rows for ``positions``
        into it (in place: KV Share, spec 1.5) before any row reads. indices[i] int [W, K]: the lists of
        ``block_indices``. ``record``, a list, receives one LayerRecord a layer (its ``latent`` as computed).
        latents (the host control's hook, fused/dfly2 control.py latent_pack): the rows are written into the store
        as ``latents(latent)`` (what the device's append stores, read back by the block's own rows); None: as
        computed. count: the first ``count`` layers only, the final norm behind the last (None: all)."""
        cos, sin = self.rope(positions, rope_delta)
        layers = self.layers if count is None else self.layers[: int(count)]
        for i, layer in enumerate(layers):
            a = rms_norm(x, layer.input_layernorm, self.cfg.norm_eps)
            q_resid, latent = self.latent(i, a, cos, sin)
            assert int(positions.max()) < stores[i].shape[0], "the block runs past the store"
            stores[i][positions] = (latent if latents is None else latents(latent)).to(stores[i].dtype)
            attn = self.attend(i, a, q_resid, cos, sin, stores[i], indices[i], form)
            h = x + attn
            out = h + layer.mlp(rms_norm(h, layer.post_attention_layernorm, self.cfg.norm_eps))
            if record is not None:
                record.append(LayerRecord(x, latent, attn, out))
            x = out
        return rms_norm(x, self.final_norm, self.cfg.norm_eps)

    def correct(self, z: torch.Tensor, prev_embed: torch.Tensor) -> torch.Tensor:
        """c [R, hidden] from z [R, hidden] and the embeddings of the previous tokens [R, hidden]."""
        hc, eps = self.hidden_correction, self.cfg.norm_eps
        u = torch.cat([rms_norm(z.float(), hc.hidden_norm, eps), rms_norm(prev_embed.float(), hc.embed_norm, eps)], -1)
        return z.float() + F.linear(F.silu(F.linear(u, hc.gate_proj)) * F.linear(u, hc.up_proj), hc.down_proj)

    # ------------------------------------------------------------------------------------------
    # one block
    # ------------------------------------------------------------------------------------------
    def draft_block(
        self,
        embedding: torch.Tensor,
        lm_head: torch.Tensor,
        bonus: int,
        hidden: torch.Tensor,
        anchor: int,
        stores,
        picks,
        n: int | None = None,
        rope_delta: int = 0,
        form: str = "absorbed",
        folded: "Folded | None" = None,
        record: dict | None = None,
        prev_ids=None,
    ) -> list:
        """The n drafts of one conversation (spec 1.1 to 1.6). bonus: t_a at position ``anchor``; hidden [hidden]:
        the backbone's final normed hidden of the source row (anchor - 1); stores[i]: backbone layer L[i]'s latent
        rows (scratch rows are written into it); picks[i]: layer L[i]'s selection for the source row (positions,
        best first, -1 unused); embedding / lm_head [vocab, hidden]: the backbone's. ``folded``: run the fusion and
        the correction in the device's form (spec 3.4) instead. ``record`` receives x, indices, layers, z, c, ids
        and logits [n, vocab]. ``prev_ids`` (a comparison's form, spec WP2's proof): the ids fed as ``prev`` to
        steps 1 .. n - 1 in place of this drafter's own drafts (step 0 takes the bonus as always), so that the slots
        of two drafters stay comparable after an id that differs; the drafts returned are still this drafter's."""
        n = self.cfg.num_speculative_tokens if n is None else n
        W = n + 1
        with torch.no_grad():
            positions = torch.arange(anchor, anchor + W)
            indices = block_indices(self.cfg, picks, anchor, W)
            if folded is None:
                x = self.block_input(embedding, bonus, hidden, W)
            else:
                x = folded.block_input(bonus, hidden, W)
            layers = []
            z = self.forward_layers(x, positions, stores, indices, rope_delta, form, layers)
            prev, drafts, cs, logits = int(bonus), [], [], []
            AB = folded.halves(z) if folded is not None else None
            for s in range(n):
                if folded is None:
                    c = self.correct(z[s + 1 : s + 2], embedding[[prev]])
                else:
                    c = folded.step(z[s + 1 : s + 2], AB[0][s + 1 : s + 2], AB[1][s + 1 : s + 2], [prev])
                row = F.linear(c, lm_head.float())
                drafts.append(int(row.argmax(-1)))
                prev = drafts[-1] if prev_ids is None else int(prev_ids[s])
                cs.append(c[0])
                if record is not None:
                    logits.append(row[0])
            if record is not None:
                record.update(
                    x=x,
                    indices=indices,
                    layers=layers,
                    z=z,
                    c=torch.stack(cs) if cs else None,
                    ids=drafts,
                    logits=torch.stack(logits) if logits else None,
                )
        return drafts


# ---------------------------------------------------------------------------------------------------------------
# The device's algebraic form of the fusion and the correction (spec 3.4): tables + a scaled hidden half
# ---------------------------------------------------------------------------------------------------------------
def row_scale(v: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RS-stat: rsqrt(mean(v^2) + eps) of every row of v [R, hidden] -> [R]."""
    return torch.rsqrt(v.float().pow(2).mean(-1) + eps)


class Folded:
    """The fusion and the correction rewritten as the engine computes them (spec 3.3 / 3.4):

        fusion      x[0]  = T'[t_a] + r(h) * (h H''^T)         T'[t] = E[t] + gate * (Eh enorm(E[t])), T'[mask] = E[mask]
                    x[j]  = T'[mask] = E[mask]                  H''   = diag(gate) H diag(hnorm.w)
        correction  A = r(z) * (z G_h'^T),  B = r(z) * (z U_h'^T)            G_h' = G_h diag(hidden_norm.w), U_h' too
                    c = z + D (silu(TG[prev] + A) * (TU[prev] + B))        TG[t] = G_e embed_norm(E[t]), TU too

    (eh_proj = (Eh | H), gate_proj = (G_h | G_e), up_proj = (U_h | U_e), D = down_proj.) ``fusion_scalar`` /
    ``correction_scalar``: None takes every row's own r = row_scale (the first form); a float is the one constant of
    the fallback. ``tables``: the rounding of the three tables' values (e.g. to BF16), None keeps fp32.

    The one deviation from the reference (spec 3.3): a bonus token equal to the mask id gets the unfused T'[mask]."""

    def __init__(
        self, model: Hy4Dfly2, embedding: torch.Tensor, fusion_scalar=None, correction_scalar=None, tables=None
    ):
        cfg, f, hc = model.cfg, model.mtp_fusion, model.hidden_correction
        d, eps = cfg.hidden_size, cfg.norm_eps
        self.model, self.embedding, self.eps, self.mask = model, embedding, eps, cfg.mask_token_id
        self.fusion_scalar, self.correction_scalar = fusion_scalar, correction_scalar
        self.round = tables or (lambda t: t)
        with torch.no_grad():
            self.Eh, H = f.eh_proj[:, :d].detach(), f.eh_proj[:, d:].detach()
            self.H2 = f.gate.detach()[:, None] * H * f.hnorm.detach()[None, :]
            self.Gh = hc.gate_proj[:, :d].detach() * hc.hidden_norm.detach()[None, :]
            self.Uh = hc.up_proj[:, :d].detach() * hc.hidden_norm.detach()[None, :]
            self.Ge, self.Ue = hc.gate_proj[:, d:].detach(), hc.up_proj[:, d:].detach()
            self.D = hc.down_proj.detach()

    def _scale(self, v, constant):
        return row_scale(v, self.eps) if constant is None else torch.full((v.shape[0],), float(constant))

    def fusion_rows(self, ids) -> torch.Tensor:
        """T'[ids] [R, hidden] (computed per row: a function of E[t] alone)."""
        ids = torch.as_tensor(ids).long().reshape(-1)
        e = self.embedding[ids].float()
        f = self.model.mtp_fusion
        fused = e + f.gate.detach() * F.linear(rms_norm(e, f.enorm.detach(), self.eps), self.Eh)
        return self.round(torch.where((ids == self.mask)[:, None], e, fused))

    def correction_rows(self, ids):
        """(TG[ids], TU[ids]) [R, width] each."""
        ids = torch.as_tensor(ids).long().reshape(-1)
        e = rms_norm(self.embedding[ids].float(), self.model.hidden_correction.embed_norm.detach(), self.eps)
        return self.round(F.linear(e, self.Ge)), self.round(F.linear(e, self.Ue))

    def fusion_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        """The hidden half before its scalar: h H''^T, [R, hidden]."""
        return F.linear(hidden.float().reshape(-1, self.H2.shape[1]), self.H2)

    def block_input(self, bonus: int, hidden: torch.Tensor, width: int) -> torch.Tensor:
        h = hidden.float().reshape(1, -1)
        x = self.fusion_rows([int(bonus)] + [self.mask] * (width - 1)).clone()
        x[0] = x[0] + self._scale(h, self.fusion_scalar)[0] * self.fusion_hidden(h)[0]
        return x

    def halves(self, z: torch.Tensor):
        """(A, B) [R, width] for the rows of z [R, hidden]: once a pass, z does not change between steps."""
        r = self._scale(z, self.correction_scalar)[:, None]
        return r * F.linear(z.float(), self.Gh), r * F.linear(z.float(), self.Uh)

    def step(self, z, A, B, prev_ids) -> torch.Tensor:
        """c [R, hidden] of one step: two table gathers, the elementwise stage, D."""
        tg, tu = self.correction_rows(prev_ids)
        return z.float() + F.linear(F.silu(tg + A) * (tu + B), self.D)


# ---------------------------------------------------------------------------------------------------------------
# Speculative greedy decoding (spec 1.9 to 1.11)
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class BackboneRows:
    """What a backbone pass gives for its W rows of one conversation."""

    ids: torch.Tensor  # int [W]: each row's greedy token (the token after the row)
    hidden: torch.Tensor  # [W, hidden]: each row's final normed hidden (what the LM head reads)
    picks: list  # per draft layer i: int [W, K], backbone layer L[i]'s selection of each row, -1 unused


class Backbone(Protocol):
    def run(self, tokens: Sequence[int], start: int) -> BackboneRows:
        """Run ``tokens`` at positions start .. of one conversation: every layer appends all rows' cache rows,
        then each row reads the positions up to its own."""

    def store(self, i: int) -> torch.Tensor:
        """Backbone layer L[i]'s latent rows by position (the draft writes its scratch rows into it)."""


@dataclass
class DraftState:
    """Exactly what a conversation carries from one pass to the next (spec 1.11)."""

    bonus: int  # t_a, at position ``anchor``
    anchor: int
    hidden: torch.Tensor  # [hidden]: the source row's final normed hidden
    picks: list  # per draft layer: the source row's picks
    rope_delta: int = 0


@dataclass
class SpecResult:
    tokens: list  # the generated tokens, in order
    accepted: list  # per drafted block: how many of its drafts were accepted
    widths: list  # per verify pass: the rows it ran
    passes: int

    def by_depth(self, n: int) -> list:
        """Fraction of the drafted blocks whose first j drafts were all accepted, j = 1 .. n."""
        blocks = len(self.accepted)
        return [sum(a >= j for a in self.accepted) / blocks if blocks else 0.0 for j in range(1, n + 1)]

    @property
    def tau(self) -> float:
        """Tokens a drafted pass: mean of accepted + 1 (AngelSpec's tau counts the bonus token)."""
        return sum(a + 1 for a in self.accepted) / len(self.accepted) if self.accepted else 0.0


def _state(rows: BackboneRows, row: int, anchor: int, rope_delta: int) -> DraftState:
    return DraftState(int(rows.ids[row]), anchor, rows.hidden[row], [p[row] for p in rows.picks], rope_delta)


def greedy_generate(backbone: Backbone, prompt, max_new: int, stop=()) -> list:
    """Plain greedy: one row a pass after the prompt."""
    rows = backbone.run(list(prompt), 0)
    out, position = [int(rows.ids[-1])], len(prompt)
    while len(out) < max_new and out[-1] not in stop:
        rows = backbone.run([out[-1]], position)
        out.append(int(rows.ids[0]))
        position += 1
    return out


def spec_generate(
    backbone: Backbone,
    drafter: Callable[[DraftState, int], Sequence[int]],
    prompt,
    max_new: int,
    n: int,
    max_len: int | None = None,
    stop=(),
    rope_delta: int = 0,
) -> SpecResult:
    """Speculative greedy decoding. drafter(state, n) -> n draft ids for the positions anchor + 1 .. anchor + n.

    A pass verifies [t_a, d_1 .. d_n] at positions a .. a + n; d_{j+1} is accepted iff it equals the greedy id of
    row j (exact, no relaxation); the greedy id at the first mismatch (or of row n) is the next bonus token, so a
    pass commits accepted + 1 tokens. Nothing is rolled back: the next block starts at the row of the last accepted
    token (spec 1.10). No draft when a + n + 1 > max_len (vLLM's ``active``) or n == 0: the pass runs one row."""
    rows = backbone.run(list(prompt), 0)
    state = _state(rows, len(prompt) - 1, len(prompt), rope_delta)
    tokens, accepted, widths, passes = [state.bonus], [], [], 1
    while len(tokens) < max_new and tokens[-1] not in stop:
        drafting = n > 0 and (max_len is None or state.anchor + n + 1 <= max_len)
        drafts = [int(d) for d in drafter(state, n)] if drafting else []
        assert len(drafts) == (n if drafting else 0)
        rows = backbone.run([state.bonus] + drafts, state.anchor)
        passes += 1
        widths.append(1 + len(drafts))
        a = 0
        while a < len(drafts) and drafts[a] == int(rows.ids[a]):
            a += 1
        if drafts:
            accepted.append(a)
        for j in range(a + 1):
            tokens.append(int(rows.ids[j]))
            if len(tokens) >= max_new or tokens[-1] in stop:
                break
        state = _state(rows, a, state.anchor + a + 1, rope_delta)
    return SpecResult(tokens[:max_new], accepted, widths, passes)


class Dfly2Drafter:
    """The drafter of ``spec_generate``: Hy4Dfly2 on the backbone's stores, embedding and head."""

    def __init__(self, model: Hy4Dfly2, backbone: Backbone, embedding, lm_head, form="absorbed", folded=None):
        self.model, self.backbone, self.embedding, self.lm_head = model, backbone, embedding, lm_head
        self.form, self.folded, self.blocks = form, folded, 0

    def __call__(self, state: DraftState, n: int) -> list:
        self.blocks += 1
        stores = [self.backbone.store(i) for i in range(self.model.cfg.num_layers)]
        return self.model.draft_block(
            self.embedding,
            self.lm_head,
            state.bonus,
            state.hidden,
            state.anchor,
            stores,
            state.picks,
            n,
            state.rope_delta,
            self.form,
            self.folded,
        )
