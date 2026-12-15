# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Hy4-preview reference config, read straight from the checkpoint's ``config.json`` (``model_type: hy_v4``).

Only the fields the reference forward and the golden layout need. Normalization mirrors HF
``HYV4Config.__post_init__`` (transformers >= 5.23): ``num_key_value_heads`` is forced to the head
count, ``qk_head_dim = qk_nope + qk_rope``, and absent layer maps fall back to HF's defaults (one dense
layer; a full indexer at layer 0 and every 4th layer from 1).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Hy4RefConfig:
    vocab_size: int = 120832
    hidden_size: int = 6144
    num_hidden_layers: int = 78
    num_attention_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    intermediate_size: int = 18432
    moe_intermediate_size: int = 2048
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    n_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 2.827
    norm_topk_prob: bool = True
    swiglu_limit: float = 10.0
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    indexer_types: tuple = field(default_factory=tuple)
    mlp_layer_types: tuple = field(default_factory=tuple)
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_magnitude: float = 2.0
    rms_norm_eps: float = 1e-5
    # HF builds q_a_layernorm / kv_a_layernorm as HYV4RMSNorm(dim) with its default eps=1e-6, NOT
    # rms_norm_eps (modeling_hy_v4.py). Not a config.json field: HF never reads it from there.
    # Hy4 (hy_v4_vl) differs: transformers 5.24.0 modeling_hy_v4_vl.py:299-300 builds them with eps=rms_norm_eps
    # (from_hy4_vl below sets it); the preview's value stays 1e-6.
    low_rank_norm_eps: float = 1e-6
    rope_theta: float = 1e7
    bos_token_id: int = 120000
    eos_token_id: int = 120025
    num_nextn_predict_layers: int = 1
    # "hy4_preview" (HYV4ForCausalLM) or "hy4" (the text backbone of HYV4VLForConditionalGeneration, from_hy4_vl).
    model_family: str = "hy4_preview"
    # Hy4's M-RoPE sections (time, height, width). Empty for the preview. A text-only prompt has equal positions on
    # the three axes, so the angles are the one-axis ones (modeling_hy_v4_vl.py:1180-1183, 1124-1133); the
    # reference runs text-only prompts and uses one-axis positions.
    mrope_section: tuple = field(default_factory=tuple)

    def __post_init__(self):
        n = self.num_hidden_layers
        if not self.indexer_types:
            object.__setattr__(
                self, "indexer_types", tuple("full" if i == 0 or (i - 1) % 4 == 0 else "shared" for i in range(n))
            )
        if not self.mlp_layer_types:
            object.__setattr__(self, "mlp_layer_types", tuple(["dense"] * min(1, n) + ["sparse"] * max(0, n - 1)))
        object.__setattr__(self, "indexer_types", tuple(self.indexer_types))
        object.__setattr__(self, "mlp_layer_types", tuple(self.mlp_layer_types))
        assert len(self.indexer_types) >= n and len(self.mlp_layer_types) >= n, "layer maps shorter than the stack"
        assert self.indexer_types[0] == "full", "layer 0 must own an indexer (a shared layer reuses a prior full one)"
        assert self.index_head_dim > self.qk_rope_head_dim and self.qk_rope_head_dim % 2 == 0

    # ---- derived ----
    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def kvpe_dim(self) -> int:
        """Width of the MLA cache line the device writes: kv_a_layernorm(latent) | roped k_pe."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def softmax_scale(self) -> float:
        # rope_type "default": no YaRN mscale (HF yarn_apply_mscale is a no-op).
        return self.qk_head_dim**-0.5

    @property
    def full_indexer_layers(self) -> list[int]:
        """Layers that run their own indexer and own an index-key cache slot (21 of 78 for Hy4-preview)."""
        return [i for i in range(self.num_hidden_layers) if self.indexer_types[i] == "full"]

    def is_full_indexer(self, layer: int) -> bool:
        return self.indexer_types[layer] == "full"

    def is_dense(self, layer: int) -> bool:
        return self.mlp_layer_types[layer] == "dense"

    def truncated(self, num_layers: int) -> "Hy4RefConfig":
        d = asdict(self)
        d["num_hidden_layers"] = num_layers
        d["indexer_types"] = tuple(self.indexer_types[:num_layers])
        d["mlp_layer_types"] = tuple(self.mlp_layer_types[:num_layers])
        return Hy4RefConfig(**d)

    # ---- I/O ----
    @classmethod
    def from_dict(cls, raw: dict) -> "Hy4RefConfig":
        if raw.get("model_type", "hy_v4") != "hy_v4":
            raise ValueError(f"expected model_type hy_v4, got {raw.get('model_type')!r}")
        rope = raw.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise NotImplementedError(f"only default RoPE is implemented (Hy4-preview); got {rope}")
        # Hy4's (hy_v4_vl) text_config is also model_type hy_v4. Its qk_norm and M-RoPE fields are not implemented
        # here, so it is refused rather than read as Hy4-preview (#68937; reference/hy4_vl_config.py reads it).
        if raw.get("architectures", ["HYV4ForCausalLM"]) != ["HYV4ForCausalLM"]:
            raise NotImplementedError(f"architectures {raw.get('architectures')} is not Hy4-preview's HYV4ForCausalLM")
        if raw.get("qk_norm", False) is not False or any(k.startswith("mrope") for k in rope):
            raise NotImplementedError("qk_norm / mrope (Hy4's text_config) are not implemented in this reference")
        names = set(cls.__dataclass_fields__)
        kw = {k: v for k, v in raw.items() if k in names}
        if "rope_theta" in rope:
            kw["rope_theta"] = float(rope["rope_theta"])
        for flag, want in (("use_mla", True), ("use_dsa", True), ("gated_mla", True), ("learnable_sink", True)):
            if raw.get(flag, want) != want:
                raise NotImplementedError(f"{flag}={raw.get(flag)} is not the Hy4-preview architecture")
        if raw.get("gating_type", "elementwise") != "elementwise":
            raise NotImplementedError(f"gating_type={raw.get('gating_type')}")
        for own in ("model_family", "mrope_section"):  # not config.json keys
            kw.pop(own, None)
        return cls(**kw)

    @classmethod
    def from_hy4_vl(cls, raw: dict) -> "Hy4RefConfig":
        """Hy4's text backbone from its ``hy_v4_vl`` config.json, checked by ``reference/hy4_vl_config.py``.

        What differs from the preview, and the official line each choice follows (transformers 5.24.0
        ``models/hy_v4_vl/modeling_hy_v4_vl.py``; vLLM ``vllm/models/hy_v4/nvidia/attention.py`` as second witness):
          * ``low_rank_norm_eps`` = ``rms_norm_eps`` (1e-5): ``HYV4VLRMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)``
            and the same for ``kv_a_layernorm`` (:299-300, :308); vLLM :386, :402.
          * no MTP layer: ``num_nextn_predict_layers`` 0 (the reference never ran it; ``model.mtp_layers`` is absent).
          * RoPE pairing interleaved: ``rotate_half`` on ``x[..., 0::2]`` / ``x[..., 1::2]`` with ``repeat_interleave``d
            cos/sin (:64-68, :95-97), for MLA (:377) and the indexer's last 64 dims (:173-182); vLLM
            ``is_neox_style=False`` (:418-436). The reference's default (``Hy4PrefillReference.rope_pairing``).
          * one-axis positions for text-only prompts: ``arange`` expanded to the three M-RoPE axes (:1180-1183), so the
            interleaved section recomposition (:1124-1133) gives the one-axis angles; theta 1e7 (:1103-1108).
          * ``qk_norm``: read by no official code (transformers 5.24.0 / 5.27.0, vLLM, SGLang PR #51672); nothing applied.
        """
        from models.demos.deepseek_v3_d_p.reference.hy4_vl_config import read_hy4_vl_config

        vl = read_hy4_vl_config(raw)
        text = dict(vl.text)
        rope = text["rope_parameters"]
        names = set(cls.__dataclass_fields__) - {"model_family", "mrope_section", "low_rank_norm_eps"}
        kw = {k: v for k, v in text.items() if k in names}
        kw.update(
            rope_theta=float(rope["rope_theta"]),
            low_rank_norm_eps=float(text["rms_norm_eps"]),
            model_family="hy4",
            mrope_section=tuple(rope["mrope_section"]),
        )
        assert kw["num_nextn_predict_layers"] == 0
        return cls(**kw)

    @classmethod
    def from_any(cls, raw: dict) -> "Hy4RefConfig":
        """Hy4 (``hy_v4_vl``) or Hy4-preview (``hy_v4``) by the file's model_type."""
        return cls.from_hy4_vl(raw) if raw.get("model_type") == "hy_v4_vl" else cls.from_dict(raw)

    @classmethod
    def from_pretrained(cls, model_dir) -> "Hy4RefConfig":
        return cls.from_any(json.loads((Path(model_dir) / "config.json").read_text()))

    def to_hf_dict(self) -> dict:
        """A ``config.json`` HF ``HYV4Config`` loads (used to save the random smoke-test checkpoint)."""
        assert self.model_family == "hy4_preview", "to_hf_dict writes a Hy4-preview (hy_v4) config"
        d = asdict(self)
        d.pop("rope_theta")
        d.pop("model_family")
        d.pop("mrope_section")
        d.pop("low_rank_norm_eps")  # HF hard-codes it (HYV4RMSNorm default), not a config field
        d["indexer_types"] = list(self.indexer_types)
        d["mlp_layer_types"] = list(self.mlp_layer_types)
        d.update(
            model_type="hy_v4",
            architectures=["HYV4ForCausalLM"],
            num_key_value_heads=self.num_attention_heads,
            head_dim=self.qk_rope_head_dim,
            qk_head_dim=self.qk_head_dim,
            layer_types=["deepseek_sparse_attention"] * self.num_hidden_layers,
            rope_parameters={"rope_type": "default", "rope_theta": self.rope_theta},
            max_position_embeddings=1048576,
            hidden_act="silu",
            attention_bias=False,
            tie_word_embeddings=False,
            use_mla=True,
            use_dsa=True,
            gated_mla=True,
            gating_type="elementwise",
            learnable_sink=True,
            enable_ihc=True,
            pad_token_id=None,
            dtype="float32",
        )
        return d


def tiny_random_config(**overrides) -> Hy4RefConfig:
    """A few-layer Hy4 with every architectural feature on (iHC, gate, sink, full/shared indexers, dense
    layer 0, clamped MoE, shared expert) and dims small enough for a CPU unit test. ``index_topk`` is
    far below the test sequence length so the sparse selection is exercised."""
    base = dict(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        q_lora_rank=48,
        kv_lora_rank=32,
        qk_nope_head_dim=24,
        qk_rope_head_dim=16,
        v_head_dim=32,
        intermediate_size=96,
        moe_intermediate_size=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        routed_scaling_factor=2.827,
        swiglu_limit=1.0,  # low so the clamp actually binds at test activations
        index_n_heads=8,
        index_head_dim=32,
        index_topk=16,
        indexer_types=("full", "full", "shared", "shared", "shared", "full"),
        mlp_layer_types=("dense",) + ("sparse",) * 5,
        rope_theta=1e4,
        bos_token_id=1,
        eos_token_id=2,
    )
    base.update(overrides)
    return Hy4RefConfig(**base)
