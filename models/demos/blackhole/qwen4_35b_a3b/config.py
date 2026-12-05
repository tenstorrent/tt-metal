# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-35B-A3B configuration: every dimension is read from the checkpoint's ``config.json`` (``text_config``).

There are no equality pins and no model-size literals. The config is range-validated (divisibility, tile alignment,
HF architecture rules), so a sibling checkpoint of the same family (another hidden size, expert count or head count)
loads unchanged. Field names follow ``qwen38_flash_next/config.py`` so code ported from there keeps its spelling.

Defaults for keys absent from ``config.json`` mirror ``configuration_qwen4_moe.py`` of transformers main ONLY where the
default is part of the algorithm (``seed=1234``, ``norm_topk_prob=True``, ``full_attention_interval=4``,
``ple_conv_kernel_size=4``, ``ngram_size=3``, ``heads_per_ngram=8`` ...). Size-like fields (``hc_lowrank``, every
``indexer_*``, the n-gram table size/shards/padding) have NO default: HF's defaults are another model's numbers.

Per-chip views for the agreed 1x4 design (TP4 / TP2) live in :meth:`Qwen4Config.per_chip`:
GDN heads, QSA (TP over KV heads x DP over users), shared expert, vocab, and the two routed-expert layouts
(EP over all chips, EP x TP2 inside an expert).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TILE = 32
LINEAR = "linear_attention"
FULL = "full_attention"  # HF renames it to "indexed_attention" once the QSA indexer is configured; same layers.
_LAYER_KINDS = {LINEAR: LINEAR, FULL: FULL, "indexed_attention": FULL}
_REQUIRED = object()


def tiles(n: int) -> int:
    """Number of 32x32 tiles along a dimension of ``n`` elements (must be tile aligned)."""

    if n % TILE:
        raise ValueError(f"dimension {n} is not a multiple of the {TILE}-element tile")
    return n // TILE


def _split(total: int, parts: int, what: str) -> int:
    if parts <= 0 or total % parts:
        raise ValueError(f"{what}={total} does not divide over {parts} chips")
    return total // parts


def _span(index: int, width: int) -> tuple[int, int]:
    return index * width, (index + 1) * width


@dataclass(frozen=True)
class GdnPerChip:
    """Gated DeltaNet over ``tp`` chips: heads are contiguous per chip; a v-head group follows its qk head."""

    tp: int
    qk_heads: int
    value_heads: int
    qk_width: int
    value_width: int
    qkv_width: int  # rows of the per-chip in_proj_qkv / channels of its conv1d: [q | k | v]
    state_shape: tuple[int, int, int]  # recurrent state per user: [value_heads, key_dim, value_dim] (FP32)


@dataclass(frozen=True)
class QsaChip:
    chip: int
    dp_index: int  # which user group (data parallel)
    kv_index: int  # which KV-head group (tensor parallel)
    q_heads: tuple[int, int]
    kv_heads: tuple[int, int]
    users: tuple[int, int]


@dataclass(frozen=True)
class QsaGeometry:
    """QSA over ``tp`` chips = TP over KV heads (``kv_tp`` groups) x DP over users (``dp`` groups).

    chip = dp_index * kv_tp + kv_index, so the TP group is two consecutive chips (a connected card pair).
    The indexer is replicated: every chip scores all index heads (no score reduction); partial o_proj rows from the
    ``kv_tp`` chips of one DP group are summed by the block's single all-reduce.
    """

    tp: int
    kv_tp: int
    dp: int
    q_heads_per_chip: int
    kv_heads_per_chip: int
    index_heads_per_chip: int
    q_width_per_chip: int
    kv_width_per_chip: int

    def chip(self, chip: int, batch: int) -> QsaChip:
        if not 0 <= chip < self.tp:
            raise IndexError(f"chip {chip} is outside [0, {self.tp})")
        dp_index, kv_index = divmod(chip, self.kv_tp)
        users = _split(batch, self.dp, "batch")
        return QsaChip(
            chip=chip,
            dp_index=dp_index,
            kv_index=kv_index,
            q_heads=_span(kv_index, self.q_heads_per_chip),
            kv_heads=_span(kv_index, self.kv_heads_per_chip),
            users=_span(dp_index, users),
        )


@dataclass(frozen=True)
class MoeLayout:
    """Routed experts over ``chips``: ``ep`` expert groups x ``tp`` chips splitting each expert's intermediate dim."""

    chips: int
    ep: int
    tp: int
    experts_per_group: int
    inter_per_chip: int
    hidden_tiles: int
    inter_tiles_per_chip: int

    def chip_slice(self, chip: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """(expert range, intermediate range) owned by ``chip`` (chip = ep_index * tp + tp_index)."""

        if not 0 <= chip < self.chips:
            raise IndexError(f"chip {chip} is outside [0, {self.chips})")
        ep_index, tp_index = divmod(chip, self.tp)
        return _span(ep_index, self.experts_per_group), _span(tp_index, self.inter_per_chip)


@dataclass(frozen=True)
class PerChip:
    tp: int
    hidden_per_chip: int  # width of an H-sharded activation (the agreed design keeps the residual replicated)
    vocab_per_chip: int
    shared_inter_per_chip: int
    gdn: GdnPerChip
    qsa: QsaGeometry
    moe_ep: MoeLayout  # EP over all chips: experts split, intermediate whole
    moe_hybrid: MoeLayout  # EP (tp/2) x TP2: experts split over chip pairs, intermediate halved inside a pair


@dataclass(frozen=True)
class Qwen4Config:
    config_sha256: str
    hidden_size: int
    residual_branches: int  # hc_count
    residual_rank: int  # hc_lowrank
    vocab_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]  # each LINEAR or FULL
    rms_norm_eps: float
    max_position_embeddings: int
    hidden_act: str
    gdn_qk_heads: int
    gdn_value_heads: int
    gdn_key_head_dim: int
    gdn_value_head_dim: int
    gdn_conv_kernel: int
    gdn_output_gate: str
    qsa_query_heads: int
    qsa_kv_heads: int
    qsa_head_dim: int
    qsa_rope_dim: int
    index_query_heads: int
    index_kv_heads: int
    index_head_dim: int
    index_budget: int
    index_compress_ratio: int
    num_experts: int
    top_k: int
    norm_topk_prob: bool
    expert_intermediate_size: int
    shared_expert_intermediate_size: int
    ple_layers: tuple[int, ...]  # 0-indexed decoder layers carrying a PLE (config ple_layer_ids are 1-indexed)
    ple_embedding_width: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    ngram_shards: int
    ngram_divisible_by: int
    ple_seed: int
    ple_conv_kernel: int
    mtp_layers: int
    mtp_layer_types: tuple[str, ...]
    mtp_uses_shared_embeddings: bool
    eos_token_id: int
    rope_theta: float
    mrope_section: tuple[int, ...]
    mrope_interleaved: bool
    vision_depth: int

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_json(cls, path: str | Path) -> "Qwen4Config":
        raw = Path(path).read_bytes()
        return cls.from_dict(json.loads(raw), config_sha256=hashlib.sha256(raw).hexdigest())

    @classmethod
    def from_dict(cls, document: dict[str, Any], *, config_sha256: str = "") -> "Qwen4Config":
        """Build from a full ``config.json`` document (``text_config`` inside) or from a bare text config."""

        text = document.get("text_config", document)
        if not isinstance(text, dict):
            raise ValueError("config field text_config must be an object")

        def get(name: str, default: Any = _REQUIRED) -> Any:
            if name in text and text[name] is not None:
                return text[name]
            if default is _REQUIRED:
                raise ValueError(f"config field {name} is required")
            return default

        def ple(name: str) -> int:
            # model-size fields of the n-gram table: required when a PLE layer exists, never defaulted to another model's value
            return get(name) if text.get("ple_layer_ids") else text.get(name, 0)

        layers = get("num_hidden_layers")
        if "layer_types" in text and text["layer_types"] is not None:
            raw_types = list(text["layer_types"])
        else:
            interval = get("full_attention_interval", 4)
            raw_types = [FULL if (i + 1) % interval == 0 else LINEAR for i in range(layers)]
        bad = sorted(set(raw_types) - set(_LAYER_KINDS))
        if bad:
            raise ValueError(f"unsupported layer types {bad}")
        layer_types = tuple(_LAYER_KINDS[t] for t in raw_types)

        head_dim = get("head_dim")
        rope = text.get("rope_parameters") or {}
        partial = rope.get("partial_rotary_factor", get("partial_rotary_factor", 1.0))
        rope_dim = head_dim * partial
        if rope_dim != int(rope_dim):
            raise ValueError(f"head_dim * partial_rotary_factor must be an integer, got {rope_dim}")

        eos = get("eos_token_id", None)
        eos = eos[0] if isinstance(eos, list) and eos else eos

        mtp_layers = get("mtp_num_hidden_layers", get("num_mtp_layers", 0))
        mtp_types = (text.get("mtp") or {}).get("layer_types") or [FULL] * mtp_layers
        if any(t not in _LAYER_KINDS for t in mtp_types):
            raise ValueError(f"unsupported MTP layer types {mtp_types}")

        config = cls(
            config_sha256=config_sha256,
            hidden_size=get("hidden_size"),
            residual_branches=get("hc_count", 4),
            residual_rank=get("hc_lowrank"),
            vocab_size=get("vocab_size"),
            num_hidden_layers=layers,
            layer_types=layer_types,
            rms_norm_eps=get("rms_norm_eps", 1e-6),
            max_position_embeddings=get("max_position_embeddings"),
            hidden_act=get("hidden_act", "silu"),
            gdn_qk_heads=get("linear_num_key_heads"),
            gdn_value_heads=get("linear_num_value_heads"),
            gdn_key_head_dim=get("linear_key_head_dim"),
            gdn_value_head_dim=get("linear_value_head_dim"),
            gdn_conv_kernel=get("linear_conv_kernel_dim"),
            gdn_output_gate=get("output_gate_type", get("hidden_act", "silu")),
            qsa_query_heads=get("num_attention_heads"),
            qsa_kv_heads=get("num_key_value_heads"),
            qsa_head_dim=head_dim,
            qsa_rope_dim=int(rope_dim),
            index_query_heads=get("indexer_n_heads"),
            index_kv_heads=get("indexer_kv_heads"),
            index_head_dim=get("indexer_head_dim"),
            index_budget=get("indexer_budget"),
            index_compress_ratio=get("indexer_compress_ratio"),
            num_experts=get("num_experts"),
            top_k=get("num_experts_per_tok"),
            norm_topk_prob=get("norm_topk_prob", True),
            expert_intermediate_size=get("moe_intermediate_size"),
            shared_expert_intermediate_size=get("shared_expert_intermediate_size"),
            ple_layers=tuple(sorted({i - 1 for i in get("ple_layer_ids", [])})),
            ple_embedding_width=get("ple_embed_dim", get("hidden_size")),
            ngram_size=get("ngram_size", 3),
            heads_per_ngram=get("heads_per_ngram", 8),
            ngram_vocab_size_base=ple("ngram_vocab_size_base"),
            ngram_shards=ple("split_ngram_parts"),
            ngram_divisible_by=ple("make_ngram_vocab_size_divisible_by"),
            ple_seed=get("seed", 1234),
            ple_conv_kernel=get("ple_conv_kernel_size", 4),
            mtp_layers=mtp_layers,
            mtp_layer_types=tuple(_LAYER_KINDS[t] for t in mtp_types),
            mtp_uses_shared_embeddings=not get("mtp_use_dedicated_embeddings", False),
            eos_token_id=eos,
            rope_theta=rope.get("rope_theta", get("rope_theta", 10_000.0)),
            mrope_section=tuple(rope.get("mrope_section") or ()),
            mrope_interleaved=bool(rope.get("mrope_interleaved", False)),
            vision_depth=(document.get("vision_config") or {}).get("depth", 0),
        )
        config.validate()
        return config

    # ------------------------------------------------------------------ validation (ranges, not pins)
    def validate(self) -> None:
        for name in (
            "hidden_size",
            "num_hidden_layers",
            "vocab_size",
            "gdn_qk_heads",
            "gdn_value_heads",
            "gdn_key_head_dim",
            "gdn_value_head_dim",
            "gdn_conv_kernel",
            "qsa_query_heads",
            "qsa_kv_heads",
            "qsa_head_dim",
            "num_experts",
            "top_k",
            "expert_intermediate_size",
            "shared_expert_intermediate_size",
            "residual_rank",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.residual_branches < 2:
            raise ValueError(f"hc_count must be > 1, got {self.residual_branches}")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(f"layer_types has {len(self.layer_types)} entries for {self.num_hidden_layers} layers")
        if self.gdn_output_gate not in ("sigmoid", "silu"):
            raise ValueError(f"unsupported GDN output gate {self.gdn_output_gate!r}")
        if self.gdn_value_heads % self.gdn_qk_heads:
            raise ValueError("GDN value heads must be a multiple of the q/k heads")
        if self.qsa_query_heads % self.qsa_kv_heads:
            raise ValueError("QSA query heads must be a multiple of the KV heads")
        if not 0 < self.top_k <= self.num_experts:
            raise ValueError(f"top_k={self.top_k} is outside [1, {self.num_experts}]")
        rope_limit = min(self.qsa_head_dim, self.index_head_dim)
        if self.qsa_rope_dim <= 0 or self.qsa_rope_dim % 2 or self.qsa_rope_dim > rope_limit:
            raise ValueError(f"rotary dim {self.qsa_rope_dim} must be even and fit head_dim and indexer_head_dim")
        if self.mrope_section and sum(self.mrope_section) != self.qsa_rope_dim // 2:
            raise ValueError(f"mrope_section {self.mrope_section} must sum to rotary_dim/2={self.qsa_rope_dim // 2}")
        if self.qsa_layers or self.mtp_layers:
            if self.index_kv_heads != 1:
                raise ValueError("QSA requires exactly one indexer key head")
            if self.index_query_heads <= 0 or self.index_head_dim <= 0 or self.index_compress_ratio <= 0:
                raise ValueError("indexer dimensions must be positive")
            if self.index_budget % self.index_compress_ratio:
                raise ValueError("indexer_budget must be a multiple of indexer_compress_ratio")
        if self.ple_layers:
            heads = self.ple_heads
            if heads <= 0 or self.ple_embedding_width % heads:
                raise ValueError(f"ple_embed_dim {self.ple_embedding_width} must divide over {heads} n-gram heads")
            if self.ngram_size < 2 or self.ngram_shards <= 0 or self.ngram_divisible_by <= 0:
                raise ValueError("invalid n-gram table parameters")
            if self.eos_token_id is None:
                raise ValueError("eos_token_id is required when a PLE layer is configured")
            for layer in self.ple_layers:
                if not 0 <= layer < self.num_hidden_layers or self.layer_types[layer] != LINEAR:
                    raise ValueError(f"PLE layer {layer} must be a linear-attention layer inside the backbone")
        if len(self.mtp_layer_types) != self.mtp_layers:
            raise ValueError("mtp layer_types must list one type per MTP layer")
        if self.hidden_size % TILE:
            raise ValueError(f"hidden_size {self.hidden_size} must be tile aligned")

    # ------------------------------------------------------------------ derived dimensions
    @property
    def gdn_layers(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types) if t == LINEAR)

    @property
    def qsa_layers(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types) if t == FULL)

    @property
    def residual_width(self) -> int:
        return self.residual_branches * self.hidden_size

    @property
    def gdn_gqa(self) -> int:
        """Value heads served by one q/k head; q/k head i feeds value heads i*gqa .. (i+1)*gqa-1 (repeat_interleave)."""

        return self.gdn_value_heads // self.gdn_qk_heads

    @property
    def gdn_qk_width(self) -> int:
        return self.gdn_qk_heads * self.gdn_key_head_dim

    @property
    def gdn_value_width(self) -> int:
        return self.gdn_value_heads * self.gdn_value_head_dim

    @property
    def gdn_qkv_width(self) -> int:
        return 2 * self.gdn_qk_width + self.gdn_value_width

    @property
    def gdn_state_shape(self) -> tuple[int, int, int]:
        return (self.gdn_value_heads, self.gdn_key_head_dim, self.gdn_value_head_dim)

    @property
    def qsa_gqa(self) -> int:
        """Query heads per KV head; query head q uses KV head q // gqa (repeat_kv order)."""

        return self.qsa_query_heads // self.qsa_kv_heads

    @property
    def qsa_query_width(self) -> int:
        return self.qsa_query_heads * self.qsa_head_dim

    @property
    def qsa_kv_width(self) -> int:
        return self.qsa_kv_heads * self.qsa_head_dim

    @property
    def index_qk_width(self) -> int:
        return (self.index_query_heads + self.index_kv_heads) * self.index_head_dim

    @property
    def index_topk_groups(self) -> int:
        return self.index_budget // self.index_compress_ratio

    @property
    def max_attended_tokens(self) -> int:
        """Selected groups expanded to tokens plus the causal incomplete tail (independent of context length)."""

        return self.index_budget + self.index_compress_ratio - 1

    @property
    def ple_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_head_dim(self) -> int:
        return self.ple_embedding_width // self.ple_heads

    @property
    def ple_conv_dilation(self) -> int:
        return self.ngram_size

    @property
    def ple_conv_state_len(self) -> int:
        return (self.ple_conv_kernel - 1) * self.ple_conv_dilation

    @property
    def ple_layer_for_checkpoint(self) -> int:
        """Decoder layer holding the (single) PLE; its position in ``ple_layer_ids`` is the hash ``ple_layer_index``."""

        return self.ple_layers[0]

    # ------------------------------------------------------------------ per-chip views
    def gdn_per_chip(self, tp: int) -> GdnPerChip:
        qk = _split(self.gdn_qk_heads, tp, "gdn_qk_heads")
        value = _split(self.gdn_value_heads, tp, "gdn_value_heads")
        return GdnPerChip(
            tp=tp,
            qk_heads=qk,
            value_heads=value,
            qk_width=qk * self.gdn_key_head_dim,
            value_width=value * self.gdn_value_head_dim,
            qkv_width=2 * qk * self.gdn_key_head_dim + value * self.gdn_value_head_dim,
            state_shape=(value, self.gdn_key_head_dim, self.gdn_value_head_dim),
        )

    def qsa_geometry(self, tp: int) -> QsaGeometry:
        kv_tp = min(tp, self.qsa_kv_heads)
        if tp % kv_tp or self.qsa_kv_heads % kv_tp or self.qsa_query_heads % kv_tp:
            raise ValueError(f"QSA cannot split {self.qsa_kv_heads} KV heads over {tp} chips")
        q = self.qsa_query_heads // kv_tp
        kv = self.qsa_kv_heads // kv_tp
        return QsaGeometry(
            tp=tp,
            kv_tp=kv_tp,
            dp=tp // kv_tp,
            q_heads_per_chip=q,
            kv_heads_per_chip=kv,
            index_heads_per_chip=self.index_query_heads,
            q_width_per_chip=q * self.qsa_head_dim,
            kv_width_per_chip=kv * self.qsa_head_dim,
        )

    def moe_layout(self, chips: int, ep: int) -> MoeLayout:
        if ep <= 0 or chips % ep:
            raise ValueError(f"EP={ep} does not divide {chips} chips")
        tp = chips // ep
        inter = _split(self.expert_intermediate_size, tp, "moe_intermediate_size")
        return MoeLayout(
            chips=chips,
            ep=ep,
            tp=tp,
            experts_per_group=_split(self.num_experts, ep, "num_experts"),
            inter_per_chip=inter,
            hidden_tiles=tiles(self.hidden_size),
            inter_tiles_per_chip=tiles(inter),
        )

    def per_chip(self, tp: int) -> PerChip:
        if tp not in (2, 4):
            raise ValueError(f"per-chip views are defined for TP in {{2, 4}}, got {tp}")
        return PerChip(
            tp=tp,
            hidden_per_chip=_split(self.hidden_size, tp, "hidden_size"),
            vocab_per_chip=_split(self.vocab_size, tp, "vocab_size"),
            shared_inter_per_chip=_split(self.shared_expert_intermediate_size, tp, "shared_expert_intermediate_size"),
            gdn=self.gdn_per_chip(tp),
            qsa=self.qsa_geometry(tp),
            moe_ep=self.moe_layout(tp, ep=tp),
            moe_hybrid=self.moe_layout(tp, ep=tp // 2),
        )
