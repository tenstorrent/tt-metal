# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Hy4 (tencent/Hy4, HF ``model_type: hy_v4_vl``, ``HYV4VLForConditionalGeneration``) configuration reader (#68937).

Hy4's ``config.json`` wraps the text backbone in ``text_config`` (``model_type: hy_v4``) and adds a ``vision_config``
and twelve top-level ``dfly_*`` fields for the DFly2 drafter. Its ``text_config`` is Hy4-preview's config except:

  * ``num_nextn_predict_layers`` 0 (no MTP layer; ``model.mtp_layers.*`` is gone from the checkpoint);
  * ``qk_norm`` true. No modeling code we have read (transformers 5.24.0 / 5.27.0 ``hy_v4_vl``, vLLM ``hy_v4``,
    SGLang's Hy4 PR) reads this key, and the checkpoint has no tensor for it: what it means is open (#68937);
  * ``rope_parameters.mrope_section`` [12, 10, 10] and ``mrope_interleaved`` true. For a text-only prompt the three
    position axes are equal and the angles are the preview's one-axis RoPE (transformers ``HYV4VLRotaryEmbedding``);
  * ``first_k_dense_replace``, ``image_newline_token_id`` and ``video_token_id``; the preview's ``use_mla`` /
    ``use_dsa`` / ``mtp_loss_factor`` are absent.

``read_hy4_vl_config`` checks the whole file and returns its three parts. The backbone is checked against the same
constants the preview's stack is built from (``hy4_config.validate_hy4_config_dict`` with ``Hy4VLTextConfig``, which
differs from ``Hy4Config`` only by having no MTP layer). A Hy4-preview ``config.json`` is refused here, and the
preview's readers refuse Hy4's (``hy4_config.validate_hy4_config_dict``, ``reference/hy4/config.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from models.demos.deepseek_v3_d_p.reference.hy4_config import Hy4Config, Hy4TP32Config, validate_hy4_config_dict

HF_MODEL_TYPE = "hy_v4_vl"
HF_ARCHITECTURES = ["HYV4VLForConditionalGeneration"]
TEXT_MODEL_TYPE = "hy_v4"
PREVIEW_ARCHITECTURES = ["HYV4ForCausalLM"]


class Hy4VLTextConfig(Hy4Config):
    """Hy4's text backbone: Hy4-preview's dimensions without the MTP layer."""

    NUM_MTP_LAYERS = 0  # num_nextn_predict_layers (Hy4-preview: 1)
    QK_NORM = True  # text_config.qk_norm; its meaning is not settled (module docstring)
    MROPE_SECTION = (12, 10, 10)  # (time, height, width) frequency pairs; sums to qk_rope_head_dim / 2
    MROPE_INTERLEAVED = True
    # q_a / kv_a layernorm eps: rms_norm_eps (transformers 5.24.0 modeling_hy_v4_vl.py:299-300, :308; vLLM
    # nvidia/attention.py:386, :402). The preview's HYV4RMSNorm default is 1e-6 (Hy4Config).
    LOW_RANK_NORM_EPS = 1e-5
    # The index key's LayerNorm eps: rms_norm_eps (transformers modeling_hy_v4_vl.py:132; the golden's reference).
    # vLLM's nvidia/attention.py:132 uses 1e-6, as the preview's prefill device does.
    INDEX_K_NORM_EPS = 1e-5
    MODEL_FAMILY = "hy4"


class Hy4VLTP32Config(Hy4VLTextConfig, Hy4TP32Config):
    """Hy4's backbone on the SC1 TP32 / DP1 layout: ``Hy4TP32Config``'s 2D-TP FFN with Hy4's constants."""


# Keys of Hy4's text_config that the preview's validator does not know; checked here, then removed before the rest
# of the text_config goes through validate_hy4_config_dict.
_TEXT_ONLY_KEYS = ("qk_norm", "architectures")

# Top-level keys that are not the text backbone's (everything else at the top level repeats text_config).
_TOP_LEVEL_TOKEN_IDS = {
    "image_start_token_id": 120118,
    "image_end_token_id": 120119,
    "image_token_id": 120120,
    "image_newline_token_id": 120121,
    "video_start_token_id": 120122,
    "video_end_token_id": 120123,
    "video_token_id": 120124,
}
# Keys that may differ between the top level and text_config (or exist on one side only).
_TOP_VS_TEXT_EXEMPT = {"model_type", "architectures", "text_config", "vision_config", "transformers_version", "dtype"}


@dataclass(frozen=True)
class Hy4VisionConfig:
    """The vision_config values the Hy4 plan assumes (ViT 40 x 1536, patch 16, 2 x 2 merge, adapter to 6144)."""

    hidden_size: int = 1536
    intermediate_size: int = 6144
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 1
    out_hidden_size: int = 6144
    text_hidden_size: int = 6144
    img_max_token_num: int = 4096
    max_image_size: int = 2048
    rms_norm_eps: float = 1e-5
    hidden_act: str = "gelu"
    projector_type: str = "rmsnorm_mlp_adapter"

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Hy4VisionConfig":
        if raw.get("model_type") != HF_MODEL_TYPE:
            raise ValueError(f"vision_config model_type {raw.get('model_type')!r} != {HF_MODEL_TYPE!r}")
        want = cls()
        problems = []
        for name in cls.__dataclass_fields__:
            if name not in raw:
                problems.append(f"vision_config has no {name!r}")
            elif raw[name] != getattr(want, name):
                problems.append(f"vision_config.{name}={raw[name]!r}, expected {getattr(want, name)!r}")
        if problems:
            raise ValueError("Hy4 vision_config does not match Hy4VisionConfig:\n  " + "\n  ".join(problems))
        return want


@dataclass(frozen=True)
class Hy4DFlyConfig:
    """The top-level ``dfly_*`` fields of Hy4's config.json (DFly2 drafter: 5 layers, blocks of 7)."""

    num_hidden_layers: int
    block_size: int
    mask_token_id: int
    target_kv_layers: tuple
    target_index_layer: tuple
    target_index_topk: int
    mtp_fusion: str
    enable_hidden_correction: bool
    enable_ihc: bool
    mlp_type: str
    attn_causal: bool
    context_local_window: int | None

    FIELDS = (
        "num_hidden_layers",
        "block_size",
        "mask_token_id",
        "target_kv_layers",
        "target_index_layer",
        "target_index_topk",
        "mtp_fusion",
        "enable_hidden_correction",
        "enable_ihc",
        "mlp_type",
        "attn_causal",
        "context_local_window",
    )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], text: Mapping[str, Any]) -> "Hy4DFlyConfig":
        """The ``dfly_*`` keys of the top level, checked against the text backbone ``text``."""
        keys = {k for k in raw if k.startswith("dfly_")}
        unknown = sorted(keys - {f"dfly_{f}" for f in cls.FIELDS})
        missing = sorted({f"dfly_{f}" for f in cls.FIELDS} - keys)
        if unknown or missing:
            raise ValueError(f"dfly fields: unknown {unknown}, missing {missing}")
        v = {f: raw[f"dfly_{f}"] for f in cls.FIELDS}
        n_layers = text["num_hidden_layers"]
        indexer_types = list(text["indexer_types"])
        problems = []
        if type(v["num_hidden_layers"]) is not int or v["num_hidden_layers"] < 1:
            problems.append(f"dfly_num_hidden_layers={v['num_hidden_layers']!r}")
        if type(v["block_size"]) is not int or v["block_size"] < 2:
            problems.append(f"dfly_block_size={v['block_size']!r}: a block is the anchor plus at least one mask")
        if type(v["mask_token_id"]) is not int or not 0 <= v["mask_token_id"] < text["vocab_size"]:
            problems.append(f"dfly_mask_token_id={v['mask_token_id']!r} is outside the vocabulary")
        for name in ("target_kv_layers", "target_index_layer"):
            layers = v[name]
            if not isinstance(layers, list) or len(layers) != v["num_hidden_layers"]:
                problems.append(f"dfly_{name}={layers!r}: one target layer per draft layer")
            elif any(type(i) is not int or not 1 <= i < n_layers for i in layers):
                problems.append(f"dfly_{name}={layers!r}: a target layer outside [1, {n_layers})")
        if isinstance(v["target_kv_layers"], list) and len(set(v["target_kv_layers"])) != len(v["target_kv_layers"]):
            problems.append("dfly_target_kv_layers must be distinct")
        if isinstance(v["target_index_layer"], list):
            shared = [i for i in v["target_index_layer"] if type(i) is int and i < len(indexer_types)]
            not_full = [i for i in shared if indexer_types[i] != "full"]
            if not_full:
                problems.append(f"dfly_target_index_layer {not_full}: not layers that run their own indexer")
        if v["target_index_topk"] != text["index_topk"]:
            problems.append(f"dfly_target_index_topk={v['target_index_topk']!r} != index_topk {text['index_topk']}")
        # The only form the reference code we read implements (vLLM hy_v4/dfly_config.py).
        for name, want in (
            ("mtp_fusion", "slot0"),
            ("enable_hidden_correction", True),
            ("enable_ihc", False),
            ("mlp_type", "dense"),
            ("attn_causal", True),
            ("context_local_window", None),
        ):
            if v[name] != want:
                problems.append(f"dfly_{name}={v[name]!r}, expected {want!r}")
        if problems:
            raise ValueError("Hy4 dfly_* fields are not the DFly2 form the plan assumes:\n  " + "\n  ".join(problems))
        v["target_kv_layers"] = tuple(v["target_kv_layers"])
        v["target_index_layer"] = tuple(v["target_index_layer"])
        return cls(**v)


@dataclass(frozen=True)
class Hy4VLConfig:
    """A checked Hy4 config.json: the text backbone (as config.json spells it), vision and DFly2."""

    text: dict
    vision: Hy4VisionConfig
    dfly: Hy4DFlyConfig
    token_ids: dict

    @property
    def qk_norm(self) -> bool:
        return bool(self.text["qk_norm"])

    @property
    def mrope_section(self) -> tuple:
        return tuple(self.text["rope_parameters"]["mrope_section"])

    @property
    def mrope_interleaved(self) -> bool:
        return bool(self.text["rope_parameters"]["mrope_interleaved"])


def _check_identity(cfg: Mapping[str, Any]) -> None:
    """Refuse anything that is not a hy_v4_vl / HYV4VLForConditionalGeneration config, Hy4-preview's by name."""
    arch, model_type = cfg.get("architectures"), cfg.get("model_type")
    if model_type == TEXT_MODEL_TYPE or arch == PREVIEW_ARCHITECTURES:
        raise ValueError(
            f"this is a Hy4-preview config.json (model_type {model_type!r}, architectures {arch!r}), not Hy4's: "
            "read it with hy4_config.load_hy4_config_json / validate_hy4_config_dict"
        )
    if model_type != HF_MODEL_TYPE:
        raise ValueError(f"model_type {model_type!r} != {HF_MODEL_TYPE!r}")
    if arch != HF_ARCHITECTURES:
        raise ValueError(f"architectures {arch!r} != {HF_ARCHITECTURES!r}")


def _check_text_deltas(text: Mapping[str, Any], model_cfg: type) -> list[str]:
    """The Hy4-only text_config keys: qk_norm, the M-RoPE fields, the architectures it repeats."""
    problems = []
    if text.get("model_type") != TEXT_MODEL_TYPE:
        problems.append(f"text_config model_type {text.get('model_type')!r} != {TEXT_MODEL_TYPE!r}")
    if text.get("architectures", HF_ARCHITECTURES) != HF_ARCHITECTURES:
        problems.append(f"text_config architectures {text.get('architectures')!r} != {HF_ARCHITECTURES!r}")
    if text.get("qk_norm") is not model_cfg.QK_NORM:
        problems.append(f"text_config qk_norm={text.get('qk_norm')!r}, expected {model_cfg.QK_NORM!r}")
    rope = text.get("rope_parameters") or {}
    section = rope.get("mrope_section")
    if section is None or tuple(section) != model_cfg.MROPE_SECTION:
        problems.append(f"rope_parameters.mrope_section={section!r}, expected {list(model_cfg.MROPE_SECTION)}")
    elif sum(section) != model_cfg.QK_ROPE_HEAD_DIM // 2:
        problems.append(f"mrope_section {section} does not sum to qk_rope_head_dim / 2")
    if rope.get("mrope_interleaved") is not model_cfg.MROPE_INTERLEAVED:
        problems.append(f"rope_parameters.mrope_interleaved={rope.get('mrope_interleaved')!r}")
    unknown_rope = sorted(set(rope) - {"rope_type", "rope_theta", "mrope_section", "mrope_interleaved"})
    if unknown_rope:
        problems.append(f"rope_parameters has keys this reader does not know: {unknown_rope}")
    if text.get("first_k_dense_replace", model_cfg.NUM_DENSE_LAYERS) != model_cfg.NUM_DENSE_LAYERS:
        problems.append(f"first_k_dense_replace={text.get('first_k_dense_replace')!r}")
    return problems


def backbone_dict(text: Mapping[str, Any]) -> dict:
    """Hy4's text_config without the keys only Hy4 has (checked by ``_check_text_deltas``): the form the preview's
    validator (``hy4_config.validate_hy4_config_dict``) and ``hy4_config.hy4_hf_config`` read."""
    backbone = {k: v for k, v in text.items() if k not in _TEXT_ONLY_KEYS}
    backbone["rope_parameters"] = {
        k: v for k, v in (text.get("rope_parameters") or {}).items() if k in ("rope_type", "rope_theta")
    }
    return backbone


def validate_hy4_vl_config_dict(cfg: Mapping[str, Any], model_cfg: type = Hy4VLTextConfig) -> list[str]:
    """Every problem with a Hy4 config.json, as messages (empty when it is the configuration the plan assumes).

    Raises ValueError at once for a config that is not hy_v4_vl at all (a Hy4-preview one included)."""
    _check_identity(cfg)
    problems: list[str] = []
    text = cfg.get("text_config")
    if not isinstance(text, Mapping):
        return ["config.json has no text_config"]
    problems += _check_text_deltas(text, model_cfg)
    # The rest of the backbone against the preview's constants, without the keys checked above.
    problems += [f"text_config: {p}" for p in validate_hy4_config_dict(backbone_dict(text), model_cfg)]
    for key, value in cfg.items():
        if key in _TOP_VS_TEXT_EXEMPT or key.startswith("dfly_") or key in _TOP_LEVEL_TOKEN_IDS:
            continue
        if key in text and text[key] != value:
            problems.append(f"top-level {key}={value!r} differs from text_config's {text[key]!r}")
    for key, want in _TOP_LEVEL_TOKEN_IDS.items():
        got = cfg.get(key, text.get(key))
        if got != want:
            problems.append(f"{key}={got!r}, expected {want}")
    for key in ("image_newline_token_id", "video_token_id"):
        if key in text and text[key] != _TOP_LEVEL_TOKEN_IDS[key]:
            problems.append(f"text_config {key}={text[key]!r}, expected {_TOP_LEVEL_TOKEN_IDS[key]}")
    try:
        Hy4VisionConfig.from_dict(cfg.get("vision_config") or {})
    except ValueError as e:
        problems.append(str(e))
    try:
        Hy4DFlyConfig.from_dict(cfg, text)
    except (ValueError, KeyError, TypeError) as e:
        problems.append(f"{type(e).__name__}: {e}")
    return problems


def read_hy4_vl_config(cfg: Mapping[str, Any], model_cfg: type = Hy4VLTextConfig) -> Hy4VLConfig:
    """A Hy4 config.json (parsed) -> Hy4VLConfig, or ValueError listing every disagreement."""
    problems = validate_hy4_vl_config_dict(cfg, model_cfg)
    if problems:
        raise ValueError("Hy4 config.json does not match the Hy4 plan:\n  " + "\n  ".join(problems))
    text = dict(cfg["text_config"])
    return Hy4VLConfig(
        text=text,
        vision=Hy4VisionConfig.from_dict(cfg["vision_config"]),
        dfly=Hy4DFlyConfig.from_dict(cfg, text),
        token_ids={k: cfg.get(k, text.get(k)) for k in _TOP_LEVEL_TOKEN_IDS},
    )


def load_hy4_vl_config(path: str | Path, model_cfg: type = Hy4VLTextConfig) -> Hy4VLConfig:
    """Read and check ``config.json`` from a checkpoint directory (or the file itself)."""
    p = Path(path)
    if p.is_dir():
        p = p / "config.json"
    return read_hy4_vl_config(json.loads(p.read_text()), model_cfg)
