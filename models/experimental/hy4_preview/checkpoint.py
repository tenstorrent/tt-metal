# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which model a process runs: the checkpoint directory $HY4_HF_MODEL, read once (tenstorrent/tt-metal#68938;
hy4_specs/hy4_backbone_decode_spec.md section 3).

The family of a process is what ``$HY4_HF_MODEL/config.json`` says; no other variable selects a model.
``checkpoint()`` reads that file, names the checkpoint (tencent/Hy4-preview or tencent/Hy4), validates every value
the engine bakes against it and returns a ``CheckpointInfo``: the per-checkpoint constants (latent eps, MTP layer,
forms, mask and vision token ids) and the identity a stamp carries (name, Hub revision, a sampled hash of the
embedding). ``HY4_FAMILY`` (``preview`` | ``hy4``), when set, is a guard: a process directory ($HY4_HF_MODEL) of the
other family is refused.

Validation, in two layers:
    named checks    each value the decode engine bakes (dims, eps, the layer lists, the MoE and iHC constants, the
                    RoPE layout, the MTP / drafter layout), refused with the key and the reason
    catch-all       the text config against a frozen copy of the family's (``frozen_text``): a key that is new,
                    missing or differs is refused by name, except the few keys no code reads (``ALLOWED_TO_DIFFER``)

Torch and the standard library only: nothing here or in what it imports pulls in ttnn (host tests and the golden
recorder's environment import it without ttnn). The tree modules it reads constants from (fused/kv_store/frames.py,
fused/projections/prepare.py, reference/dfly2.py) are imported inside the functions that need them.

The functions ``model_name``, ``read_config``, ``hub_revision``, ``backbone_latent_eps`` and ``embedding_stamp`` are
also the drafter's (fused/dfly2/weights.py re-exports them): their results are part of the drafter's stamp on disk,
so their behaviour may not change without a new drafter stamp format.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch

MODEL = "tencent/Hy4"
PREVIEW = "tencent/Hy4-preview"
FAMILIES = {"preview": PREVIEW, "hy4": MODEL}  # HY4_FAMILY word -> checkpoint name
ROOT_ENV = "HY4_HF_MODEL"
FAMILY_ENV = "HY4_FAMILY"
REVISION_ENV = "HY4_HF_REVISION"
# the preview's latent norms: HF's RMSNorm default, which its modeling file and our engine use
PREVIEW_LATENT_EPS = 1e-6
INDEX_KEY_EPS = 1e-5  # the indexer's k_norm in both checkpoints (the engine's value; spec 2 row 7, ruling D6)
# The scalar for latent rows a truncating FP8 pack wrote (the prefill stack's), folded into the decode weights w_k / w_v
# (fused/model/prefill_decode_model.py append_form; hy4_backbone_decode_spec.md 4.4): the inverse of the pack's
# truncation bias on the stored values, a property of the number format rather than of the weights. Measured on
# both checkpoints from the same host script on each one's 6-layer 128-token golden (logs lane1_fp8 / lane3_fp8):
# mean stored gain over layers 0..5 0.95892 (preview) and 0.95862 (tencent/Hy4), inverse 1.0428 / 1.0432; mean
# relative bias -0.04117 / -0.04123, inverse of 1 + bias 1.0429 / 1.0430. The two differ less than the layers of one
# checkpoint do, so tencent/Hy4 keeps the preview's value; a board A/B (scalar on / off) confirms its entry.
LATENT_SCALE = {PREVIEW: 1.0430, MODEL: 1.0430}
EMBEDDING = "model.embed_tokens.weight"
STAMP_ROWS = 64  # embedding rows at the start, the middle and the end the embedding's hash is taken over
# fused/model/ends_fused.py VOCAB_PER_CHIP: the LM head's ids a chip holds (that module imports ttnn, so the value
# is repeated here; tests/test_checkpoint_host.py reads it from the source and holds the two equal)
VOCAB_PER_CHIP = 3776
HEAD_CHIPS = 32  # the LM head is split over all 32 chips
VISION_TOKEN_KEYS = (
    "image_start_token_id",
    "image_end_token_id",
    "image_token_id",
    "image_newline_token_id",
    "video_start_token_id",
    "video_end_token_id",
    "video_token_id",
)

# Keys no code reads: a value that differs from the frozen copy, or a key that is new or missing, is not refused.
ALLOWED_TO_DIFFER = ("first_k_dense_replace", "initializer_range", "use_cache", "architectures")
LAYERS = 78  # the decode model's layers; the layer lists are checked at this length


class CheckpointError(ValueError):
    """The checkpoint directory is not one this engine runs, or not the family HY4_FAMILY names."""


class NoCheckpointError(RuntimeError):
    """The process has no checkpoint: HY4_HF_MODEL is unset and no directory was handed in."""


# ---------------------------------------------------------------------------------------------------------------
# The frozen text configs, taken from the two config.json files (tencent/Hy4-preview @ 705d81ee51, tencent/Hy4 @
# d5189e504c). A new download that changes any of these values fails validation by the key's name.
# ---------------------------------------------------------------------------------------------------------------
_LAYER_TYPES = ["deepseek_sparse_attention"] * 78
_INDEXER_TYPES = ["full"] + ["full", "shared", "shared", "shared"] * 19 + ["full"]
_MLP_LAYER_TYPES = ["dense"] + ["sparse"] * 77

_PREVIEW_TEXT = {
    "architectures": ["HYV4ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bitwise_backward_align": False,
    "bos_token_id": 120000,
    "dtype": "bfloat16",
    "enable_ihc": True,
    "enable_lm_head_fp32": True,
    "eos_token_id": 120025,
    "gated_mla": True,
    "gating_type": "elementwise",
    "hc_eps": 1e-6,
    "hc_magnitude": 2.0,
    "hc_mult": 4,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 6144,
    "index_head_dim": 128,
    "index_n_heads": 32,
    "index_topk": 2048,
    "indexer_types": _INDEXER_TYPES,
    "initializer_range": 0.006,
    "intermediate_size": 18432,
    "kv_lora_rank": 512,
    "layer_types": _LAYER_TYPES,
    "learnable_sink": True,
    "learnable_sink_init": 0.0,
    "max_position_embeddings": 1048576,
    "mlp_layer_types": _MLP_LAYER_TYPES,
    "model_type": "hy_v4",
    "moe_intermediate_size": 2048,
    "mtp_loss_factor": 0.1,
    "n_group": 1,
    "n_routed_experts": 256,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "num_attention_heads": 64,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 78,
    "num_key_value_heads": 8,
    "num_nextn_predict_layers": 1,
    "pad_token_id": 120002,
    "q_lora_rank": 2048,
    "qk_head_dim": 256,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-5,
    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    "routed_scaling_factor": 2.827,
    "swiglu_limit": 10.0,
    "tie_word_embeddings": False,
    "topk_group": 1,
    "torch_dtype": "bfloat16",
    "transformers_version": "5.16.2",
    "use_cache": True,
    "use_dsa": True,
    "use_mla": True,
    "v_head_dim": 256,
    "vocab_size": 120832,
}

# tencent/Hy4's text config: the top level without ``text_config`` and ``vision_config``, overlaid by ``text_config``
# (``text_of``)
_HY4_TEXT = {
    "architectures": ["HYV4VLForConditionalGeneration"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bitwise_backward_align": False,
    "bos_token_id": 120000,
    "dfly_attn_causal": True,
    "dfly_block_size": 7,
    "dfly_context_local_window": None,
    "dfly_enable_hidden_correction": True,
    "dfly_enable_ihc": False,
    "dfly_mask_token_id": 120009,
    "dfly_mlp_type": "dense",
    "dfly_mtp_fusion": "slot0",
    "dfly_num_hidden_layers": 5,
    "dfly_target_index_layer": [61, 65, 69, 73, 77],
    "dfly_target_index_topk": 2048,
    "dfly_target_kv_layers": [61, 65, 69, 73, 77],
    "dtype": "bfloat16",
    "enable_ihc": True,
    "enable_lm_head_fp32": True,
    "eos_token_id": 120025,
    "first_k_dense_replace": 1,
    "gated_mla": True,
    "gating_type": "elementwise",
    "hc_eps": 1e-6,
    "hc_magnitude": 2.0,
    "hc_mult": 4,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 6144,
    "image_end_token_id": 120119,
    "image_newline_token_id": 120121,
    "image_start_token_id": 120118,
    "image_token_id": 120120,
    "index_head_dim": 128,
    "index_n_heads": 32,
    "index_topk": 2048,
    "indexer_types": _INDEXER_TYPES,
    "initializer_range": 0.006,
    "intermediate_size": 18432,
    "kv_lora_rank": 512,
    "layer_types": _LAYER_TYPES,
    "learnable_sink": True,
    "learnable_sink_init": 0.0,
    "max_position_embeddings": 1048576,
    "mlp_layer_types": _MLP_LAYER_TYPES,
    "model_type": "hy_v4",
    "moe_intermediate_size": 2048,
    "n_group": 1,
    "n_routed_experts": 256,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "num_attention_heads": 64,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 78,
    "num_key_value_heads": 8,
    "num_nextn_predict_layers": 0,
    "pad_token_id": 120002,
    "q_lora_rank": 2048,
    "qk_head_dim": 256,
    "qk_nope_head_dim": 192,
    "qk_norm": True,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-5,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [12, 10, 10],
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "routed_scaling_factor": 2.827,
    "swiglu_limit": 10.0,
    "tie_word_embeddings": False,
    "topk_group": 1,
    "transformers_version": "5.24.0",
    "use_cache": True,
    "v_head_dim": 256,
    "video_end_token_id": 120123,
    "video_start_token_id": 120122,
    "video_token_id": 120124,
    "vocab_size": 120832,
}

_FROZEN = {"preview": _PREVIEW_TEXT, "hy4": _HY4_TEXT}


def frozen_text(family: str) -> dict:
    """A copy of the frozen text config of ``family`` ("preview" | "hy4")."""
    return copy.deepcopy(_FROZEN[family])


# ---------------------------------------------------------------------------------------------------------------
# The checkpoint's identity. These five functions are part of the drafter's stamp (fused/dfly2/weights.py): their
# results on a directory may not change.
# ---------------------------------------------------------------------------------------------------------------
def _sha(*tensors) -> str:
    """A hash of BF16 tensors' shapes and values."""
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().to(torch.bfloat16).contiguous()
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.int16).numpy().tobytes())
    return h.hexdigest()[:32]


def model_name(config: dict) -> str:
    """Which checkpoint a config.json is: tencent/Hy4 (the VL architecture, no MTP layer, a drafter) or
    tencent/Hy4-preview (HYV4ForCausalLM with its MTP layer). Anything else is an error."""
    c = config.get("text_config", config)
    get = lambda k: c.get(k, config.get(k))
    arch = list(config.get("architectures") or [])
    if (
        "HYV4VLForConditionalGeneration" in arch
        and get("num_nextn_predict_layers") == 0
        and get("dfly_num_hidden_layers")
    ):
        return "tencent/Hy4"
    if "HYV4ForCausalLM" in arch and (get("num_nextn_predict_layers") or 0) > 0:
        return "tencent/Hy4-preview"
    raise ValueError(f"not a Hy4 checkpoint's config: architectures {arch}, MTP {get('num_nextn_predict_layers')}")


def read_config(root=None) -> dict:
    root = root or os.environ.get("HY4_HF_MODEL")
    assert root, "the checkpoint's config.json: set HY4_HF_MODEL"
    return json.loads((Path(root) / "config.json").read_text())


def hub_revision(root=None, env="HY4_HF_REVISION"):
    """The Hub commit a checkpoint directory was downloaded at: $``env`` (HY4_HF_REVISION; None: no variable), else
    the snapshot directory's name (an HF cache), else the commit ``hf download --local-dir`` recorded for config.json;
    None when unknown."""
    if env and os.environ.get(env):
        return os.environ[env]
    root = root or os.environ.get("HY4_HF_MODEL")
    if not root:
        return None
    parts = Path(root).resolve().parts
    if "snapshots" in parts[:-1]:
        return parts[parts.index("snapshots") + 1]
    meta = Path(root) / ".cache" / "huggingface" / "download" / "config.json.metadata"
    if meta.is_file():
        first = meta.read_text().splitlines()[:1]
        return first[0].strip() if first else None
    return None


def _rows_sampled(vocab: int) -> list:
    n = min(STAMP_ROWS, vocab)
    return sorted({(a, a + n) for a in (0, max(0, vocab // 2 - n // 2), vocab - n)})


def embedding_stamp(embedding: torch.Tensor | None = None, root=None) -> dict:
    """The backbone embedding the three tables are functions of: its shape and a hash of STAMP_ROWS rows at its start,
    middle and end (read by slice from $HY4_HF_MODEL when ``embedding`` is not handed in)."""
    if embedding is None:
        import safetensors

        root = Path(root or os.environ["HY4_HF_MODEL"])
        name = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"][EMBEDDING]
        with safetensors.safe_open(str(root / name), framework="pt") as f:
            rows = f.get_slice(EMBEDDING)
            vocab, width = (int(v) for v in rows.get_shape())
            sample = [rows[a:b] for a, b in _rows_sampled(vocab)]
    else:
        vocab, width = (int(v) for v in embedding.shape)
        sample = [embedding[a:b] for a, b in _rows_sampled(vocab)]
    return {"vocab": vocab, "width": width, "sha": _sha(*sample)}


def backbone_latent_eps(config: dict) -> float:
    """The latent norms' eps of a backbone checkpoint (spec 2.2): tencent/Hy4's ``rms_norm_eps`` (1e-5), the
    preview's 1e-6 (HF's RMSNorm default, which its modeling file and our engine use)."""
    name = model_name(config)
    if name == MODEL:
        c = config.get("text_config", config)
        return float(c.get("rms_norm_eps", config.get("rms_norm_eps")))
    return PREVIEW_LATENT_EPS


# ---------------------------------------------------------------------------------------------------------------
# The checkpoint of a process
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CheckpointInfo:
    """What a process knows of its checkpoint. One instance per directory (``checkpoint`` caches it): ``text`` is
    shared and must not be changed by its readers.

    (Not ``Checkpoint``: tt/model.py has an unrelated class of that name, a tensor reader.)"""

    family: str  # "preview" | "hy4"
    name: str  # "tencent/Hy4-preview" | "tencent/Hy4"
    root: Path  # the directory, resolved
    revision: str | None  # the Hub commit (hub_revision)
    fingerprint: str  # embedding_stamp()["sha"]: STAMP_ROWS x 3 sampled rows of embed_tokens, read by slice
    text: dict  # the text backbone's config (text_of)
    latent_eps: float  # q_a_layernorm / kv_a_layernorm: preview 1e-6, hy4 rms_norm_eps (1e-5)
    norm_eps: float  # rms_norm_eps: layer norms, final norm, iHC RMS (1e-5 in both)
    hc_eps: float  # iHC pre / post eps (1e-6 in both)
    index_key_eps: float  # the indexer's k_norm (1e-5 in both)
    mtp_layers: int  # preview 1, hy4 0
    forms: tuple  # the decode model's forms this checkpoint has: ("plain", "mtp", "dfly2") | ("plain", "dfly2")
    mask_token_id: int | None  # hy4: dfly_mask_token_id (120009); preview: None
    vision_token_ids: tuple  # hy4: the image / video ids (120118 .. 120124); preview: ()
    # the scalar for rows a truncating pack wrote, folded into the decode weights (LATENT_SCALE; spec 4.4)
    latent_scale: float

    def stamp(self) -> dict:
        """The identity a stamp of weights, goldens or a model carries."""
        return {"family": self.family, "name": self.name, "revision": self.revision, "fingerprint": self.fingerprint}


def text_of(config: dict) -> dict:
    """The text backbone's config of a config.json: the file itself (hy_v4), or (hy_v4_vl) the top level without
    ``text_config`` and ``vision_config``, overlaid by ``text_config`` (``layer_types`` and ``mlp_layer_types`` are
    only there). A key that is in both places is read from ``text_config`` only, as vLLM and Dfly2Config.from_hf
    read it: its top-level copy (``model_type`` included) is not validated."""
    if "text_config" not in config:
        return copy.deepcopy(config)
    top = {k: v for k, v in config.items() if k not in ("text_config", "vision_config")}
    return copy.deepcopy({**top, **config["text_config"]})


def family_of(name: str) -> str:
    return next(f for f, n in FAMILIES.items() if n == name)


def _rope(text: dict) -> dict:
    """rope_parameters when it is an object; else {} (its named checks then report None)."""
    value = text.get("rope_parameters")
    return value if isinstance(value, dict) else {}


def _baked(family: str, text: dict) -> list:
    """(key, value of the text config, what the engine bakes, why) of every named check. A value is accepted when it
    equals the baked one (``_equal``: a flag only as the same bool)."""
    from models.experimental.hy4_preview.fused.kv_store import frames
    from models.experimental.hy4_preview.fused.projections.prepare import is_full

    n = LAYERS  # the lists are expected at the baked depth; a different num_hidden_layers is its own line
    mlp = text.get("mlp_layer_types")
    mlp = list(mlp) if isinstance(mlp, list) else None
    rows = [
        ("hidden_size", text.get("hidden_size"), 6144, "the hidden width of every program"),
        ("num_hidden_layers", text.get("num_hidden_layers"), LAYERS, "the decode model's layers and latent slots"),
        (
            "vocab_size",
            text.get("vocab_size"),
            HEAD_CHIPS * VOCAB_PER_CHIP,
            "32 x VOCAB_PER_CHIP (fused/model/ends_fused.py)",
        ),
        ("num_attention_heads", text.get("num_attention_heads"), 64, "2 heads a chip on 32 chips"),
        ("q_lora_rank", text.get("q_lora_rank"), 2048, "the query latent"),
        ("kv_lora_rank", text.get("kv_lora_rank"), 512, "the cached latent"),
        ("qk_nope_head_dim", text.get("qk_nope_head_dim"), 192, "the head's non-rotated part"),
        ("qk_rope_head_dim", text.get("qk_rope_head_dim"), 64, "the head's rotated part"),
        ("v_head_dim", text.get("v_head_dim"), 256, "the value head"),
        ("index_n_heads", text.get("index_n_heads"), 32, "the indexer's heads"),
        ("index_head_dim", text.get("index_head_dim"), 128, "the cached index key"),
        ("index_topk", text.get("index_topk"), 2048, "the keys a DSA query keeps"),
        ("n_routed_experts", text.get("n_routed_experts"), 256, "the expert layout"),
        ("num_experts_per_tok", text.get("num_experts_per_tok"), 8, "the router's top-k"),
        ("n_shared_experts", text.get("n_shared_experts"), 1, "the shared expert"),
        ("routed_scaling_factor", text.get("routed_scaling_factor"), 2.827, "the router's scale"),
        ("swiglu_limit", text.get("swiglu_limit"), 10, "the clamped SwiGLU"),
        ("hc_mult", text.get("hc_mult"), 4, "the iHC residual streams"),
        ("rope_parameters.rope_theta", _rope(text).get("rope_theta", text.get("rope_theta")), 1e7, "RoPE"),
        ("tie_word_embeddings", text.get("tie_word_embeddings"), False, "the LM head is its own tensor"),
        (
            "indexer_types",
            text.get("indexer_types"),
            ["full" if is_full(L) else "shared" for L in range(n)],
            "fused/projections/prepare.py is_full",
        ),
        ("mlp_layer_types[0]", mlp[0] if mlp else None, "dense", "layer 0's FFN is dense"),
        (
            "mlp_layer_types[1:]",
            mlp[1:] if mlp else None,
            ["sparse"] * (n - 1),
            "decode_model.py: dense = (layer == 0); 78 layers",
        ),
        (
            "layer_types",
            text.get("layer_types"),
            ["deepseek_sparse_attention"] * n,
            "every layer is DSA; 78 layers",
        ),
        ("rms_norm_eps", text.get("rms_norm_eps"), 1e-5, "layer norms, final norm, iHC RMS"),
        ("hc_eps", text.get("hc_eps"), 1e-6, "the iHC pre / post eps"),
        ("hc_magnitude", text.get("hc_magnitude"), 2.0, "reference/ihc.py magnitude"),
        ("enable_ihc", text.get("enable_ihc"), True, "the iHC sites"),
        ("gated_mla", text.get("gated_mla"), True, "the attention's output gate"),
        ("gating_type", text.get("gating_type"), "elementwise", "the attention's output gate"),
        ("learnable_sink", text.get("learnable_sink"), True, "the attention's sink"),
        ("norm_topk_prob", text.get("norm_topk_prob"), True, "the router normalises its top-k"),
        ("enable_lm_head_fp32", text.get("enable_lm_head_fp32"), True, "fp32 logits"),
        ("intermediate_size", text.get("intermediate_size"), 18432, "layer 0's dense FFN"),
        ("moe_intermediate_size", text.get("moe_intermediate_size"), 2048, "an expert's width"),
        ("hidden_act", text.get("hidden_act"), "silu", "the FFN's activation"),
        ("n_group", text.get("n_group"), 1, "the router has no groups"),
        ("topk_group", text.get("topk_group"), 1, "the router has no groups"),
        (
            "max_position_embeddings",
            text.get("max_position_embeddings"),
            frames.TABLE_FRAMES * frames.FRAME_TOKENS,
            "TABLE_FRAMES x 8192 (fused/kv_store/frames.py)",
        ),
    ]
    if family == "hy4":
        rows += [
            ("rope_parameters.mrope_section", _rope(text).get("mrope_section"), [12, 10, 10], "M-RoPE, text"),
            ("rope_parameters.mrope_interleaved", _rope(text).get("mrope_interleaved"), True, "M-RoPE, text"),
            # model_name already refuses an Hy4 config with an MTP layer (its message, before this list is built);
            # the row states the baked value and holds if model_name's rule ever changes
            ("num_nextn_predict_layers", text.get("num_nextn_predict_layers"), 0, "tencent/Hy4 has no MTP layer"),
        ]
    else:
        rows += [
            ("num_nextn_predict_layers", text.get("num_nextn_predict_layers"), 1, "the preview's one MTP layer"),
        ]
    return rows


def _equal(a, b, exact: bool = False) -> bool:
    """JSON values equal, a bool only to the same bool (True == 1 in Python). ``exact``: of the same type at every
    level as well (78.0 is not 78), for comparing with the frozen copy, whose values have the files' JSON types."""
    if exact and type(a) is not type(b):
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y, exact) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k], exact) for k in a)
    return a == b


def _failures(family: str, text: dict) -> list:
    """Every way ``text`` differs from what the engine bakes and from the family's frozen text config, as messages
    that start with the key's name."""
    bad = []
    for key, have, want, why in _baked(family, text):
        if not _equal(have, want):
            bad.append((key, f"{key}: {_short(have)}, the engine bakes {_short(want)} ({why})"))
    if text.get("qk_norm", True) is False:
        bad.append(("qk_norm", "qk_norm: false, the engine normalises the latent q and kv (q_a / kv_a_layernorm)"))
    if family == "hy4":
        from models.experimental.hy4_preview.reference import dfly2 as D

        try:
            D.Dfly2Config.from_hf(text)
        except (AssertionError, AttributeError, IndexError, TypeError, KeyError, ValueError) as e:
            bad.append(("dfly_*", f"dfly_*: Dfly2Config.from_hf refuses the drafter's fields ({e!r})"))
    named = {key.split(".")[0].split("[")[0] for key, _ in bad}
    frozen = _FROZEN[family]
    for key in sorted(set(text) | set(frozen)):
        if key in named or key in ALLOWED_TO_DIFFER:
            continue
        if key not in frozen:
            bad.append((key, f"{key}: a key the frozen {family} config does not have ({_short(text[key])})"))
        elif key not in text:
            bad.append((key, f"{key}: missing (the frozen {family} config has {_short(frozen[key])})"))
        elif not _equal(text[key], frozen[key], exact=True):
            bad.append((key, f"{key}: {_short(text[key])}, the frozen {family} config has {_short(frozen[key])}"))
    return [message for _, message in bad]


def _short(value) -> str:
    if isinstance(value, list) and len(value) > 8:
        return f"[{', '.join(repr(v) for v in value[:3])}, ... {len(value)} entries]"
    return repr(value)


def _check_family(name: str, root: Path) -> None:
    """The HY4_FAMILY guard on the process's directory: set, it must name that directory's family."""
    word = os.environ.get(FAMILY_ENV)
    if not word:
        return
    if word not in FAMILIES:
        raise CheckpointError(f"{FAMILY_ENV}={word!r}: one of {sorted(FAMILIES)}")
    if FAMILIES[word] != name:
        raise CheckpointError(
            f"{FAMILY_ENV}={word} ({FAMILIES[word]}) but {root} is {name} ({family_of(name)}): "
            f"the directory decides the model; fix {ROOT_ENV} or {FAMILY_ENV}"
        )


_CACHE: dict = {}


def _resolve(root) -> tuple:
    """(the resolved directory, whether it is the process's own: $HY4_HF_MODEL)."""
    own = os.environ.get(ROOT_ENV)
    own = Path(own).resolve() if own else None
    if root is None:
        if own is None:
            raise NoCheckpointError(f"no checkpoint: {ROOT_ENV} is unset (the model's directory)")
        path, given = own, f"{ROOT_ENV}={os.environ[ROOT_ENV]}"
    else:
        path, given = Path(root).resolve(), f"directory {root}"
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"{path / 'config.json'}: no checkpoint config ({given})")
    return path, path == own


def _read(path: Path, own: bool) -> CheckpointInfo:
    """Read, name, guard (the process's directory only) and validate one directory."""
    try:
        config = read_config(path)
    except ValueError as e:  # json.JSONDecodeError, UnicodeDecodeError
        raise CheckpointError(f"{path / 'config.json'}: not a JSON config ({e})") from e
    if not isinstance(config, dict):
        raise CheckpointError(f"{path / 'config.json'}: a JSON {type(config).__name__}, not an object")
    if not isinstance(config.get("text_config", {}), dict):
        raise CheckpointError(f"{path}: text_config: {_short(config['text_config'])}, not an object")
    try:
        name = model_name(config)
    except (ValueError, TypeError, AttributeError) as e:
        raise CheckpointError(
            f"{path}: {e} (architectures, num_nextn_predict_layers and dfly_num_hidden_layers name the checkpoint)"
        ) from e
    if own:
        _check_family(name, path)
    family = family_of(name)
    text = text_of(config)
    bad = _failures(family, text)
    if bad:
        raise CheckpointError(f"{path} ({name}) is not the model this engine bakes:\n  " + "\n  ".join(bad))
    hy4 = family == "hy4"
    return CheckpointInfo(
        family=family,
        name=name,
        root=path,
        revision=hub_revision(path, env=REVISION_ENV if own else None),
        fingerprint=embedding_stamp(root=path)["sha"],
        text=text,
        latent_eps=backbone_latent_eps(config),
        norm_eps=float(text["rms_norm_eps"]),
        hc_eps=float(text["hc_eps"]),
        index_key_eps=INDEX_KEY_EPS,
        mtp_layers=int(text["num_nextn_predict_layers"]),
        forms=("plain", "dfly2") if hy4 else ("plain", "mtp", "dfly2"),
        mask_token_id=int(text["dfly_mask_token_id"]) if hy4 else None,
        vision_token_ids=tuple(sorted(int(text[k]) for k in VISION_TOKEN_KEYS)) if hy4 else (),
        latent_scale=LATENT_SCALE[name],
    )


def checkpoint(root=None) -> CheckpointInfo:
    """The checkpoint of ``root`` (default $HY4_HF_MODEL), validated.

    The process's directory is $HY4_HF_MODEL (``root`` None, or a ``root`` that resolves to it). Only there do the
    HY4_FAMILY guard (checked at every call, the cache included) and the HY4_HF_REVISION override apply; another
    directory handed in (a drafter's backbone of the other family, a stand-in) is validated and named, not guarded,
    and its revision is what the directory records.

    Cached by the resolved directory, the revision override and config.json's modification time and size: a
    directory whose config.json is rewritten is read again; one whose other files are replaced in place is not
    (``checkpoint.cache_clear()``). Raises NoCheckpointError without a directory, FileNotFoundError without its
    config.json, CheckpointError when the directory is not a checkpoint this engine runs or not the family
    HY4_FAMILY names."""
    path, own = _resolve(root)
    stat = (path / "config.json").stat()
    key = (path, (os.environ.get(REVISION_ENV) or None) if own else None, stat.st_mtime_ns, stat.st_size)
    ck = _CACHE.get(key)
    if ck is None:
        ck = _CACHE[key] = _read(path, own)
    elif own:
        _check_family(ck.name, path)
    return ck


checkpoint.cache_clear = _CACHE.clear


def checkpoint_or_none() -> CheckpointInfo | None:
    """``checkpoint()``, or None when HY4_HF_MODEL is unset (a host test on stand-ins: no checkpoint). For code that
    only logs or compares; a set variable that names a bad directory still raises."""
    if not os.environ.get(ROOT_ENV):
        return None
    return checkpoint()


def assert_text_only(ids, ck: CheckpointInfo | None = None) -> None:
    """Refuse token ids that are the checkpoint's vision tokens (``ck``; default ``checkpoint_or_none()``: a process
    without HY4_HF_MODEL has no checkpoint and so no vision tokens): the decode engine runs text only (no image /
    video embedding, RoPE delta 0). ``ids``: a tensor or numpy array of any shape and integer or float dtype, or a
    (nested) sequence or iterable of ints; compared as int64. The error names the first such id and its position
    (an index, or a tuple of indices for more than one dimension)."""
    ck = ck if ck is not None else checkpoint_or_none()
    if ck is None or not ck.vision_token_ids:
        return
    if not isinstance(ids, torch.Tensor):
        if not isinstance(ids, (list, tuple)) and not hasattr(ids, "__array__") and hasattr(ids, "__iter__"):
            ids = list(ids)  # a generator or another iterable torch does not take
        ids = torch.as_tensor(ids)
    ids = ids.to(torch.int64)
    hit = torch.isin(ids, torch.tensor(ck.vision_token_ids, dtype=torch.int64, device=ids.device))
    if bool(hit.any()):
        where = tuple(int(i) for i in hit.nonzero()[0])
        pos = where[0] if len(where) == 1 else where
        raise ValueError(
            f"token {int(ids[where])} at position {pos} is a vision token of {ck.name} "
            f"({ck.vision_token_ids[0]} .. {ck.vision_token_ids[-1]}): text only"
        )
