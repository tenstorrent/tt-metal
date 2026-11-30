# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash config and checkpoint access, on top of the V4-Flash loader."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from models.experimental.deepseek_v4_flash.tt.quant import dequantize_fp8_block, dequantize_mxfp4
from models.experimental.deepseek_v4_flash.tt.weight_loader import DeepseekV4WeightLoader, resolve_snapshot_dir

# DEEPSEEK_V41_MODEL_DIR overrides it (e.g. the original deepseek-ai checkpoint, which a host may hold alone).
DEFAULT_MODEL_DIR = Path(
    os.environ.get(
        "DEEPSEEK_V41_MODEL_DIR", "~/.cache/huggingface/hub/models--mrfakename--DeepSeek-V4.1-Flash-1017-abliterated"
    )
).expanduser()
# Converted ttnn weights: the V4-Flash cache root, one subdirectory per checkpoint, as its demos keep it.
CACHE_DIR = os.path.join(os.environ.get("DEEPSEEK_V4_CACHE_DIR", "../cache"), DEFAULT_MODEL_DIR.name)


def cache_model_name(model_dir) -> str:
    """Subdirectory of the weight-cache root that holds ``model_dir``'s converted weights.

    A HuggingFace hub repo (``models--org--name``) and a ``snapshots/<hash>`` directory inside it
    share the repo name, so ``--model-dir`` set to either path reads the cache
    ``fill_expert_cache`` writes for that checkpoint. A directory that is not inside such a repo
    uses its own name.
    """
    raw = Path(model_dir).expanduser()
    paths = [raw]
    try:
        resolved = raw.resolve()
    except OSError:
        resolved = None
    if resolved is not None and resolved != raw:
        paths.append(resolved)
    for path in paths:
        for candidate in (path, *path.parents):
            if candidate.name.startswith("models--"):
                return candidate.name
    return raw.name


# AngelSpec's DFly2 drafter for this checkpoint (AngelSlim/DS-V4.1-Flash-DFly2-B6); DEEPSEEK_V41_DFLY2_DIR overrides it.
DFLY2_MODEL_DIR = Path(
    os.environ.get("DEEPSEEK_V41_DFLY2_DIR", "~/.cache/huggingface/hub/models--AngelSlim--DS-V4.1-Flash-DFly2-B6")
).expanduser()
# Which drafter speculative decode builds: "dspark" (the checkpoint's mtp.0..2) or "dfly2" (DFLY2_MODEL_DIR).
DRAFTER = os.environ.get("DEEPSEEK_V41_DRAFTER", "dspark")
# One 1x4 stage per Galaxy row. At 8 stages V4.1's 40 layers are five per stage.
DEFAULT_NUM_STAGES = 8
# The stage whose 1x4 submesh runs the image encoder. A KV-only prefill leaves stages 5-7 idle, so
# an encode there does not compete with prefill compute.
VISION_STAGE = int(os.environ.get("DEEPSEEK_V41_VISION_STAGE", "5"))


def pipeline_stage_count() -> int:
    """How many 1xTP pipeline stages a V4.1 model, test, or demo should open.

    ``DEEPSEEK_V4_NUM_STAGES`` (default :data:`DEFAULT_NUM_STAGES`). When that is unset,
    ``DEEPSEEK_V4_PREFILL_STAGES`` still applies, so existing prefill runs keep their knob.
    """
    name = "DEEPSEEK_V4_NUM_STAGES"
    raw = os.environ.get(name)
    if raw is None or raw == "":
        name = "DEEPSEEK_V4_PREFILL_STAGES"
        raw = os.environ.get(name, str(DEFAULT_NUM_STAGES))
    try:
        stages = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not an integer") from exc
    if stages < 1:
        raise ValueError(f"{name}={stages} must be >= 1")
    return stages


# V4.1 quantizes its fp8 weights in 32x32 blocks (V4-Flash: 128x128).
FP8_BLOCK = (32, 32)
# HF names the V4 attention block reads; the V4 loader maps them onto ``layers.N.attn.*``.
_V4_ATTENTION_KEYS = (
    "q_a_proj.weight",
    "q_a_norm.weight",
    "q_b_proj.weight",
    "kv_proj.weight",
    "kv_norm.weight",
    "o_a_proj.weight",
    "o_b_proj.weight",
    "sinks",
)
# HF names of the V4 MoE block's router and shared expert; the V4 loader maps them onto
# ``layers.N.ffn.*``.
_V4_MOE_KEYS = (
    "gate.weight",
    "gate.e_score_correction_bias",
    "shared_experts.gate_proj.weight",
    "shared_experts.up_proj.weight",
    "shared_experts.down_proj.weight",
)
# HF names of the V4 decoder layer's own tensors; the V4 loader maps them onto ``layers.N.hc_attn_fn``,
# ``layers.N.attn_norm.weight``, ...
_V4_DECODER_LAYER_KEYS = (
    "attn_hc.fn",
    "attn_hc.base",
    "attn_hc.scale",
    "ffn_hc.fn",
    "ffn_hc.base",
    "ffn_hc.scale",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
)


def load_config(model_dir=DEFAULT_MODEL_DIR) -> SimpleNamespace:
    """The checkpoint's ``text_config``, plus the ``layer_types`` and ``num_local_experts`` the
    V4 blocks key on.

    Compressed layers get a type V4 has no compressor for, so the V4 block builds none.
    """
    with open(resolve_snapshot_dir(Path(model_dir)) / "config.json") as f:
        cfg = json.load(f)["text_config"]
    cfg["layer_types"] = ["sliding_attention" if r == 0 else "compressed_attention" for r in cfg["compress_ratios"]]
    cfg["num_local_experts"] = cfg["n_routed_experts"]
    return SimpleNamespace(**cfg)


def load_vision_config(model_dir=DEFAULT_MODEL_DIR) -> SimpleNamespace:
    """The checkpoint's ``vision_config`` (``num_hidden_layers``, ``hidden_size``, ``patch_size``,
    ``downsample_ratio``, ...), plus ``image_token_id`` and the LLM's ``hidden_size`` as
    ``text_hidden_size`` (the width of the aligner's output rows)."""
    with open(resolve_snapshot_dir(Path(model_dir)) / "config.json") as f:
        cfg = json.load(f)
    return SimpleNamespace(
        **cfg["vision_config"],
        image_token_id=cfg["image_token_id"],
        text_hidden_size=cfg["text_config"]["hidden_size"],
    )


def dequantized(loader: DeepseekV4WeightLoader, name: str, translate: bool = False):
    """Thunk returning checkpoint tensor ``name`` in fp32: fp8 blocks and MXFP4 (int8-packed, the
    routed experts) dequantized."""

    def load():
        w, s = loader.get_tensor(name, translate=translate), loader.get_scale(name, translate=translate)
        if s is None:
            return w.float()
        if w.dtype == torch.int8:
            return dequantize_mxfp4(w, s)
        return dequantize_fp8_block(w, s, block=FP8_BLOCK)

    return load


def attention_weights(loader: DeepseekV4WeightLoader, layer_idx: int) -> dict:
    """Lazy fp32 weights of layer ``layer_idx``'s attention, as thunks.

    The V4 keys are HF names; the V4.1 compressor / indexer keep their checkpoint names
    (``compressor.wkv.weight``, ``indexer.wq_b.weight``, ...).
    """
    weights = {k: dequantized(loader, f"layers.{layer_idx}.self_attn.{k}", True) for k in _V4_ATTENTION_KEYS}
    prefix = f"layers.{layer_idx}.attn."
    for name in loader.keys():
        if name.startswith((prefix + "compressor.", prefix + "indexer.")) and not name.endswith(".scale"):
            weights[name[len(prefix) :]] = dequantized(loader, name)
    return weights


def moe_weights(loader: DeepseekV4WeightLoader, layer_idx: int) -> dict:
    """Lazy fp32 router and shared-expert weights of layer ``layer_idx``'s MoE, as thunks under
    the V4 block's HF names, plus the router's image-token bias ``gate.bias_vl`` (its checkpoint name).
    The routed experts come from :func:`expert_provider`."""
    weights = {k: dequantized(loader, f"layers.{layer_idx}.mlp.{k}", True) for k in _V4_MOE_KEYS}
    weights["gate.bias_vl"] = dequantized(loader, f"layers.{layer_idx}.ffn.gate.bias_vl")
    return weights


def expert_provider(loader: DeepseekV4WeightLoader, layer_idx: int):
    """``provider(e) -> (gate_up [2I, D], down [D, I])``: routed expert ``e`` of layer
    ``layer_idx`` in fp32, gate_up being ``cat([gate, up])`` -- what the V4 experts upload."""
    prefix = f"layers.{layer_idx}.mlp.experts"

    def provider(e: int):
        gate, up, down = (
            dequantized(loader, f"{prefix}.{e}.{p}.weight", True)() for p in ("gate_proj", "up_proj", "down_proj")
        )
        return torch.cat([gate, up]), down

    return provider


def engram_weights(loader: DeepseekV4WeightLoader, layer_idx: int) -> dict:
    """Lazy fp32 ``wkv.weight`` ``[(hc+1)*D, n_hash_cols*head_dim]``, ``q_weight`` and ``k_weight`` ``[hc, D]``
    of layer ``layer_idx``'s Engram, as thunks. The n-gram table is not here: it stays on the host
    (see :mod:`.engram_lookup`)."""
    prefix = f"layers.{layer_idx}.engram."
    return {k: dequantized(loader, prefix + k) for k in ("wkv.weight", "q_weight", "k_weight")}


def dspark_weights(loader: DeepseekV4WeightLoader, stage: int) -> dict:
    """Lazy fp32 weights of DSpark stage ``stage`` (``mtp.{stage}.*``), as thunks under their checkpoint
    names with the prefix stripped (``attn.wq_a.weight``, ``hc_attn_fn``, ``ffn.gate.bias``, ...). The routed
    experts come from :func:`dspark_expert_provider`."""
    prefix = f"mtp.{stage}."
    return {
        name[len(prefix) :]: dequantized(loader, name)
        for name in loader.keys()
        if name.startswith(prefix) and not name.endswith(".scale") and ".ffn.experts." not in name
    }


class DFly2Loader(DeepseekV4WeightLoader):
    """The DFly2 checkpoint (``model.layers.{i}.*``, ``model.mtp_fusion.*``, ``model.hidden_correction.*``,
    ``model.final_norm.weight``) under the names this checkpoint gives its DSpark drafter: layer ``i`` as ``mtp.{i}.``
    and the rest without the ``model.`` prefix. Its three layers have DSpark's stage layout (mHC, latent MQA, a
    128-expert top-3 MoE with a shared expert, FP4 experts), so :func:`dspark_weights` and
    :func:`dspark_expert_provider` read them as they are."""

    def __init__(self, model_dir=DFLY2_MODEL_DIR):
        super().__init__(model_dir)
        self._raw = {}
        for raw in list(self._name_to_shard):
            name = raw[len("model.") :] if raw.startswith("model.") else raw
            if name.startswith("layers."):
                i, rest = name[len("layers.") :].split(".", 1)
                name = f"mtp.{i}.{rest}"
            self._raw[name] = raw
        self._name_to_shard = {name: self._name_to_shard[raw] for name, raw in self._raw.items()}

    def get_tensor(self, name: str, *, translate: bool = False) -> torch.Tensor:
        return self._open_shard(str(self.shard_of(name, translate=False))).get_tensor(self._raw[name])

    def get_scale(self, name: str, *, translate: bool = False):
        if not name.endswith(".weight"):
            return None
        scale = name[: -len(".weight")] + ".scale"
        return self.get_tensor(scale) if scale in self._raw else None


def dspark_expert_provider(loader: DeepseekV4WeightLoader, stage: int):
    """:func:`expert_provider` for DSpark stage ``stage``, whose experts keep the checkpoint's
    ``w1`` / ``w3`` / ``w2`` (gate / up / down) names."""
    prefix = f"mtp.{stage}.ffn.experts"

    def provider(e: int):
        gate, up, down = (dequantized(loader, f"{prefix}.{e}.{p}.weight")() for p in ("w1", "w3", "w2"))
        return torch.cat([gate, up]), down

    return provider


def decoder_layer_weights(loader: DeepseekV4WeightLoader, layer_idx: int, config) -> dict:
    """Lazy fp32 weights of decoder layer ``layer_idx``, as thunks: :func:`attention_weights` under
    ``self_attn.``, :func:`moe_weights` under ``mlp.``, :func:`engram_weights` under ``engram.`` (Engram
    layers only), and the hyper-connections and norms under the V4 decoder layer's HF names."""
    weights = {k: dequantized(loader, f"layers.{layer_idx}.{k}", True) for k in _V4_DECODER_LAYER_KEYS}
    weights.update({f"self_attn.{k}": v for k, v in attention_weights(loader, layer_idx).items()})
    weights.update({f"mlp.{k}": v for k, v in moe_weights(loader, layer_idx).items()})
    if layer_idx in config.engram_layer_ids:
        weights.update({f"engram.{k}": v for k, v in engram_weights(loader, layer_idx).items()})
    return weights
