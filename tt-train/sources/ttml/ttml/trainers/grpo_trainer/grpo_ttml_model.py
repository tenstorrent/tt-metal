# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Setup and weight export for the ttml Llama and Qwen3 models that GRPO trains.

:func:`setup_ttml_model` opens the device and builds the model and tokenizer from
a HuggingFace ID or local directory. :class:`GRPOTrainer` calls it and owns the
result; rollout samplers receive the model and tokenizer from the trainer.

:func:`weights_ref_hf_dict` exports a ttml model's parameters as an HF-keyed dict of
on-device ``ttnn.Tensor`` handles, the wire format consumed by tt-transformers'
``Transformer.update_weights(hf_state_dict, hf_rope=False)``.

Qwen3: both stacks store Q/K rows in the same interleaved (Meta-permute-equivalent)
layout:

  - ttml's ``load_weights_from_hf`` runs :func:`unpermute_proj_rows` on
    ``q_proj`` / ``k_proj`` and :func:`unpermute_norm_weights` on ``q_norm`` /
    ``k_norm`` (see ``ttml.models.qwen3.weights``).
  - tt-transformers' ``convert_hf_qkv_to_meta_format`` runs :func:`reverse_permute`
    on ``q_proj`` / ``k_proj`` and :func:`reverse_permute_1d` on ``q_norm`` /
    ``k_norm`` (see ``models/tt_transformers/tt/load_checkpoints.py``).

Both produce the same interleaved rows ``[r0, i0, r1, i1, ...]`` per head. So a
ttml Qwen3 parameter can be handed straight to tt-transformers'
``Transformer.update_weights(hf_rope=False)`` under its HF key -- no additional
permutation. The only shape rewrite is splitting ttml's fused ``kv_proj`` back
into HF's separate ``k_proj`` / ``v_proj``.

The Qwen3 dict is layout-identical to the Llama one (bf16, TILE, DRAM-interleaved,
replicated, HF Linear shapes wrapped in two leading unit dims), so the same weight
transport accepts it without changes.
"""

from __future__ import annotations

from dataclasses import replace as _dc_replace
import gc
import logging
import os
import time
from typing import Any, Optional, Tuple

import numpy as np
import torch
import ttnn

import ttml
from ttml.checkpointing import load_checkpoint
from ttml.common.config import DeviceConfig, TransformerConfig
from ttml.common.utils import apply_precision, build_mesh
from ttml.models import RunnerType, WeightTyingType
from ttml.models.llama import Llama, LlamaConfig, compute_swiglu_intermediate_size, load_from_safetensors
from ttml.models.qwen3 import Qwen3, create_qwen3_config_from_hf
from ttml.models.qwen3.weights import load_weights_from_hf
from ttml.modules.lora import LoraConfig, LoraModel, merge_lora_weight

from .distributed import resolve_batch_layout
from .peft_export import resolve_lora_target_modules

_SUPPORTED_KINDS = ("llama", "qwen3", "qwen38")

CHECKPOINT_FILE = "checkpoint.pkl"


def _download_hf_repo(model_source: str) -> str:
    """Download the safetensors / config / tokenizer files of HF repo ``model_source``; return the local path."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=model_source,
        allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"],
    )


def _reject_old_checkpoint_format(model_source: str) -> None:
    if not os.path.isdir(model_source):
        return
    path = os.path.join(model_source, "model.safetensors")
    if not os.path.isfile(path):
        return
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as f:
        if any("/" in key for key in f.keys()):
            raise ValueError(
                f"{path} holds ttml parameter names, the old GRPO checkpoint format, which is not loaded. "
                f"Pass a directory with {CHECKPOINT_FILE}, or a HuggingFace model ID or directory."
            )


def load_hf_state_dict(model_source: str) -> dict:
    """Return a HuggingFace float state-dict for ``model_source``."""
    from transformers import AutoModelForCausalLM

    path = model_source if os.path.isdir(model_source) else _download_hf_repo(model_source)
    hf_model, loading_info = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float32, trust_remote_code=True, output_loading_info=True
    )
    if loading_info["missing_keys"]:
        raise RuntimeError(
            f"{path} is missing {len(loading_info['missing_keys'])} weights: {loading_info['missing_keys']}"
        )
    state_dict = hf_model.state_dict()
    del hf_model
    return state_dict


# --------------------------------------------------------------
# Device + model construction
# --------------------------------------------------------------


def setup_ttml_model(
    transformer_config: TransformerConfig,
    device_config: DeviceConfig,
    model_source: str,
    num_command_queues: int = 1,
    *,
    precision: Optional[dict] = None,
    peft_config: Optional[LoraConfig] = None,
) -> Tuple[Any, Any]:
    """Open the device and build the ttml model and tokenizer.

    The model family comes from ``transformer_config.model_type`` (``"llama"`` or
    ``"qwen3"``). Both take the architecture from the HF config of ``model_source``;
    ``transformer_config`` sets ``max_sequence_length``, ``runner_type`` and, for
    Llama, ``dropout_prob``.

    ``precision``, the YAML's ``training_config.precision`` block as a dict, is
    applied with ``apply_precision`` once the parameters exist and before the
    weights or a trainer checkpoint load, so fp32 master weights get the loaded
    values unrounded; ``None`` means no block.

    When ``peft_config`` is provided, the loaded base model is wrapped with
    :class:`~ttml.modules.lora.LoraModel` after resolving HF projection names
    (e.g. ``k_proj``/``v_proj`` -> ``kv_proj`` for Qwen3) and freezing all base
    weights. ``precision`` is re-applied to the newly created trainable LoRA
    parameters so ``master_dtype`` covers the adapters as well.

    Returns:
        ``(model, tokenizer)``.
    """
    model_kind = transformer_config.model_type
    if model_kind not in _SUPPORTED_KINDS:
        raise ValueError(f"setup_ttml_model: model_type must be one of {_SUPPORTED_KINDS}, got {model_kind!r}")

    _reject_old_checkpoint_format(model_source)
    open_device(model_kind, device_config, num_command_queues)
    if model_kind == "llama":
        tt_model, tokenizer = _build_llama(transformer_config, device_config, model_source, precision)
    elif model_kind == "qwen38":
        tt_model, tokenizer = _build_qwen38(transformer_config, device_config, model_source, precision)
    else:
        tt_model, tokenizer = _build_qwen3(transformer_config, device_config, model_source, precision)

    if peft_config is not None:
        resolved_targets = resolve_lora_target_modules(model_kind, peft_config.target_modules)
        resolved_cfg = _dc_replace(peft_config, target_modules=resolved_targets)
        tt_model = LoraModel(tt_model, resolved_cfg)
        if precision is not None:
            apply_precision(tt_model, precision)

    return tt_model, tokenizer


def open_device(model_kind: str, device_config: DeviceConfig, num_command_queues: int = 1) -> Any:
    """Open the device and return the ``ttnn.MeshDevice``.

    Llama opens the ``AutoContext`` device directly; Qwen3 opens a named mesh
    so an ``"fsdp"`` axis exists. Tests may override this to reuse an
    already-open device.

    Llama leaves an already-set fabric config alone: in a 2-rank job both ranks
    pin it before opening devices, and setting it again on one rank deadlocks.
    """
    if device_config.enable_cp:
        raise NotImplementedError("Context parallelism is supported by examples/train/train.py only")
    if model_kind == "llama" and not getattr(device_config, "enable_fsdp", False):
        if device_config.total_devices() > 1 and ttnn.get_fabric_config() == ttnn.FabricConfig.DISABLED:
            ttml.core.distributed.enable_fabric(device_config.total_devices())
        autograd_ctx = ttml.autograd.AutoContext.get_instance()
        autograd_ctx.open_device(device_config.mesh_shape, device_config.device_ids, num_command_queues)
        return autograd_ctx.get_device()

    mesh = build_mesh(device_config)
    device_ids = tuple(device_config.device_ids) if device_config.device_ids else None
    ttml.open_device_mesh(mesh, device_ids, num_command_queues)
    return ttml.autograd.AutoContext.get_instance().get_device()


def _build_llama(
    tf_config: TransformerConfig, device_config: DeviceConfig, model_source: str, precision: Optional[dict]
) -> Tuple[Any, Any]:
    from transformers import AutoTokenizer

    autograd_ctx = ttml.autograd.AutoContext.get_instance()
    fsdp_enabled = resolve_batch_layout().fsdp_enabled

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    hf_path = model_source if os.path.isdir(model_source) else _download_hf_repo(model_source)
    llama_cfg = LlamaConfig.from_hf(
        hf_path,
        max_position_embeddings=tf_config.max_sequence_length,
        attention_dropout=tf_config.dropout_prob,
        mlp_dropout=tf_config.dropout_prob,
        runner_type=RunnerType.from_string(str(tf_config.runner_type)),
    )
    if len(tokenizer) > llama_cfg.vocab_size:
        raise ValueError(f"the tokenizer has {len(tokenizer)} tokens but the checkpoint embeds {llama_cfg.vocab_size}")

    if fsdp_enabled and bool(getattr(device_config, "lazy_parameter_init", False)):
        with ttml.lazy_init():
            tt_model = Llama(llama_cfg)
        _fully_shard(tt_model, getattr(device_config, "fsdp_replicate_params", []))
        ttml.materialize_module(tt_model)
    else:
        tt_model = Llama(llama_cfg)
        if fsdp_enabled:
            _fully_shard(tt_model, getattr(device_config, "fsdp_replicate_params", []))
    apply_precision(tt_model, precision)  # before the weights or a trainer checkpoint load

    if device_config.enable_ddp and not fsdp_enabled:
        # NOTE: TP is intentionally disabled here. cross_entropy_loss assumes full-vocab logits.
        autograd_ctx.initialize_parallelism_context(ttml.autograd.DistributedConfig(enable_ddp=True, enable_tp=False))

    checkpoint_path = os.path.join(model_source, CHECKPOINT_FILE)
    if os.path.isfile(checkpoint_path):
        logging.info("Loading ttml checkpoint: %s", checkpoint_path)
        load_checkpoint(checkpoint_path, model_params=tt_model.parameters())
    else:
        logging.info("Loading HuggingFace weights from: %s", hf_path)
        logging.info("%s", load_from_safetensors(tt_model, hf_path))

    return tt_model, tokenizer


def _build_qwen3(
    tf_config: TransformerConfig, device_config: DeviceConfig, model_source: str, precision: Optional[dict]
) -> Tuple[Any, Any]:
    from transformers import AutoConfig, AutoTokenizer

    fsdp_enabled = resolve_batch_layout().fsdp_enabled

    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)

    max_seq_len = int(getattr(tf_config, "max_sequence_length", 2048) or 2048)
    hf_config = AutoConfig.from_pretrained(model_source, trust_remote_code=True)
    runner_type = RunnerType.from_string(str(tf_config.runner_type))
    qwen_config = create_qwen3_config_from_hf(hf_config, max_seq_len, runner_type=runner_type)
    tie = bool(getattr(hf_config, "tie_word_embeddings", False))

    logging.info(
        "Building ttml Qwen3 model (hidden=%d, layers=%d)", qwen_config.hidden_size, qwen_config.num_hidden_layers
    )

    # One order for every build: shard, apply the precision block, load. Under FSDP the block then converts the shards,
    # so no device holds the whole model in fp32, and the weights or a trainer checkpoint load into the stored dtype.
    if fsdp_enabled and bool(device_config.lazy_parameter_init):
        with ttml.lazy_init():
            tt_model = Qwen3(qwen_config)
        _fully_shard(tt_model, device_config.fsdp_replicate_params)
        ttml.materialize_module(tt_model)
    else:
        tt_model = Qwen3(qwen_config)
        if fsdp_enabled:
            _fully_shard(tt_model, device_config.fsdp_replicate_params)
    apply_precision(tt_model, precision)
    _load_qwen3_weights(tt_model, model_source, qwen_config, tie, sharded=fsdp_enabled)

    return tt_model, tokenizer


def _load_qwen3_weights(tt_model: Any, model_source: str, qwen_config: Any, tie: bool, sharded: bool) -> None:
    checkpoint_path = os.path.join(model_source, CHECKPOINT_FILE)
    if os.path.isfile(checkpoint_path):
        load_checkpoint(checkpoint_path, model_params=tt_model.parameters())
        return
    hf_state_dict = load_hf_state_dict(model_source)
    load_weights_from_hf(tt_model, hf_state_dict, qwen_config, tie_word_embeddings=tie, sharded=sharded)


def _build_qwen38(
    tf_config: Any, device_config: DeviceConfig, model_source: str, precision: Optional[dict]
) -> Tuple[Any, Any]:
    """Build a Qwen3.8 hybrid Gated DeltaNet / Gated Attention model for GRPO."""
    from pathlib import Path
    from transformers import AutoTokenizer
    from ttml.models.qwen38 import Qwen38Config, Qwen38Transformer
    from ttml.models.qwen38.loading import load_from_safetensors as load_qwen38_from_safetensors

    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)

    explicit_cfg = getattr(tf_config, "qwen38_config", None)
    if explicit_cfg is not None:
        qwen38_cfg = explicit_cfg
    else:
        hf_path = Path(model_source if os.path.isdir(model_source) else _download_hf_repo(model_source))
        qwen38_cfg = Qwen38Config.from_hf_json(hf_path / "config.json")

    if getattr(tf_config, "recompute_layers", None) is not None:
        qwen38_cfg.recompute_layers = bool(tf_config.recompute_layers)
    if getattr(tf_config, "recompute_deltanet", None) is not None:
        qwen38_cfg.recompute_deltanet = bool(tf_config.recompute_deltanet)
    if getattr(tf_config, "delta_rule_impl", None) is not None:
        qwen38_cfg.delta_rule_impl = str(tf_config.delta_rule_impl)
    if getattr(tf_config, "conv_impl", None) is not None:
        qwen38_cfg.conv_impl = str(tf_config.conv_impl)
    if getattr(tf_config, "sequence_parallel", None) is not None:
        qwen38_cfg.sequence_parallel = bool(tf_config.sequence_parallel)
    qwen38_cfg.use_tp = bool(getattr(device_config, "enable_tp", False))

    logging.info(
        "Building ttml Qwen3.8 hybrid model (layers=%d, hidden=%d, delta_rule=%s, recompute_layers=%s)",
        qwen38_cfg.num_hidden_layers,
        qwen38_cfg.hidden_size,
        qwen38_cfg.delta_rule_impl,
        qwen38_cfg.recompute_layers,
    )
    tt_model = Qwen38Transformer(qwen38_cfg)
    apply_precision(tt_model, precision)

    load_weights = bool(getattr(tf_config, "load_pretrained_weights", True))
    if load_weights:
        hf_dir = Path(model_source if os.path.isdir(model_source) else _download_hf_repo(model_source))
        if list(hf_dir.glob("*.safetensors")):
            stats = load_qwen38_from_safetensors(tt_model, hf_dir, qwen38_cfg)
            logging.info("Loaded %d Qwen3.8 tensors from %s", stats.get("loaded", 0), hf_dir)
    return tt_model, tokenizer


def _fully_shard(tt_model: Any, replicate: list[str]) -> None:
    """Wrap each block, then the root, with FSDP; params matching ``replicate`` are not sharded."""
    for block in tt_model.blocks:
        ttml.fsdp.fully_shard(block, reshard_after_forward=True, replicate=replicate)
    ttml.fsdp.fully_shard(tt_model, reshard_after_forward=True, replicate=replicate)
    replicated = ttml.fsdp.replicated_parameters(tt_model)
    if replicated:
        logging.info("FSDP: %d parameter(s) kept replicated", len(replicated))
    unmatched = ttml.fsdp.unmatched_replicate_patterns(tt_model, replicate)
    if unmatched:
        logging.warning("fsdp_replicate_params: no parameter matches %s", unmatched)


# --------------------------------------------------------------
# Weight export
# --------------------------------------------------------------


def _effective_layer_weight(layer: Any, fallback: ttnn.Tensor) -> ttnn.Tensor:
    """Return ``W + scaling * (B @ A)`` for a LoRA-wrapped linear layer, else ``fallback``."""
    if hasattr(layer, "lora_A") and hasattr(layer, "lora_B") and hasattr(layer, "scaling"):
        return merge_lora_weight(layer)
    return fallback


def weights_ref_hf_dict(model) -> dict[str, ttnn.Tensor]:
    """HF-keyed on-device export of a ttml Llama or Qwen3 (optionally wrapped in ``LoraModel``) for
    tt-transformers' ``Transformer.update_weights(hf_state_dict, hf_rope=False)``.

    For a :class:`~ttml.modules.lora.LoraModel`, each adapted linear projection
    exports its merged effective weight ``W + scaling * (B @ A)`` on device
    without mutating the frozen base ``W`` (preserving exact ``disable_adapters()``
    base logprobs for KL regularization).
    """
    base = model.model if isinstance(model, LoraModel) else model
    if isinstance(base, Qwen3):
        return _qwen3_weights_ref_hf_dict(base)
    if type(base).__name__ == "Qwen38Transformer":
        return _qwen38_weights_ref_hf_dict(base)
    if isinstance(base, Llama):
        return _llama_weights_ref_hf_dict(base)
    raise TypeError(f"weights_ref_hf_dict supports ttml Llama, Qwen3, and Qwen38 models, got {type(model).__name__}")


def _qwen38_weights_ref_hf_dict(model: Any) -> dict[str, ttnn.Tensor]:
    """Export Qwen3.8 hybrid weights (merging any active LoRA adapters on device without mutating base W)."""
    out: dict[str, ttnn.Tensor] = {
        "model.embed_tokens.weight": model.embed_tokens.weight.tensor.get_value(),
        "model.norm.weight": model.norm.weight.tensor.get_value(),
        "lm_head.weight": model.lm_head.weight.tensor.get_value(),
    }
    for i, layer in enumerate(model.layers):
        p = f"model.layers.{i}"
        out[f"{p}.input_layernorm.weight"] = layer.input_layernorm.weight.tensor.get_value()
        out[f"{p}.post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight.tensor.get_value()
        if layer.is_full_attention:
            attn = layer.self_attn
            for leaf in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(attn, leaf)
                out[f"{p}.self_attn.{leaf}.weight"] = _effective_layer_weight(mod, mod.weight.tensor.get_value())
            out[f"{p}.self_attn.q_norm.weight"] = attn.q_norm.weight.tensor.get_value()
            out[f"{p}.self_attn.k_norm.weight"] = attn.k_norm.weight.tensor.get_value()
        else:
            gdn = layer.linear_attn
            for leaf in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
                mod = getattr(gdn, leaf)
                out[f"{p}.linear_attn.{leaf}.weight"] = _effective_layer_weight(mod, mod.weight.tensor.get_value())
            out[f"{p}.linear_attn.A_log"] = gdn.A_log.tensor.get_value()
            out[f"{p}.linear_attn.dt_bias"] = gdn.dt_bias.tensor.get_value()
            out[f"{p}.linear_attn.norm.weight"] = gdn.norm_weight.tensor.get_value()
        mlp = layer.mlp
        for leaf in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, leaf)
            out[f"{p}.mlp.{leaf}.weight"] = _effective_layer_weight(mod, mod.weight.tensor.get_value())
    return out


def push_weights(client: Any, model: Any, version: int) -> float:
    """Sends the policy weights through ``client`` as ``version``; returns the push time in seconds."""
    start = time.perf_counter()
    extract_fn = getattr(client, "extract_weights", None)
    hf_dict = extract_fn(model) if extract_fn is not None else weights_ref_hf_dict(model)
    try:
        client.send_weights(hf_dict, version=version)
    finally:
        del hf_dict
        gc.collect()
    return time.perf_counter() - start


def _llama_weights_ref_hf_dict(model) -> dict[str, ttnn.Tensor]:
    """Export this ttml Llama model's parameters as an HF-keyed dict of on-device
    ``ttnn.Tensor`` handles (supports both tied Llama-3.2-1B and untied Llama-3.1-8B).

    Q/K row order: ``ttml`` stores Meta-permuted rows, so downstream consumers use
    ``hf_rope=False``.
    """
    cfg = model.config
    tie = cfg.weight_tying == WeightTyingType.Enabled

    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    H = cfg.hidden_size
    head_dim = H // n_heads
    kv_dim = n_kv * head_dim
    intermediate = cfg.intermediate_size
    if intermediate is None:
        intermediate = compute_swiglu_intermediate_size(H)

    params = model.parameters()

    def get(name: str) -> ttnn.Tensor:
        if name not in params:
            raise RuntimeError(
                f"ttml parameter {name!r} not found; available keys (first 10): " f"{sorted(params.keys())[:10]}"
            )
        return params[name].get_value()

    def rows(weight: ttnn.Tensor, start: int, end: int) -> ttnn.Tensor:
        return ttnn.slice(weight, [0, 0, start, 0], [1, 1, end, H])

    out: dict[str, ttnn.Tensor] = {}

    fc = get("Llama/fc/weight")
    if tie:
        out["model.embed_tokens.weight"] = fc
        out["lm_head.weight"] = fc
    else:
        out["model.embed_tokens.weight"] = get("Llama/tok_emb/weight")
        out["lm_head.weight"] = fc
    out["model.norm.weight"] = get("Llama/ln_fc/gamma")

    for i in range(len(model.blocks)):
        block = model.blocks[i]
        p = f"Llama/blocks/{i}"

        out[f"model.layers.{i}.input_layernorm.weight"] = get(f"{p}/attention_norm/gamma")
        out[f"model.layers.{i}.post_attention_layernorm.weight"] = get(f"{p}/mlp_norm/gamma")

        qkv = _effective_layer_weight(block.attention.qkv_linear, get(f"{p}/attention/qkv_linear/weight"))
        qkv_shape = tuple(qkv.shape)
        assert qkv_shape == (1, 1, H + 2 * kv_dim, H), (
            f"qkv_linear shape mismatch at layer {i}: got {qkv_shape}, " f"expected (1, 1, {H + 2 * kv_dim}, {H})"
        )
        out[f"model.layers.{i}.self_attn.q_proj.weight"] = rows(qkv, 0, H)
        out[f"model.layers.{i}.self_attn.k_proj.weight"] = rows(qkv, H, H + kv_dim)
        out[f"model.layers.{i}.self_attn.v_proj.weight"] = rows(qkv, H + kv_dim, H + 2 * kv_dim)
        out[f"model.layers.{i}.self_attn.o_proj.weight"] = _effective_layer_weight(
            block.attention.out_linear, get(f"{p}/attention/out_linear/weight")
        )

        gate_up = _effective_layer_weight(block.mlp.w_gate_up, get(f"{p}/mlp/w_gate_up/weight"))
        gate_up_shape = tuple(gate_up.shape)
        assert gate_up_shape == (1, 1, 2 * intermediate, H), (
            f"w_gate_up shape mismatch at layer {i}: got {gate_up_shape}, " f"expected (1, 1, {2 * intermediate}, {H})"
        )
        out[f"model.layers.{i}.mlp.gate_proj.weight"] = rows(gate_up, 0, intermediate)
        out[f"model.layers.{i}.mlp.up_proj.weight"] = rows(gate_up, intermediate, 2 * intermediate)
        out[f"model.layers.{i}.mlp.down_proj.weight"] = _effective_layer_weight(block.mlp.w2, get(f"{p}/mlp/w2/weight"))

    return out


def _qwen3_weights_ref_hf_dict(qwen3_model: Any, tie_word_embeddings: Optional[bool] = None) -> dict[str, ttnn.Tensor]:
    """Export a ttml Qwen3 model's parameters as an HF-keyed dict of on-device
    ``ttnn.Tensor`` handles, shaped for tt-transformers'
    ``Transformer.update_weights(hf_state_dict, hf_rope=False)``.

    Row layouts (already matching between ttml and tt-transformers):

    - ``q_proj`` / ``k_proj``: interleaved ``[r0, i0, r1, i1, ...]`` per head
      -- ttml's ``unpermute_proj_rows`` produces the same output as
      tt-transformers' ``reverse_permute``.
    - ``q_norm`` / ``k_norm`` (Qwen3 QK-Norm gammas): interleaved on head_dim --
      ttml's ``unpermute_norm_weights`` matches tt-transformers'
      ``reverse_permute_1d``.

    Fused ``kv_proj`` (ttml, K rows then V rows) is split via two ``ttnn.slice``
    calls into HF's ``k_proj`` (rows ``[0, kv_dim)``) and ``v_proj`` (rows
    ``[kv_dim, 2*kv_dim)``). Those two slices are newly allocated (a copy of
    ``kv_proj``'s data on each call); every other exported handle is a live
    view into the ttml parameter store -- do not mutate ttml's parameters
    between this call and ``update_weights``.

    Tied embeddings (Qwen3-0.6B): ``model.embed_tokens.weight`` and
    ``lm_head.weight`` expose the same underlying ``fc/weight`` handle; the
    consumer ``ttnn.copy``s into a separate destination and never aliases.

    Single-device / replicated only: with DDP the params stay replicated on the
    mesh, which is fine; a TP shard mapper on the parameters is not.

    Args:
        qwen3_model: A ttml ``Qwen3`` instance (from ``ttml.models.qwen3``).
        tie_word_embeddings: Override for the tying flag. If ``None``, read
            from ``qwen3_model.config.weight_tying``.

    Returns:
        HF-keyed dict of live on-device ``ttnn.Tensor`` handles.
    """
    cfg = qwen3_model.config

    if tie_word_embeddings is None:
        tie = cfg.weight_tying == WeightTyingType.Enabled
    else:
        tie = bool(tie_word_embeddings)

    n_kv = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    kv_dim = n_kv * head_dim
    H = cfg.hidden_size

    params = qwen3_model.parameters()
    # ttml's ``load_weights_from_hf`` reads the root prefix the same way; keep parity.
    any_key = next(iter(params))
    root_prefix = any_key.split("/")[0]

    def get(name: str) -> ttnn.Tensor:
        if name not in params:
            raise RuntimeError(
                f"ttml parameter {name!r} not found; available keys (first 10): {sorted(params.keys())[:10]}"
            )
        return params[name].get_value()

    out: dict[str, ttnn.Tensor] = {}

    fc = get(f"{root_prefix}/fc/weight")
    if tie:
        out["model.embed_tokens.weight"] = fc
        out["lm_head.weight"] = fc
    else:
        out["model.embed_tokens.weight"] = get(f"{root_prefix}/tok_emb/weight")
        out["lm_head.weight"] = fc

    out["model.norm.weight"] = get(f"{root_prefix}/ln_fc/weight")

    for i in range(cfg.num_hidden_layers):
        block = qwen3_model.blocks[i]
        tp = f"{root_prefix}/blocks/{i}"
        hp = f"model.layers.{i}"

        out[f"{hp}.self_attn.q_proj.weight"] = _effective_layer_weight(
            block.self_attn.q_proj, get(f"{tp}/self_attn/q_proj/weight")
        )
        out[f"{hp}.self_attn.o_proj.weight"] = _effective_layer_weight(
            block.self_attn.o_proj, get(f"{tp}/self_attn/o_proj/weight")
        )
        out[f"{hp}.self_attn.q_norm.weight"] = get(f"{tp}/self_attn/q_norm/weight")
        out[f"{hp}.self_attn.k_norm.weight"] = get(f"{tp}/self_attn/k_norm/weight")

        kv = _effective_layer_weight(block.self_attn.kv_proj, get(f"{tp}/self_attn/kv_proj/weight"))
        kv_shape = tuple(kv.shape)
        assert kv_shape == (
            1,
            1,
            2 * kv_dim,
            H,
        ), f"kv_proj shape mismatch at layer {i}: got {kv_shape}, expected (1, 1, {2 * kv_dim}, {H})"
        out[f"{hp}.self_attn.k_proj.weight"] = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, kv_dim, H])
        out[f"{hp}.self_attn.v_proj.weight"] = ttnn.slice(kv, [0, 0, kv_dim, 0], [1, 1, 2 * kv_dim, H])

        out[f"{hp}.input_layernorm.weight"] = get(f"{tp}/input_layernorm/weight")
        out[f"{hp}.post_attention_layernorm.weight"] = get(f"{tp}/post_attention_layernorm/weight")

        out[f"{hp}.mlp.gate_proj.weight"] = _effective_layer_weight(
            block.mlp.gate_proj, get(f"{tp}/mlp/gate_proj/weight")
        )
        out[f"{hp}.mlp.up_proj.weight"] = _effective_layer_weight(block.mlp.up_proj, get(f"{tp}/mlp/up_proj/weight"))
        out[f"{hp}.mlp.down_proj.weight"] = _effective_layer_weight(
            block.mlp.down_proj, get(f"{tp}/mlp/down_proj/weight")
        )

    return out


def weights_hf_host_dict(model: Any) -> dict[str, torch.Tensor]:
    """Gather a ttml Llama model's parameters (single-device, DDP, or FSDP) to a host HF-keyed dict.

    Returns 2D/1D ``torch.bfloat16`` tensors in canonical HuggingFace shapes
    (unpadded to ``vocab_size`` / ``hidden_size`` / ``intermediate_size``), with
    Q/K projection rows in Meta-interleaved order (pass ``hf_rope=False`` to
    downstream packers).
    """
    if not isinstance(model, Llama):
        raise TypeError(f"weights_hf_host_dict currently supports ttml Llama models, got {type(model).__name__}")

    cfg = model.config
    tie = cfg.weight_tying == WeightTyingType.Enabled
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    H = int(cfg.hidden_size)
    head_dim = H // n_heads
    kv_dim = n_kv * head_dim
    intermediate = int(cfg.intermediate_size or compute_swiglu_intermediate_size(H))
    vocab_size = int(cfg.vocab_size)
    params = model.parameters()

    def _np_to_bf16_tensor(arr: np.ndarray) -> torch.Tensor:
        if arr.dtype.name == "bfloat16":
            return torch.from_numpy(np.ascontiguousarray(arr).view(np.uint16)).view(torch.bfloat16).clone()
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(torch.bfloat16)

    def gather_2d(name: str, rows: int, cols: int) -> torch.Tensor:
        if name not in params:
            raise RuntimeError(
                f"ttml parameter {name!r} not found; available keys (first 10): {sorted(params.keys())[:10]}"
            )
        p = params[name]
        arr = ttml.Sharding.from_tensor(p).gather(p)
        t = _np_to_bf16_tensor(arr)
        if t.ndim == 4:
            t = t[0, 0]
        return t[:rows, :cols].contiguous()

    def gather_1d(name: str, length: int) -> torch.Tensor:
        if name not in params:
            raise RuntimeError(
                f"ttml parameter {name!r} not found; available keys (first 10): {sorted(params.keys())[:10]}"
            )
        p = params[name]
        arr = ttml.Sharding.from_tensor(p).gather(p)
        return _np_to_bf16_tensor(arr).reshape(-1)[:length].contiguous()

    out: dict[str, torch.Tensor] = {}
    fc = gather_2d("Llama/fc/weight", vocab_size, H)
    if tie:
        out["model.embed_tokens.weight"] = fc
        out["lm_head.weight"] = fc
    else:
        out["model.embed_tokens.weight"] = gather_2d("Llama/tok_emb/weight", vocab_size, H)
        out["lm_head.weight"] = fc
    out["model.norm.weight"] = gather_1d("Llama/ln_fc/gamma", H)

    for i in range(len(model.blocks)):
        tp = f"Llama/blocks/{i}"
        hp = f"model.layers.{i}"
        out[f"{hp}.input_layernorm.weight"] = gather_1d(f"{tp}/attention_norm/gamma", H)
        out[f"{hp}.post_attention_layernorm.weight"] = gather_1d(f"{tp}/mlp_norm/gamma", H)

        qkv = gather_2d(f"{tp}/attention/qkv_linear/weight", H + 2 * kv_dim, H)
        out[f"{hp}.self_attn.q_proj.weight"] = qkv[:H, :].contiguous()
        out[f"{hp}.self_attn.k_proj.weight"] = qkv[H : H + kv_dim, :].contiguous()
        out[f"{hp}.self_attn.v_proj.weight"] = qkv[H + kv_dim : H + 2 * kv_dim, :].contiguous()
        out[f"{hp}.self_attn.o_proj.weight"] = gather_2d(f"{tp}/attention/out_linear/weight", H, H)

        gate_up = gather_2d(f"{tp}/mlp/w_gate_up/weight", 2 * intermediate, H)
        out[f"{hp}.mlp.gate_proj.weight"] = gate_up[:intermediate, :].contiguous()
        out[f"{hp}.mlp.up_proj.weight"] = gate_up[intermediate : 2 * intermediate, :].contiguous()
        out[f"{hp}.mlp.down_proj.weight"] = gather_2d(f"{tp}/mlp/w2/weight", H, intermediate)

    return out
