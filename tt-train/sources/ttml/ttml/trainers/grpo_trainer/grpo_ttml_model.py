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
from typing import Any, Callable, Iterator, Mapping, Optional, Tuple

import torch
import ttnn

import ttml
from ttml.checkpointing import _read_record0, load_checkpoint
from ttml.common.config import DeviceConfig, TransformerConfig
from ttml.common.utils import apply_precision, build_mesh
from ttml.models import RunnerType, WeightTyingType
from ttml.models.llama import Llama, LlamaConfig, compute_swiglu_intermediate_size, load_from_safetensors
from ttml.models.qwen3 import Qwen3, create_qwen3_config_from_hf
from ttml.models.qwen3.weights import load_weights_from_hf
from ttml.modules.linear import row_segments
from ttml.modules.lora import LoraConfig, LoraModel, merge_lora_weight

from .dcp_io import DCP_STATE_SUBDIR, is_dcp_checkpoint_dir, resolve_state_dir
from .distributed import resolve_batch_layout
from .peft_export import resolve_lora_targets

_SUPPORTED_KINDS = ("llama", "qwen3")

CHECKPOINT_FILE = "checkpoint.pkl"


# HF repos not published by the model's author, pinned to a commit: their tokenizers load with trust_remote_code=True,
# so an unpinned repo would run whatever code is pushed to it.
PINNED_REVISIONS = {
    "unsloth/Llama-3.2-1B-Instruct": "5a8abab4a5d6f164389b1079fb721cfab8d7126c",
}


def _download_hf_repo(model_source: str) -> str:
    """Download the safetensors / config / tokenizer files of HF repo ``model_source``; return the local path."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=model_source,
        revision=PINNED_REVISIONS.get(model_source),
        allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"],
    )


def resolve_model_source(model_source: str) -> str:
    """Return ``model_source`` if it is a local directory, else download the HF repo (at its pin, if any)."""
    return model_source if os.path.isdir(model_source) else _download_hf_repo(model_source)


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

    path = resolve_model_source(model_source)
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


def _is_lora_legacy_checkpoint(checkpoint_path: str) -> bool:
    """Return True if a legacy ``checkpoint.pkl`` file contains ``LoraModel/`` parameter keys."""
    if not os.path.isfile(checkpoint_path):
        return False
    try:
        with open(checkpoint_path, "rb") as f:
            manifest = _read_record0(f).get("manifest", {})
        model_keys = manifest.get("model", ())
        return any(str(k).startswith("LoraModel/") for k in model_keys)
    except Exception:
        return False


def setup_ttml_model(
    transformer_config: TransformerConfig,
    device_config: DeviceConfig,
    model_source: str,
    num_command_queues: int = 1,
    *,
    precision: Optional[dict] = None,
    peft_config: Optional[LoraConfig] = None,
    dcp_ranks: Optional[list[int]] = None,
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

    When ``peft_config`` is provided, the base model is built without promoting
    frozen base weights to ``master_dtype``, wrapped with
    :class:`~ttml.modules.lora.LoraModel` (resolving HF projection names via
    ``ttml.formats.peft.lora_targets`` so fused layers get per-projection
    :class:`~ttml.modules.LoraBlocks`), and ``precision`` is then applied once
    to the wrapped model so only trainable adapter parameters receive FP32
    master weights. If ``model_source`` is a legacy LoRA ``checkpoint.pkl``,
    weights are restored after ``LoraModel`` wrapping.

    Returns:
        ``(model, tokenizer)``.
    """
    model_kind = transformer_config.model_type
    if model_kind not in _SUPPORTED_KINDS:
        raise ValueError(f"setup_ttml_model: model_type must be one of {_SUPPORTED_KINDS}, got {model_kind!r}")

    _reject_old_checkpoint_format(model_source)
    open_device(model_kind, device_config, num_command_queues)

    checkpoint_path = os.path.join(model_source, CHECKPOINT_FILE)
    defer_lora_ckpt = peft_config is not None and _is_lora_legacy_checkpoint(checkpoint_path)
    defer_lora_dcp_state: Optional[str] = None
    base_model_source = model_source
    if peft_config is not None and not defer_lora_ckpt and is_dcp_checkpoint_dir(model_source):
        import ttml.distributed_checkpointing as dcp

        state_dir = str(resolve_state_dir(model_source))
        hdr = dcp.read_header(state_dir)
        if hdr.get("peft_enabled"):
            defer_lora_dcp_state = state_dir
            saved_base = hdr.get("model_source")
            if isinstance(saved_base, str) and saved_base.strip():
                base_model_source = saved_base

    # Under LoRA, base weights are frozen; omit master_dtype while building the base model so
    # frozen base parameters stay BF16, then apply full precision after LoraModel wrapping.
    base_precision = precision
    if peft_config is not None and isinstance(precision, dict) and "master_dtype" in precision:
        base_precision = {k: v for k, v in precision.items() if k != "master_dtype"} or None

    if model_kind == "llama":
        tt_model, tokenizer = _build_llama(
            transformer_config,
            device_config,
            base_model_source,
            base_precision,
            skip_weight_load=defer_lora_ckpt,
            dcp_ranks=dcp_ranks,
        )
    else:
        tt_model, tokenizer = _build_qwen3(
            transformer_config,
            device_config,
            base_model_source,
            base_precision,
            skip_weight_load=defer_lora_ckpt,
            dcp_ranks=dcp_ranks,
        )

    if peft_config is not None:
        resolved_targets, resolved_blocks = resolve_lora_targets(
            tt_model,
            peft_config.target_modules,
            existing_blocks=peft_config.target_blocks,
        )
        resolved_cfg = _dc_replace(
            peft_config,
            target_modules=resolved_targets,
            target_blocks=resolved_blocks,
        )
        tt_model = LoraModel(tt_model, resolved_cfg)
        if precision is not None:
            apply_precision(tt_model, precision)
        if defer_lora_ckpt:
            logging.info("Loading LoRA ttml checkpoint: %s", checkpoint_path)
            load_checkpoint(checkpoint_path, model_params=tt_model.parameters())
        elif defer_lora_dcp_state is not None:
            import ttml.distributed_checkpointing as dcp

            logging.info("Loading LoRA DCP checkpoint: %s", defer_lora_dcp_state)
            dcp_kw: dict[str, Any] = {"model": tt_model, "trainable_only": True}
            if dcp_ranks is not None:
                dcp_kw["ranks"] = dcp_ranks
            dcp.load(defer_lora_dcp_state, **dcp_kw)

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
    if model_kind == "llama":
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
    tf_config: TransformerConfig,
    device_config: DeviceConfig,
    model_source: str,
    precision: Optional[dict],
    *,
    skip_weight_load: bool = False,
    dcp_ranks: Optional[list[int]] = None,
) -> Tuple[Any, Any]:
    from transformers import AutoTokenizer

    autograd_ctx = ttml.autograd.AutoContext.get_instance()

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    hf_path = resolve_model_source(model_source)
    llama_cfg = LlamaConfig.from_hf(
        hf_path,
        max_position_embeddings=tf_config.max_sequence_length,
        attention_dropout=tf_config.dropout_prob,
        mlp_dropout=tf_config.dropout_prob,
        runner_type=RunnerType.from_string(str(tf_config.runner_type)),
    )
    if len(tokenizer) > llama_cfg.vocab_size:
        raise ValueError(f"the tokenizer has {len(tokenizer)} tokens but the checkpoint embeds {llama_cfg.vocab_size}")

    tt_model = Llama(llama_cfg)
    apply_precision(tt_model, precision)  # before the weights or a trainer checkpoint load

    if device_config.enable_ddp:
        # NOTE: TP is intentionally disabled here. cross_entropy_loss assumes full-vocab logits.
        autograd_ctx.initialize_parallelism_context(ttml.autograd.DistributedConfig(enable_ddp=True, enable_tp=False))

    if not skip_weight_load:
        checkpoint_path = os.path.join(model_source, CHECKPOINT_FILE)
        if os.path.isfile(checkpoint_path):
            logging.info("Loading ttml checkpoint: %s", checkpoint_path)
            load_checkpoint(checkpoint_path, model_params=tt_model.parameters())
        elif is_dcp_checkpoint_dir(model_source):
            import ttml.distributed_checkpointing as dcp

            state_dir = str(resolve_state_dir(model_source))
            logging.info("Loading ttml DCP checkpoint: %s", state_dir)
            dcp_kw: dict[str, Any] = {"model": tt_model}
            if dcp_ranks is not None:
                dcp_kw["ranks"] = dcp_ranks
            dcp.load(state_dir, **dcp_kw)
        else:
            from .remote_rollout.weight_bridge import TTML_RANK

            logging.info("Loading HuggingFace weights from: %s", hf_path)
            logging.info("%s", load_from_safetensors(tt_model, hf_path, ranks=[TTML_RANK]))

    return tt_model, tokenizer


def _build_qwen3(
    tf_config: TransformerConfig,
    device_config: DeviceConfig,
    model_source: str,
    precision: Optional[dict],
    *,
    skip_weight_load: bool = False,
    dcp_ranks: Optional[list[int]] = None,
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
    if not skip_weight_load:
        _load_qwen3_weights(tt_model, model_source, qwen_config, tie, sharded=fsdp_enabled, dcp_ranks=dcp_ranks)

    return tt_model, tokenizer


def _load_qwen3_weights(
    tt_model: Any,
    model_source: str,
    qwen_config: Any,
    tie: bool,
    sharded: bool,
    *,
    dcp_ranks: Optional[list[int]] = None,
) -> None:
    checkpoint_path = os.path.join(model_source, CHECKPOINT_FILE)
    if os.path.isfile(checkpoint_path):
        load_checkpoint(checkpoint_path, model_params=tt_model.parameters())
        return
    if is_dcp_checkpoint_dir(model_source):
        import ttml.distributed_checkpointing as dcp

        state_dir = str(resolve_state_dir(model_source))
        logging.info("Loading ttml DCP checkpoint: %s", state_dir)
        dcp_kw: dict[str, Any] = {"model": tt_model}
        if dcp_ranks is not None:
            dcp_kw["ranks"] = dcp_ranks
        dcp.load(state_dir, **dcp_kw)
        return
    hf_state_dict = load_hf_state_dict(model_source)
    load_weights_from_hf(tt_model, hf_state_dict, qwen_config, tie_word_embeddings=tie, sharded=sharded)


def _fully_shard(tt_model: Any, replicate: list[str]) -> None:
    """Wrap each block, untied LM head, then the root, with FSDP; params matching ``replicate`` are not sharded."""
    for block in tt_model.blocks:
        ttml.fsdp.fully_shard(block, reshard_after_forward=True, replicate=replicate)
    head = getattr(tt_model, "fc", None) or getattr(tt_model, "lm_head", None)
    if head is not None:
        tok_emb = getattr(tt_model, "tok_emb", None)
        is_tied = (
            tok_emb is not None
            and hasattr(head, "weight")
            and hasattr(tok_emb, "weight")
            and head.weight is tok_emb.weight
        )
        if not is_tied:
            ttml.fsdp.fully_shard(head, reshard_after_forward=True, replicate=replicate)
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


def _is_lora_layer(layer: Any) -> bool:
    return hasattr(layer, "lora_A") and hasattr(layer, "lora_B") and hasattr(layer, "scaling")


def _effective_layer_weight(layer: Any, fallback: ttnn.Tensor, *, merge_lora: bool = True) -> Tuple[ttnn.Tensor, bool]:
    """Return ``(effective_weight, is_newly_allocated)`` for a linear layer.

    When ``merge_lora=True`` and ``layer`` is LoRA-wrapped, computes
    ``W + scaling * (B @ A)`` on device without mutating ``layer.weight``.
    """
    if merge_lora and _is_lora_layer(layer):
        return merge_lora_weight(layer), True
    return fallback, False


class _StreamingHFWeights(Mapping[str, ttnn.Tensor]):
    """Lazy ``Mapping[str, ttnn.Tensor]`` that merges LoRA projections one group at a time.

    Prevents holding all layers' newly allocated merged ``(O, I)`` tensors live
    simultaneously during weight sync (keeping peak extra DRAM to a single layer
    instead of ~1× full model size across all layers).
    """

    def __init__(self, groups: list[Tuple[Tuple[str, ...], Callable[[], dict[str, ttnn.Tensor]]]]) -> None:
        self._keys: list[str] = []
        self._key_to_group: dict[str, int] = {}
        self._groups = groups
        for idx, (keys, _loader) in enumerate(groups):
            for k in keys:
                self._keys.append(k)
                self._key_to_group[k] = idx
        self._active_group: Optional[int] = None
        self._active_tensors: dict[str, ttnn.Tensor] = {}

    def __getitem__(self, key: str) -> ttnn.Tensor:
        group_idx = self._key_to_group[key]
        if self._active_group != group_idx:
            # Release previous group's ephemeral merged/sliced tensors via ref-drop
            # (safe with async command-queue copies since TT-Metal tensor destructors
            # respect in-flight CQ liveness).
            self._active_tensors.clear()
            self._active_group = group_idx
            self._active_tensors = self._groups[group_idx][1]()
        return self._active_tensors[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def close(self) -> None:
        self._active_tensors.clear()
        self._active_group = None


def weights_ref_hf_dict(model, *, merge_lora: bool = True) -> dict[str, ttnn.Tensor]:
    """HF-keyed on-device export of a ttml Llama or Qwen3 (optionally wrapped in ``LoraModel``) for
    tt-transformers' ``Transformer.update_weights(hf_state_dict, hf_rope=False)``.

    Pass ``merge_lora=False`` when only tensor metadata (keys/shapes/dtypes/layouts)
    is needed (e.g. startup manifest/pad extraction), avoiding any LoRA merge DRAM
    allocations.
    """
    base = model.model if isinstance(model, LoraModel) else model
    if isinstance(base, Qwen3):
        return _qwen3_weights_ref_hf_dict(base, merge_lora=merge_lora)
    if isinstance(base, Llama):
        return _llama_weights_ref_hf_dict(base, merge_lora=merge_lora)
    raise TypeError(f"weights_ref_hf_dict supports ttml Llama and Qwen3 models, got {type(model).__name__}")


def weights_ref_hf_view(model) -> Mapping[str, ttnn.Tensor]:
    """Return a streaming ``Mapping[str, ttnn.Tensor]`` for ``LoraModel`` (or plain dict for dense models).

    Streams LoRA merges one projection/fused-layer group at a time so weight sync
    never allocates merged buffers for all layers simultaneously.
    """
    if not isinstance(model, LoraModel):
        return weights_ref_hf_dict(model)
    base = model.model
    if isinstance(base, Qwen3):
        return _qwen3_weights_ref_hf_stream(base)
    if isinstance(base, Llama):
        return _llama_weights_ref_hf_stream(base)
    raise TypeError(f"weights_ref_hf_view supports ttml Llama and Qwen3 models, got {type(model).__name__}")


def push_weights(client: Any, model: Any, version: int) -> float:
    """Sends the policy weights through ``client`` as ``version``; returns the push time in seconds.

    When ``client`` supports runtime adapter reload (``uses_adapter_reload``),
    delegates directly to ``client.send_model_weights(model, version=version)``
    so only the PEFT LoRA adapter is exported and reloaded without merging base
    weights.
    """
    start = time.perf_counter()
    if getattr(client, "uses_adapter_reload", False):
        client.send_model_weights(model, version=version)
        return time.perf_counter() - start
    hf_weights = weights_ref_hf_view(model)
    try:
        client.send_weights(hf_weights, version=version)
    finally:
        if isinstance(hf_weights, _StreamingHFWeights):
            hf_weights.close()
        del hf_weights
        gc.collect()
    return time.perf_counter() - start


def _llama_weights_ref_hf_dict(model, *, merge_lora: bool = True) -> dict[str, ttnn.Tensor]:
    """Export this ttml model's parameters as an HF-keyed dict of on-device
    ``ttnn.Tensor`` handles, shaped for tt-transformers'
    ``Transformer.update_weights(hf_state_dict, hf_rope=False)`` (HF
    safetensors dot-keys; HF shapes wrapped in two leading unit dims;
    bf16, TILE, DRAM-interleaved, replicated).

    Q/K row order: both ttml and TTT store Meta-permuted rows for
    Llama-3.2-1B, so the consumer uses ``hf_rope=False`` (no permutation).

    Tied embeddings: with ``weight_tying=Enabled``, ``embed_tokens`` and
    ``lm_head`` point at the same handle; safe because the consumer
    ``ttnn.copy``s into a separate destination and never aliases the source.

    Norms, o_proj and down_proj are live handles into ttml's parameter
    store; do not mutate ttml's parameters between this call and
    ``update_weights``. The fused projections are the exception: ttml
    stores Q, K and V as one ``qkv_linear/weight`` and gate/up as one
    ``w_gate_up/weight``, in the row order each layer declares
    (``fused_segments``, whose names are the HF projections' prefixes), so
    q/k/v_proj and gate/up_proj are ``ttnn.slice`` copies (newly allocated,
    ~1.2 GB in total for Llama-3.2-1B-Instruct; freed with the dict).

    Single-device assumption: parameters must be replicated across the mesh
    (no DDP/TP shard mapper). The grpo single-device config satisfies this;
    DDP/TP would need a host-side per-parameter concat first, and under TP
    the fused weights are per-rank interleaved, which plain row slices do
    not undo. The shape checks below reject a TP-sharded model.
    """
    cfg = model.config
    assert cfg.weight_tying == WeightTyingType.Enabled, (
        "weights_ref_hf_dict requires weight_tying=Enabled (Llama-3.2-1B/-Instruct "
        f"tie embed_tokens and lm_head). Got weight_tying={cfg.weight_tying!r}."
    )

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

    def split_fused(weight: ttnn.Tensor, layer, hf_prefix: str) -> None:
        """Slice a fused weight into the projections its layer declares, in the declared row order: segment ``q``
        becomes ``<hf_prefix>.q_proj.weight``."""
        segments = row_segments(layer.weight)
        rows_total = int(weight.shape[2])
        if segments is None or sum(size for _, size in segments) != rows_total:
            raise RuntimeError(
                f"{hf_prefix}: the fused row segments {segments} do not cut the weight's {rows_total} rows"
            )
        start = 0
        for name, size in segments:
            out[f"{hf_prefix}.{name}_proj.weight"] = rows(weight, start, start + size)
            start += size

    # Tied: same handle exposed under both HF keys.
    fc = get("Llama/fc/weight")
    out["model.embed_tokens.weight"] = fc
    out["lm_head.weight"] = fc
    out["model.norm.weight"] = get("Llama/ln_fc/gamma")

    for i in range(len(model.blocks)):
        block = model.blocks[i]
        p = f"Llama/blocks/{i}"

        out[f"model.layers.{i}.input_layernorm.weight"] = get(f"{p}/attention_norm/gamma")
        out[f"model.layers.{i}.post_attention_layernorm.weight"] = get(f"{p}/mlp_norm/gamma")

        qkv, qkv_owned = _effective_layer_weight(
            block.attention.qkv_linear, get(f"{p}/attention/qkv_linear/weight"), merge_lora=merge_lora
        )
        try:
            qkv_shape = tuple(qkv.shape)
            assert qkv_shape == (1, 1, H + 2 * kv_dim, H), (
                f"qkv_linear shape mismatch at layer {i}: got {qkv_shape}, " f"expected (1, 1, {H + 2 * kv_dim}, {H})"
            )
            split_fused(qkv, block.attention.qkv_linear, f"model.layers.{i}.self_attn")
        finally:
            if qkv_owned:
                ttnn.deallocate(qkv)

        out[f"model.layers.{i}.self_attn.o_proj.weight"], _ = _effective_layer_weight(
            block.attention.out_linear, get(f"{p}/attention/out_linear/weight"), merge_lora=merge_lora
        )

        gate_up, gate_up_owned = _effective_layer_weight(
            block.mlp.w_gate_up, get(f"{p}/mlp/w_gate_up/weight"), merge_lora=merge_lora
        )
        try:
            gate_up_shape = tuple(gate_up.shape)
            assert gate_up_shape == (1, 1, 2 * intermediate, H), (
                f"w_gate_up shape mismatch at layer {i}: got {gate_up_shape}, "
                f"expected (1, 1, {2 * intermediate}, {H})"
            )
            split_fused(gate_up, block.mlp.w_gate_up, f"model.layers.{i}.mlp")
        finally:
            if gate_up_owned:
                ttnn.deallocate(gate_up)

        out[f"model.layers.{i}.mlp.down_proj.weight"], _ = _effective_layer_weight(
            block.mlp.w2, get(f"{p}/mlp/w2/weight"), merge_lora=merge_lora
        )

    return out


def _llama_weights_ref_hf_stream(model) -> _StreamingHFWeights:
    cfg = model.config
    assert cfg.weight_tying == WeightTyingType.Enabled, (
        "weights_ref_hf_view requires weight_tying=Enabled. " f"Got weight_tying={cfg.weight_tying!r}."
    )
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    H = cfg.hidden_size
    head_dim = H // n_heads
    kv_dim = n_kv * head_dim
    intermediate = cfg.intermediate_size or compute_swiglu_intermediate_size(H)
    params = model.parameters()

    def get(name: str) -> ttnn.Tensor:
        if name not in params:
            raise RuntimeError(
                f"ttml parameter {name!r} not found; available keys (first 10): {sorted(params.keys())[:10]}"
            )
        return params[name].get_value()

    groups: list[Tuple[Tuple[str, ...], Callable[[], dict[str, ttnn.Tensor]]]] = []

    def _add_direct(key: str, param_name: str, layer: Any = None) -> None:
        if layer is not None and _is_lora_layer(layer):
            groups.append(((key,), lambda _k=key, _l=layer: {_k: merge_lora_weight(_l)}))
        else:
            groups.append(((key,), lambda _k=key, _p=param_name: {_k: get(_p)}))

    _add_direct("model.embed_tokens.weight", "Llama/fc/weight")
    _add_direct("lm_head.weight", "Llama/fc/weight")
    _add_direct("model.norm.weight", "Llama/ln_fc/gamma")

    for i in range(len(model.blocks)):
        block = model.blocks[i]
        p = f"Llama/blocks/{i}"
        _add_direct(f"model.layers.{i}.input_layernorm.weight", f"{p}/attention_norm/gamma")
        _add_direct(f"model.layers.{i}.post_attention_layernorm.weight", f"{p}/mlp_norm/gamma")

        qkv_segments = row_segments(block.attention.qkv_linear.weight)
        assert qkv_segments is not None, f"qkv_linear missing fused_segments at layer {i}"
        qkv_keys = tuple(f"model.layers.{i}.self_attn.{name}_proj.weight" for name, _ in qkv_segments)

        def _load_qkv(
            _layer=block.attention.qkv_linear,
            _p=f"{p}/attention/qkv_linear/weight",
            _segs=qkv_segments,
            _pref=f"model.layers.{i}.self_attn",
            _idx=i,
        ) -> dict[str, ttnn.Tensor]:
            qkv, owned = _effective_layer_weight(_layer, get(_p), merge_lora=True)
            try:
                assert tuple(qkv.shape) == (1, 1, H + 2 * kv_dim, H), (
                    f"qkv_linear shape mismatch at layer {_idx}: got {tuple(qkv.shape)}, "
                    f"expected (1, 1, {H + 2 * kv_dim}, {H})"
                )
                res: dict[str, ttnn.Tensor] = {}
                start = 0
                for name, size in _segs:
                    res[f"{_pref}.{name}_proj.weight"] = ttnn.slice(qkv, [0, 0, start, 0], [1, 1, start + size, H])
                    start += size
                return res
            finally:
                if owned:
                    ttnn.deallocate(qkv)

        groups.append((qkv_keys, _load_qkv))
        _add_direct(
            f"model.layers.{i}.self_attn.o_proj.weight", f"{p}/attention/out_linear/weight", block.attention.out_linear
        )

        gu_segments = row_segments(block.mlp.w_gate_up.weight)
        assert gu_segments is not None, f"w_gate_up missing fused_segments at layer {i}"
        gu_keys = tuple(f"model.layers.{i}.mlp.{name}_proj.weight" for name, _ in gu_segments)

        def _load_gu(
            _layer=block.mlp.w_gate_up,
            _p=f"{p}/mlp/w_gate_up/weight",
            _segs=gu_segments,
            _pref=f"model.layers.{i}.mlp",
            _idx=i,
        ) -> dict[str, ttnn.Tensor]:
            gu, owned = _effective_layer_weight(_layer, get(_p), merge_lora=True)
            try:
                assert tuple(gu.shape) == (1, 1, 2 * intermediate, H), (
                    f"w_gate_up shape mismatch at layer {_idx}: got {tuple(gu.shape)}, "
                    f"expected (1, 1, {2 * intermediate}, {H})"
                )
                res: dict[str, ttnn.Tensor] = {}
                start = 0
                for name, size in _segs:
                    res[f"{_pref}.{name}_proj.weight"] = ttnn.slice(gu, [0, 0, start, 0], [1, 1, start + size, H])
                    start += size
                return res
            finally:
                if owned:
                    ttnn.deallocate(gu)

        groups.append((gu_keys, _load_gu))
        _add_direct(f"model.layers.{i}.mlp.down_proj.weight", f"{p}/mlp/w2/weight", block.mlp.w2)

    return _StreamingHFWeights(groups)


def _qwen3_weights_ref_hf_dict(
    qwen3_model: Any, tie_word_embeddings: Optional[bool] = None, *, merge_lora: bool = True
) -> dict[str, ttnn.Tensor]:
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
        merge_lora: When ``True`` (default), merge LoRA adapters on adapted projections.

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

        out[f"{hp}.self_attn.q_proj.weight"], _ = _effective_layer_weight(
            block.self_attn.q_proj, get(f"{tp}/self_attn/q_proj/weight"), merge_lora=merge_lora
        )
        out[f"{hp}.self_attn.o_proj.weight"], _ = _effective_layer_weight(
            block.self_attn.o_proj, get(f"{tp}/self_attn/o_proj/weight"), merge_lora=merge_lora
        )
        out[f"{hp}.self_attn.q_norm.weight"] = get(f"{tp}/self_attn/q_norm/weight")
        out[f"{hp}.self_attn.k_norm.weight"] = get(f"{tp}/self_attn/k_norm/weight")

        kv, kv_owned = _effective_layer_weight(
            block.self_attn.kv_proj, get(f"{tp}/self_attn/kv_proj/weight"), merge_lora=merge_lora
        )
        try:
            kv_shape = tuple(kv.shape)
            assert kv_shape == (
                1,
                1,
                2 * kv_dim,
                H,
            ), f"kv_proj shape mismatch at layer {i}: got {kv_shape}, expected (1, 1, {2 * kv_dim}, {H})"
            out[f"{hp}.self_attn.k_proj.weight"] = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, kv_dim, H])
            out[f"{hp}.self_attn.v_proj.weight"] = ttnn.slice(kv, [0, 0, kv_dim, 0], [1, 1, 2 * kv_dim, H])
        finally:
            if kv_owned:
                ttnn.deallocate(kv)

        out[f"{hp}.input_layernorm.weight"] = get(f"{tp}/input_layernorm/weight")
        out[f"{hp}.post_attention_layernorm.weight"] = get(f"{tp}/post_attention_layernorm/weight")

        out[f"{hp}.mlp.gate_proj.weight"], _ = _effective_layer_weight(
            block.mlp.gate_proj, get(f"{tp}/mlp/gate_proj/weight"), merge_lora=merge_lora
        )
        out[f"{hp}.mlp.up_proj.weight"], _ = _effective_layer_weight(
            block.mlp.up_proj, get(f"{tp}/mlp/up_proj/weight"), merge_lora=merge_lora
        )
        out[f"{hp}.mlp.down_proj.weight"], _ = _effective_layer_weight(
            block.mlp.down_proj, get(f"{tp}/mlp/down_proj/weight"), merge_lora=merge_lora
        )

    return out


def _qwen3_weights_ref_hf_stream(qwen3_model: Any, tie_word_embeddings: Optional[bool] = None) -> _StreamingHFWeights:
    cfg = qwen3_model.config
    tie = cfg.weight_tying == WeightTyingType.Enabled if tie_word_embeddings is None else bool(tie_word_embeddings)
    n_kv = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    kv_dim = n_kv * head_dim
    H = cfg.hidden_size
    params = qwen3_model.parameters()
    root_prefix = next(iter(params)).split("/")[0]

    def get(name: str) -> ttnn.Tensor:
        if name not in params:
            raise RuntimeError(
                f"ttml parameter {name!r} not found; available keys (first 10): {sorted(params.keys())[:10]}"
            )
        return params[name].get_value()

    groups: list[Tuple[Tuple[str, ...], Callable[[], dict[str, ttnn.Tensor]]]] = []

    def _add_direct(key: str, param_name: str, layer: Any = None) -> None:
        if layer is not None and _is_lora_layer(layer):
            groups.append(((key,), lambda _k=key, _l=layer: {_k: merge_lora_weight(_l)}))
        else:
            groups.append(((key,), lambda _k=key, _p=param_name: {_k: get(_p)}))

    if tie:
        _add_direct("model.embed_tokens.weight", f"{root_prefix}/fc/weight")
        _add_direct("lm_head.weight", f"{root_prefix}/fc/weight")
    else:
        _add_direct("model.embed_tokens.weight", f"{root_prefix}/tok_emb/weight")
        _add_direct("lm_head.weight", f"{root_prefix}/fc/weight")
    _add_direct("model.norm.weight", f"{root_prefix}/ln_fc/weight")

    for i in range(cfg.num_hidden_layers):
        block = qwen3_model.blocks[i]
        tp = f"{root_prefix}/blocks/{i}"
        hp = f"model.layers.{i}"

        _add_direct(f"{hp}.self_attn.q_proj.weight", f"{tp}/self_attn/q_proj/weight", block.self_attn.q_proj)
        _add_direct(f"{hp}.self_attn.o_proj.weight", f"{tp}/self_attn/o_proj/weight", block.self_attn.o_proj)
        _add_direct(f"{hp}.self_attn.q_norm.weight", f"{tp}/self_attn/q_norm/weight")
        _add_direct(f"{hp}.self_attn.k_norm.weight", f"{tp}/self_attn/k_norm/weight")

        kv_keys = (f"{hp}.self_attn.k_proj.weight", f"{hp}.self_attn.v_proj.weight")

        def _load_kv(
            _layer=block.self_attn.kv_proj,
            _p=f"{tp}/self_attn/kv_proj/weight",
            _hp=hp,
            _idx=i,
        ) -> dict[str, ttnn.Tensor]:
            kv, owned = _effective_layer_weight(_layer, get(_p), merge_lora=True)
            try:
                assert tuple(kv.shape) == (
                    1,
                    1,
                    2 * kv_dim,
                    H,
                ), f"kv_proj shape mismatch at layer {_idx}: got {tuple(kv.shape)}, expected (1, 1, {2 * kv_dim}, {H})"
                return {
                    f"{_hp}.self_attn.k_proj.weight": ttnn.slice(kv, [0, 0, 0, 0], [1, 1, kv_dim, H]),
                    f"{_hp}.self_attn.v_proj.weight": ttnn.slice(kv, [0, 0, kv_dim, 0], [1, 1, 2 * kv_dim, H]),
                }
            finally:
                if owned:
                    ttnn.deallocate(kv)

        groups.append((kv_keys, _load_kv))
        _add_direct(f"{hp}.input_layernorm.weight", f"{tp}/input_layernorm/weight")
        _add_direct(f"{hp}.post_attention_layernorm.weight", f"{tp}/post_attention_layernorm/weight")
        _add_direct(f"{hp}.mlp.gate_proj.weight", f"{tp}/mlp/gate_proj/weight", block.mlp.gate_proj)
        _add_direct(f"{hp}.mlp.up_proj.weight", f"{tp}/mlp/up_proj/weight", block.mlp.up_proj)
        _add_direct(f"{hp}.mlp.down_proj.weight", f"{tp}/mlp/down_proj/weight", block.mlp.down_proj)

    return _StreamingHFWeights(groups)
