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

import dataclasses
import gc
import logging
import os
import time
from typing import Any, Optional, Tuple

import torch
import ttnn

import ttml
from ttml.checkpointing import load_checkpoint
from ttml.common.config import DeviceConfig, TransformerConfig
from ttml.common.utils import apply_precision, build_mesh
from ttml.models import EmbeddingPlacement, RunnerType, WeightTyingType
from ttml.models.llama import Llama, LlamaConfig, compute_swiglu_intermediate_size, load_from_safetensors
from ttml.models.qwen3 import Qwen3, create_qwen3_config_from_hf
from ttml.models.qwen3.weights import load_weights_from_hf
from ttml.parallel import TPStrategy

from .distributed import resolve_batch_layout

_SUPPORTED_KINDS = ("llama", "qwen3")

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

    Returns:
        ``(model, tokenizer)``.
    """
    model_kind = transformer_config.model_type
    if model_kind not in _SUPPORTED_KINDS:
        raise ValueError(f"setup_ttml_model: model_type must be one of {_SUPPORTED_KINDS}, got {model_kind!r}")

    _reject_old_checkpoint_format(model_source)
    open_device(model_kind, device_config, num_command_queues)
    if model_kind == "llama":
        return _build_llama(transformer_config, device_config, model_source, precision)
    return _build_qwen3(transformer_config, device_config, model_source, precision)


def open_device(model_kind: str, device_config: DeviceConfig, num_command_queues: int = 1) -> Any:
    """Open the device and return the ``ttnn.MeshDevice``.

    Llama without TP opens the ``AutoContext`` device directly; Qwen3 and TP
    Llama open a named mesh so an ``"fsdp"`` or ``"tp"`` axis exists. Tests may
    override this to reuse an already-open device.

    Both leave an already-set fabric config alone: in a 2-rank job both ranks
    pin it before opening devices, and setting it again on one rank deadlocks.
    """
    if model_kind == "llama" and not device_config.enable_tp:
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
    if device_config.enable_tp:
        llama_cfg = _tp_llama_config(llama_cfg, device_config)

    tt_model = Llama(llama_cfg)
    apply_precision(tt_model, precision)  # before the weights or a trainer checkpoint load

    if device_config.enable_ddp:
        autograd_ctx.initialize_parallelism_context(ttml.autograd.DistributedConfig(enable_ddp=True, enable_tp=False))

    checkpoint_path = os.path.join(model_source, CHECKPOINT_FILE)
    if os.path.isfile(checkpoint_path):
        logging.info("Loading ttml checkpoint: %s", checkpoint_path)
        load_checkpoint(checkpoint_path, model_params=tt_model.parameters())
    else:
        logging.info("Loading HuggingFace weights from: %s", hf_path)
        logging.info("%s", load_from_safetensors(tt_model, hf_path))

    return tt_model, tokenizer


def _tp_llama_config(llama_cfg: LlamaConfig, device_config: DeviceConfig) -> LlamaConfig:
    """``llama_cfg`` split over the ``"tp"`` mesh axis, with a vocab-parallel embedding when tied."""
    if device_config.enable_ddp:
        raise ValueError("setup_ttml_model: TP together with DDP is not supported")
    tp = ttml.mesh().axis_size("tp")
    if llama_cfg.vocab_size % (ttnn.TILE_SIZE * tp) != 0:
        raise ValueError(
            f"setup_ttml_model: TP needs a vocab that is a multiple of {ttnn.TILE_SIZE * tp}, "
            f"got {llama_cfg.vocab_size}; a padded vocab would change the exported weight shapes"
        )
    placement = llama_cfg.embedding_placement
    if llama_cfg.weight_tying == WeightTyingType.Enabled:
        placement = EmbeddingPlacement.VocabParallel
    return dataclasses.replace(llama_cfg, tp_strategy=TPStrategy.TENSOR, embedding_placement=placement)


def _build_qwen3(
    tf_config: TransformerConfig, device_config: DeviceConfig, model_source: str, precision: Optional[dict]
) -> Tuple[Any, Any]:
    from transformers import AutoConfig, AutoTokenizer

    if device_config.enable_tp:
        raise ValueError("setup_ttml_model: TP is supported for Llama only")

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


def weights_ref_hf_dict(model) -> dict[str, ttnn.Tensor]:
    """Export ``model``'s weights as HF-keyed tensors on the training mesh, for
    tt-transformers' ``Transformer.update_weights(hf_state_dict, hf_rope=False)``
    and the weight bridges. The format (tt-train/docs/WEIGHT_TRANSFER.md §3):

    - Keys: the model's HF safetensors keys (``3 + 9 * num_hidden_layers`` for Llama).
    - Values: one ``ttnn.Tensor`` per key on the training mesh, the mesh that
      ``device_config.mesh_shape`` opens: ``[1, 1]``, ``[1, N]`` with DDP, ``[1, tp]``
      with TP. A value has one buffer on each device of that mesh. bf16, TILE,
      DRAM-interleaved, 4D: the HF shape after two leading 1s.
    - ``value.shape`` is the shape of one device's buffer, not of the whole tensor.
      Each value is either replicated or sharded, as ``value.tensor_topology()`` says:
      - Replicated: every device holds the whole tensor, so ``value.shape`` is the HF
        shape. On one device and with DDP every value is replicated; with TP only the
        norms are.
      - Sharded (TP only): device ``(0, d)`` holds the ``d``-th of ``tp`` equal chunks of
        the tensor along one dim, so ``value.shape`` is the HF shape with that dim
        divided by ``tp``; the label is ``[Replicate, Shard(dim)]``. q/k/v_proj,
        gate/up_proj, lm_head and embed_tokens are sharded on dim 2, the rows of the HF
        ``(out, in)`` matrix (output features; the vocab for lm_head and embed_tokens).
        o_proj and down_proj are sharded on dim 3, the columns (input features).
        Joining the buffers along that dim in device order gives the HF tensor.

    The rollout side must run with the same TP degree: the bridges and
    ``update_weights`` place each device's chunk on the device with the same
    coordinate and never re-split a weight. Qwen3 values are always
    replicated: GRPO refuses Qwen3 with TP.
    """
    if isinstance(model, Qwen3):
        return _qwen3_weights_ref_hf_dict(model)
    if isinstance(model, Llama):
        return _llama_weights_ref_hf_dict(model)
    raise TypeError(f"weights_ref_hf_dict supports ttml Llama and Qwen3 models, got {type(model).__name__}")


def push_weights(client: Any, model: Any, version: int) -> float:
    """Sends the policy weights through ``client`` as ``version``; returns the push time in seconds."""
    start = time.perf_counter()
    hf_dict = weights_ref_hf_dict(model)
    try:
        client.send_weights(hf_dict, version=version)
    finally:
        del hf_dict
        gc.collect()
    return time.perf_counter() - start


def _llama_weights_ref_hf_dict(model) -> dict[str, ttnn.Tensor]:
    """The Llama case of ``weights_ref_hf_dict``, which describes the format.

    Q/K row order: both ttml and TTT store Meta-permuted rows for
    Llama-3.2-1B, so the consumer uses ``hf_rope=False`` (no permutation).

    Tied embeddings: with ``weight_tying=Enabled``, ``embed_tokens`` and
    ``lm_head`` point at the same handle; safe because the consumer
    ``ttnn.copy``s into a separate destination and never aliases the source.

    Norms, o_proj and down_proj are live handles into ttml's parameter
    store; do not mutate ttml's parameters between this call and
    ``update_weights``. The fused projections are the exception: ttml
    stores Q, K and V as one ``qkv_linear/weight`` (rows Q, then K, then V)
    and gate/up as one ``w_gate_up/weight`` (rows gate, then up), so
    q/k/v_proj and gate/up_proj are ``ttnn.slice`` copies (newly allocated,
    ~1.2 GB per device for Llama-3.2-1B-Instruct without TP, 1 / tp of that
    with TP; freed with the dict).

    Fused projections under TP: on each device, ``qkv_linear/weight`` holds
    that device's rows in the order Q, K, V, and ``w_gate_up/weight`` its
    rows in the order gate, up: all rows without TP, ``[Q_d; K_d; V_d]`` and
    ``[gate_d; up_d]`` on device d with TP. So the slices cut each device's
    buffer at per-device sizes (``n_heads * head_dim / tp`` rows for Q), which
    gives chunk d of each HF tensor on device d. The shape checks below use
    the same per-device sizes.

    Tied embeddings under TP: ``fc`` is vocab-parallel, so lm_head and
    embed_tokens are the same sharded handle; the model build refuses a vocab
    that is not a multiple of ``32 * tp``, so the chunks are not padded.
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
    tp = ttml.mesh().axis_size("tp") if cfg.tp_strategy.tensor_parallel else 1
    q_rows, kv_rows, mlp_rows = H // tp, kv_dim // tp, intermediate // tp

    params = model.parameters()

    def get(name: str) -> ttnn.Tensor:
        if name not in params:
            raise RuntimeError(
                f"ttml parameter {name!r} not found; available keys (first 10): " f"{sorted(params.keys())[:10]}"
            )
        return params[name].get_value()

    def rows(weight: ttnn.Tensor, start: int, end: int) -> ttnn.Tensor:
        # Each call allocates a fresh device copy, and all of them (5 per layer, 80 in
        # total, ~1.2 GB for Llama-3.2-1B) stay live until send_weights drops the dict,
        # which happens only after the receiver has finished update_weights.
        # Fine today: the sync runs after the optimizer step, when the chip holds ~2.3 GB
        # of weights and ~4.6 GB of AdamW state out of 32 GB. If a bigger model ever OOMs
        # here, cut the slices on access instead of up front: send_weights visits one key
        # at a time, so only one slice would be live.
        return ttnn.slice(weight, [0, 0, start, 0], [1, 1, end, H])

    out: dict[str, ttnn.Tensor] = {}

    # Tied: same handle exposed under both HF keys.
    fc = get("Llama/fc/weight")
    out["model.embed_tokens.weight"] = fc
    out["lm_head.weight"] = fc
    out["model.norm.weight"] = get("Llama/ln_fc/gamma")

    for i in range(len(model.blocks)):
        p = f"Llama/blocks/{i}"

        out[f"model.layers.{i}.input_layernorm.weight"] = get(f"{p}/attention_norm/gamma")
        out[f"model.layers.{i}.post_attention_layernorm.weight"] = get(f"{p}/mlp_norm/gamma")

        qkv = get(f"{p}/attention/qkv_linear/weight")
        qkv_shape = tuple(qkv.shape)
        assert qkv_shape == (1, 1, q_rows + 2 * kv_rows, H), (
            f"qkv_linear shape mismatch at layer {i}: got {qkv_shape}, " f"expected (1, 1, {q_rows + 2 * kv_rows}, {H})"
        )
        out[f"model.layers.{i}.self_attn.q_proj.weight"] = rows(qkv, 0, q_rows)
        out[f"model.layers.{i}.self_attn.k_proj.weight"] = rows(qkv, q_rows, q_rows + kv_rows)
        out[f"model.layers.{i}.self_attn.v_proj.weight"] = rows(qkv, q_rows + kv_rows, q_rows + 2 * kv_rows)
        out[f"model.layers.{i}.self_attn.o_proj.weight"] = get(f"{p}/attention/out_linear/weight")

        gate_up = get(f"{p}/mlp/w_gate_up/weight")
        gate_up_shape = tuple(gate_up.shape)
        assert gate_up_shape == (1, 1, 2 * mlp_rows, H), (
            f"w_gate_up shape mismatch at layer {i}: got {gate_up_shape}, " f"expected (1, 1, {2 * mlp_rows}, {H})"
        )
        out[f"model.layers.{i}.mlp.gate_proj.weight"] = rows(gate_up, 0, mlp_rows)
        out[f"model.layers.{i}.mlp.up_proj.weight"] = rows(gate_up, mlp_rows, 2 * mlp_rows)
        out[f"model.layers.{i}.mlp.down_proj.weight"] = get(f"{p}/mlp/w2/weight")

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
        tp = f"{root_prefix}/blocks/{i}"
        hp = f"model.layers.{i}"

        out[f"{hp}.self_attn.q_proj.weight"] = get(f"{tp}/self_attn/q_proj/weight")
        out[f"{hp}.self_attn.o_proj.weight"] = get(f"{tp}/self_attn/o_proj/weight")
        out[f"{hp}.self_attn.q_norm.weight"] = get(f"{tp}/self_attn/q_norm/weight")
        out[f"{hp}.self_attn.k_norm.weight"] = get(f"{tp}/self_attn/k_norm/weight")

        kv = get(f"{tp}/self_attn/kv_proj/weight")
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

        out[f"{hp}.mlp.gate_proj.weight"] = get(f"{tp}/mlp/gate_proj/weight")
        out[f"{hp}.mlp.up_proj.weight"] = get(f"{tp}/mlp/up_proj/weight")
        out[f"{hp}.mlp.down_proj.weight"] = get(f"{tp}/mlp/down_proj/weight")

    return out
