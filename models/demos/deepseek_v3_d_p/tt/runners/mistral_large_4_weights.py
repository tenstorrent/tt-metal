# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 weights for the prefill device path: checkpoint -> layer state dict -> TTNN weight cache.

Host side: ``layer_state_dict`` reads one decoder layer through the ML4 checkpoint reader
(``reference/mistral_large_4/checkpoint.py``: Mistral-native names, fp8 block-128 dequantization, HF names) and
hands it out in the ``TtPrefillBlock`` state-dict layout the shared modules read. ``check_layer_state_dict``
validates every tensor's shape against the config and its per-layer schedules (NoPE width, KV sharing, indexer
reuse). The routed experts stay lazy: one expert is read when it is indexed.

Device side: ``build_layer_cache`` writes the layer's tensorbins through the shared modules' own converters, under
the same stems as ``TtPrefillBlock.build_ttnn_cache`` and placed for the stage mesh; ``layer_cache_complete`` checks
them with the runtime's own start-up check (``TtPrefillBlock.check_cache_complete`` given the config), so the build
and the start-up cannot disagree. ``build_embedding_cache`` writes the token-embedding table a first stage loads.
What is cached is what the model's device path reads from a cache today:

    embed_weight                              TtParallelEmbedding (first stage)

    layer_{i}.attn_norm / ffn_norm            TtDistributedRmsNorm
    layer_{i}.mla.*  (+ mla_repl.*)           ttMLA: q_proj, the KV branch when the layer owns its KV, wkv_b1/2,
                                              o_proj, the SSMax weight (ttMLA.layer_weight_names)
    layer_{i}.mla.indexer_*                   TtIndexer, on a ``full`` indexer layer (TtIndexer.cache_globs)
    layer_{i}.ffn.*                           TtFfn, the dense layer 0
    layer_{i}.routed_expert.local_{le}_*      TtRoutedExpert at bfloat4_b, which the MoE block reads (moe_block_ffn)

It differs from ``TtPrefillBlock.build_ttnn_cache`` in two ways, each because of what the model is:

* ttMLA's weights are converted without ``ttMLA.check_supported``, which refuses only layer configurations the forward
  cannot run (it accepts every layer of this model's config); the weights it converts do not depend on them.
* No TtMoe gate or shared-expert tensorbins: the MoE block takes the router and the shared expert from the checkpoint
  (``MistralLarge4Adapter.moe_block_nonrouted_weights``), as GLM-5.3's does, and the TtMoe gate cache needs a score
  correction bias this router does not have.
LeRoPE has no per-layer weight (``ML4Checkpoint.lerope_alpha`` is model-level; the adapter puts it on the config).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer, indexer_layer_is_reused, resolve_has_indexer
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE, TtRoutedExpert
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_ffn import TtFfn
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, pattern_exists, report_and_clear

# D4: the routed experts are bfloat4_b, as GLM-5.3's; the MoE block copies their bfp4 faces (moe_block_ffn).
ROUTED_EXPERT_WEIGHTS_DTYPE = DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE

# The reader's HF names whose TtIndexer state-dict key differs; every other attention name is already the key.
_INDEXER_KEYS = {"indexer.k_norm.bias": "indexer.k_norm_bias.weight"}


def mla_weights(attention: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The reader's attention tensors (HF names relative to ``self_attn``) under the keys ttMLA and TtIndexer read.

    The model's own tensors with no shared key keep the reader's names: ``indexer.q_input_norm.*`` and the SSMax
    ``softmax_scaling.*`` / ``indexer.softmax_scaling.*``."""
    return {_INDEXER_KEYS.get(name, name): tensor for name, tensor in attention.items()}


def layer_state_dict(checkpoint: ML4Checkpoint, layer_idx: int) -> dict:
    """One decoder layer in the ``TtPrefillBlock`` state-dict layout; the routed experts are read when indexed."""
    layer = checkpoint.layer(layer_idx)
    state_dict = {
        "attn_norm_weight": layer["input_layernorm"],
        "ffn_norm_weight": layer["post_attention_layernorm"],
        "mla_weights": mla_weights(layer["attention"]),
    }
    if "moe" in layer:
        state_dict.update(layer["moe"])  # gate_weights {"weight"}, shared_expert_weights, routed_expert_weights
    else:
        state_dict["ffn_weights"] = layer["ffn"]
    return state_dict


def expected_layer_shapes(hf_config, layer_idx: int) -> dict[str, tuple[int, ...]]:
    """``{state-dict path: shape}`` of everything ``layer_state_dict`` gives for the layer, from the config and its
    schedules. Paths are ``"<key>"`` or ``"<key>/<name>"``; ``routed_expert_weights/<proj>`` is every expert's."""
    c = hf_config
    hidden, heads, rope = c.hidden_size, c.num_attention_heads, c.qk_rope_head_dim
    nope_layer = ttMLA.is_nope_layer(c, layer_idx)
    # A NoPE layer has no rotary part: its q and k nope width is the whole qk width, and its latent no rope columns.
    qk_nope = c.qk_nope_head_dim + (rope if nope_layer else 0)
    shapes = {
        "attn_norm_weight": (hidden,),
        "ffn_norm_weight": (hidden,),
        "mla_weights/q_proj.weight": (heads * (c.qk_nope_head_dim + rope), hidden),
        "mla_weights/kv_b_proj.weight": (heads * (qk_nope + c.v_head_dim), c.kv_lora_rank),
        "mla_weights/o_proj.weight": (hidden, heads * c.v_head_dim),
        "mla_weights/softmax_scaling.scale": (heads,),
        "mla_weights/softmax_scaling.bias": (heads,),
    }
    if ttMLA.owns_kv(c, layer_idx):
        shapes["mla_weights/kv_a_proj_with_mqa.weight"] = (c.kv_lora_rank + (0 if nope_layer else rope), hidden)
        shapes["mla_weights/kv_a_layernorm.weight"] = (c.kv_lora_rank,)
    if c.indexer_types[layer_idx] == "full":
        index_heads, index_dim = c.index_n_heads, c.index_head_dim
        for name, shape in {
            "indexer.q_input_norm.weight": (hidden,),
            "indexer.q_input_norm.bias": (hidden,),
            "indexer.wq_b.weight": (index_heads * index_dim, hidden),
            "indexer.wk.weight": (index_dim, hidden),
            "indexer.k_norm.weight": (index_dim,),
            "indexer.k_norm_bias.weight": (index_dim,),
            "indexer.weights_proj.weight": (index_heads, hidden),
            "indexer.softmax_scaling.scale": (index_heads,),
            "indexer.softmax_scaling.bias": (index_heads,),
        }.items():
            shapes[f"mla_weights/{name}"] = shape
    if layer_idx < c.first_k_dense_replace:
        inter = c.intermediate_size
        shapes.update(
            {
                "ffn_weights/gate_proj": (inter, hidden),
                "ffn_weights/up_proj": (inter, hidden),
                "ffn_weights/down_proj": (hidden, inter),
            }
        )
    else:
        inter = c.moe_intermediate_size
        shapes["gate_weights/weight"] = (c.n_routed_experts, hidden)
        for key in ("shared_expert_weights", "routed_expert_weights"):
            shapes.update(
                {
                    f"{key}/gate_proj": (inter, hidden),
                    f"{key}/up_proj": (inter, hidden),
                    f"{key}/down_proj": (hidden, inter),
                }
            )
    return shapes


def check_layer_state_dict(state_dict: dict, hf_config, layer_idx: int, *, experts_to_check: int = 1) -> None:
    """Raise ValueError unless ``state_dict`` holds exactly the tensors of ``expected_layer_shapes``, at those shapes.

    Of the routed experts, the count and the first ``experts_to_check`` experts are checked (each check reads one
    expert from the checkpoint)."""
    expected = expected_layer_shapes(hf_config, layer_idx)
    found: dict[str, tuple[int, ...]] = {}
    for key, value in state_dict.items():
        if key == "routed_expert_weights":
            if len(value) != hf_config.n_routed_experts:
                raise ValueError(
                    f"layer {layer_idx}: {len(value)} routed experts, expected {hf_config.n_routed_experts}"
                )
            for expert in range(experts_to_check):
                for name, tensor in value[expert].items():
                    shape = tuple(tensor.shape)
                    if found.setdefault(f"{key}/{name}", shape) != shape:
                        raise ValueError(f"layer {layer_idx}: routed expert {expert} {name} {shape} differs")
        elif isinstance(value, dict):
            found.update({f"{key}/{name}": tuple(tensor.shape) for name, tensor in value.items()})
        else:
            found[key] = tuple(value.shape)
    problems = [f"missing {path}" for path in sorted(set(expected) - set(found))]
    problems += [f"unexpected {path}" for path in sorted(set(found) - set(expected))]
    problems += [
        f"{path} {found[path]} != {expected[path]}"
        for path in sorted(set(found) & set(expected))
        if found[path] != expected[path]
    ]
    if problems:
        raise ValueError(f"layer {layer_idx} state dict does not match the config: " + "; ".join(problems))


def experts_per_chip(hf_config, mesh_shape) -> int:
    """Routed experts each chip holds: the experts spread evenly over every chip of the stage mesh."""
    chips = int(mesh_shape[0]) * int(mesh_shape[1])
    if hf_config.n_routed_experts % chips:
        raise ValueError(f"{hf_config.n_routed_experts} routed experts do not divide over {chips} chips")
    return hf_config.n_routed_experts // chips


def _mla_flags(hf_config, mesh_device, tp_axis: int) -> dict:
    """ttMLA's layout choices for the layer, as ``ttMLA.build_ttnn_cache`` derives them (sparse model, no q_a norm)."""
    tp = mesh_device.shape[tp_axis]
    has_indexer = resolve_has_indexer(hf_config)
    return {
        "replicate_wkv_b1": ttMLA.replicates_wkv_b1(hf_config, tp, has_indexer),
        "replicate_wkv_b2": ttMLA.uses_all_to_all_matmul(
            hf_config, tp, has_indexer, mesh_device.arch() == ttnn.Arch.BLACKHOLE
        ),
    }


def build_layer_cache(
    state_dict: dict,
    layer_idx: int,
    cache_path: Path,
    mesh_device,
    hf_config,
    *,
    sp_axis: int = 0,
) -> None:
    """Write the layer's tensorbins (see the module docstring) host-side, without touching device memory."""
    tp_axis = 1 - sp_axis
    cache_path = Path(cache_path)
    prefix = f"layer_{layer_idx}"
    for norm in ("attn_norm", "ffn_norm"):
        TtDistributedRmsNorm.build_ttnn_cache(
            torch_weight=state_dict[f"{norm}_weight"],
            emb_dim=hf_config.hidden_size,
            mesh_device=mesh_device,
            cache_path=cache_path,
            cache_name_prefix=f"{prefix}.{norm}",
            cluster_axis=tp_axis,
        )
    ttMLA._convert_and_cache_weights(
        state_dict["mla_weights"],
        mesh_device,
        hf_config,
        layer_idx,
        sp_axis,
        tp_axis,
        cache_path,
        device=None,
        **_mla_flags(hf_config, mesh_device, tp_axis),
    )
    if resolve_has_indexer(hf_config) and not indexer_layer_is_reused(hf_config, layer_idx):
        TtIndexer.build_ttnn_cache(
            TtIndexer.extract_host_weights(state_dict["mla_weights"]),
            cache_path,
            mesh_device,
            hf_config,
            layer_idx,
            sp_axis,
            tp_axis,
        )
    if layer_idx < hf_config.first_k_dense_replace:
        TtFfn.build_ttnn_cache(
            torch_weights=state_dict["ffn_weights"],
            mesh_device=mesh_device,
            cache_path=cache_path,
            cache_name_prefix=f"{prefix}.ffn",
            emb_dim=hf_config.hidden_size,
            hidden_dim=hf_config.intermediate_size,
            tp_axis=tp_axis,
        )
    else:
        TtRoutedExpert.build_ttnn_cache(
            state_dict["routed_expert_weights"],
            experts_per_chip(hf_config, tuple(mesh_device.shape)),
            mesh_device,
            ROUTED_EXPERT_WEIGHTS_DTYPE,
            cache_path,
            f"{prefix}.routed_expert",
            sp_axis=sp_axis,
        )


def layer_cache_complete(cache_path: Path, layer_idx: int, mesh_device, hf_config, *, sp_axis: int = 0) -> bool:
    """Whether the layer's cache is complete, from one listing: what the runtime's start-up check
    (``TtPrefillBlock.check_cache_complete`` with the config) asks for, which is the one rule for this cache, plus the
    ``mla_repl.*`` replicas ``build_layer_cache`` writes beside the TP-sharded wkv_b files."""
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock

    cache_path = Path(cache_path)
    if not cache_path.is_dir():
        return False
    prefix = f"layer_{layer_idx}"
    flags = _mla_flags(hf_config, mesh_device, 1 - sp_axis)
    init_checker(cache_path)
    try:
        return TtPrefillBlock.check_cache_complete(
            cache_path,
            layer_idx,
            layer_idx < hf_config.first_k_dense_replace,
            experts_per_chip(hf_config, tuple(mesh_device.shape)),
            model_cfg=MistralLarge4Config,
            routed_expert_weights_dtype=ROUTED_EXPERT_WEIGHTS_DTYPE,
            hf_config=hf_config,
        ) and all(
            pattern_exists(f"{prefix}.mla_repl.{name}*.tensorbin", "MLA")
            for name in ("wkv_b1", "wkv_b2")
            if flags[f"replicate_{name}"]
        )
    finally:
        report_and_clear()


def build_embedding_cache(checkpoint: ML4Checkpoint, cache_path: Path, mesh_device, hf_config, *, sp_axis: int = 0):
    """Write the token-embedding table's tensorbin (what a first stage loads, ``TtParallelEmbedding``) host-side."""
    from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding

    weight = checkpoint.tensor("tok_embeddings.weight")
    TtParallelEmbedding.build_ttnn_cache(
        weight, hf_config.vocab_size, hf_config.hidden_size, mesh_device, Path(cache_path), tp_axis=1 - sp_axis
    )


def embedding_cache_complete(cache_path: Path) -> bool:
    """Whether the embedding tensorbin is in ``cache_path`` (``TtParallelEmbedding.check_cache_complete``)."""
    from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding

    cache_path = Path(cache_path)
    if not cache_path.is_dir():
        return False
    init_checker(cache_path)
    try:
        return TtParallelEmbedding.check_cache_complete(cache_path)
    finally:
        report_and_clear()


def build_missing_layer_caches(
    checkpoint: ML4Checkpoint,
    layers: Sequence[int],
    cache_path: Path,
    mesh_device,
    hf_config,
    *,
    sp_axis: int = 0,
) -> list[int]:
    """Build the cache of every layer in ``layers`` whose cache is incomplete, one layer in host memory at a time.
    Returns the layers built."""
    built = []
    for layer_idx in layers:
        if layer_cache_complete(cache_path, layer_idx, mesh_device, hf_config, sp_axis=sp_axis):
            logger.info(f"layer {layer_idx}: cache complete at {cache_path}")
            continue
        logger.info(f"layer {layer_idx}: reading the checkpoint and building the cache at {cache_path}")
        state_dict = layer_state_dict(checkpoint, layer_idx)
        check_layer_state_dict(state_dict, hf_config, layer_idx)
        build_layer_cache(state_dict, layer_idx, cache_path, mesh_device, hf_config, sp_axis=sp_axis)
        del state_dict
        if not layer_cache_complete(cache_path, layer_idx, mesh_device, hf_config, sp_axis=sp_axis):
            raise RuntimeError(f"layer {layer_idx}: cache still incomplete at {cache_path} after the build")
        built.append(layer_idx)
    return built
