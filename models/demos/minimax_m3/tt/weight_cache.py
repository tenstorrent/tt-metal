# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tilized-weight cache completeness check (DeepSeek's "load from cache, skip the source" trick).

The MiniMax-M3 bf16 text backbone is ~869GB — larger than host RAM here — so reading it via
``ModelArgs.load_state_dict`` on every run thrashes the page cache and takes >1h. But every weight
module already loads from a per-tensor tilized ``.tensorbin`` cache via ``ttnn.as_tensor(cache_file_name=)``;
on a cache hit the passed torch tensor is ignored. So once the cache is populated we can pass an EMPTY
state_dict and never read the source (mirrors deepseek_v3_d_p's ``state_dict={}`` + ``check_cache_complete``).

``weight_cache_is_complete`` verifies the cache holds every tensor the model will build for the layers
this run uses, so the caller can safely skip ``load_state_dict``. It scans the cache dir once and matches
by filename prefix (ttnn appends ``_dtype_<DT>_layout_<L>.tensorbin``); the expert files are checked at the
exact dtype since both bf4 and bf8 variants coexist on disk.
"""

import os
from pathlib import Path

from loguru import logger

import ttnn
from models.demos.minimax_m3.utils.general_utils import (
    ROUTER_BIAS_CACHE_NAME,
    is_dense_mlp_layer,
    is_sparse_attention_layer,
)

# Each pipeline rank builds its own layers, so each writes its own cache files.
CACHE_DUMP_MODE = ttnn.DumpTensorMode.LOCAL

# ttnn's cache_file_name suffix uses these dtype tags (e.g. ..._dtype_BFLOAT8_B_layout_TILE.tensorbin).
_DTYPE_TAG = {
    ttnn.bfloat16: "BFLOAT16",
    ttnn.bfloat8_b: "BFLOAT8_B",
    ttnn.bfloat4_b: "BFLOAT4_B",
}


def weight_cache_is_complete(
    weight_cache_path,
    hf_config,
    num_layers: int,
    expert_weight_dtype,
    first_layer_idx: int = 0,
    is_first_rank: bool = True,
    is_last_rank: bool = True,
    *,
    num_devices: int = 32,
) -> bool:
    """True iff the tilized cache at ``weight_cache_path`` holds every tensor the model builds for THIS
    instance's slice (so the caller may pass an empty state_dict and skip the bf16 source read).

    Layers are checked at GLOBAL indices ``first_layer_idx .. first_layer_idx+num_layers-1`` (cache keys are
    global). A pipeline rank builds the embedding only on the first rank and the final norm + LM head only
    on the last, so those top-level tensors are required only for the rank that loads them. All defaults =>
    single-rank (embed + all layers 0..num_layers-1 + norm + LM head), unchanged.

    Expert weights are sharded across num_devices (32 on a full Galaxy).

    Conservative: a missing file returns False (the caller then loads weights normally — slow but
    correct). A populated cache returns True quickly (one directory walk)."""
    if not weight_cache_path:
        return False
    root = Path(weight_cache_path)
    if not root.is_dir():
        return False

    edt = _DTYPE_TAG.get(expert_weight_dtype)
    if edt is None:
        logger.warning(f"[weight-cache] unknown expert dtype {expert_weight_dtype}; loading weights from source")
        return False

    # One walk: collect every cached file as a path relative to the cache root.
    rels = set()
    for dirpath, _, files in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        for fn in files:
            if not fn.endswith(".tensorbin"):
                continue  # A killed writer leaves a .tensorbin.<pid>.<uuid>.tmp file behind.
            rels.add(fn if rel_dir == "." else f"{rel_dir}/{fn}")

    def has(prefix: str) -> bool:
        return any(r.startswith(prefix) for r in rels)

    # Top-level tensors are rank-scoped: embed only on the first rank, final norm + LM head only on the
    # last (a middle rank builds neither and never loads them). The token embedding is the SHARDED parallel
    # table (tt/parallel_embedding.py), cached under a layout-specific key (1D hidden-only vs 2D vocab+hidden;
    # both distinct from the old replicated "model.embed_tokens.weight").
    from models.demos.minimax_m3.tt.parallel_embedding import cache_name_for, embed_shard_2d

    required = []
    required_experts = []
    if is_first_rank:
        required.append(cache_name_for(embed_shard_2d()))
    if is_last_rank:
        required += ["lm_head_padded_pow2.weight", "norm/weight"]

    for local_L in range(num_layers):
        L = first_layer_idx + local_L  # GLOBAL layer index — cache keys are global
        base = f"model.layers.{L}"
        required += [
            f"{base}/input_layernorm/weight",
            f"{base}/post_attention_layernorm/weight",
            f"{base}/self_attn/wqkv",
            f"{base}/self_attn/o_proj",
            f"{base}/self_attn/q_norm",
            f"{base}/self_attn/k_norm",
        ]
        if is_sparse_attention_layer(hf_config, L):
            required += [
                f"{base}/self_attn/{name}" for name in ("index_q_proj", "index_k_proj", "index_q_norm", "index_k_norm")
            ]
        if is_dense_mlp_layer(hf_config, L):
            required += [f"{base}/mlp/gate_proj", f"{base}/mlp/up_proj", f"{base}/mlp/down_proj"]
        else:
            required += [
                f"{base}/mlp/router/weight",
                f"{base}/mlp/router/{ROUTER_BIAS_CACHE_NAME}",
                f"{base}/mlp/experts_ep/layer_0.gate.weight",
            ]
            projections = ("gate", "up", "down")
            required += [f"{base}/mlp/shared_expert/{proj}_proj" for proj in projections]
            routed = f"{base}/mlp/experts_ep/layer_0.routed_expert"
            required_experts += [
                f"{routed}.local_{idx}_{proj}_dtype_{edt}_layout_TILE.tensorbin"
                for idx in range(hf_config.num_local_experts // num_devices)
                for proj in projections
            ]

    missing = [p for p in required if not has(p)]
    missing += [p for p in required_experts if p not in rels]
    if missing:
        logger.info(
            f"[weight-cache] cache at {root} INCOMPLETE: {len(missing)} of "
            f"{len(required) + len(required_experts)} entries missing "
            f"(e.g. {missing[:3]}); will load weights from source."
        )
        return False
    logger.info(f"[weight-cache] cache at {root} complete for {num_layers} layers; skipping bf16 source read.")
    return True
