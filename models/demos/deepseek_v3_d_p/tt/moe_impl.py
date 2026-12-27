# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which MoE a prefill block builds: TtMoe or the MoE block's C++ ops (ttnn.experimental.moe_block).

The adapter selects the implementation. MOE_IMPL cannot switch block adapters to TtMoe.
Cache builders and synthetic tests can explicitly request moe_impl="ttmoe".
Everything the block needs of a model comes through its adapter: its dims
from the adapter's model_config (moe_block_dims), the non-routed weights from moe_block_nonrouted_weights, the routed
experts from the TtMoe tensorbin cache (moe_block_routed_cache, else the caller's cache_path) and the persistent words'
slab from moe_block_words_slab. Nothing here names a model.

A mesh that runs the block opens with:
- L1_SMALL: the model's L1_SMALL_SIZE, its one figure, which holds the block's persistent words' slab
  (moe_block_words_slab) on top of the model's own ops' use;
- a fabric payload that holds one combine row (moe_block_fabric_payload_size / moe_block_device_params).
Paths that do not open their mesh for it (the synthetic-weight block tests, the TtMoe cache build) pass
moe_impl="ttmoe".
"""

from __future__ import annotations

import os
from typing import Optional

from loguru import logger

import ttnn

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

BLOCK = "block"
TTMOE = "ttmoe"


def model_adapter(model):
    """The adapter of `model`: an adapter itself, else the registered adapter whose model_config is this config class
    (common/prefill/adapter.adapter_of_model_config); None for a config no adapter names (the block tests' synthetic
    configs)."""
    if model is None or hasattr(model, "model_config"):
        return model
    from models.demos.common.prefill.adapter import adapter_of_model_config

    return adapter_of_model_config(model)


def model_config_of(model):
    """The config class of `model` (an adapter or a config class)."""
    return getattr(model, "model_config", model)


def moe_block_words_slab(model=None) -> int:
    """The MoE block's persistent words' slab a core for this model: its adapter's moe_block_words_slab, else
    MoEBlockConfig.words_slab_bytes."""
    adapter = model_adapter(model)
    own = getattr(adapter, "moe_block_words_slab", None)
    return int(own) if own is not None else int(moe_block_utils.MoEBlockConfig().words_slab_bytes)


def validate_moe_block_capacity(forward_chunks: int) -> None:
    """Match the forward metadata supported by MoEBlockConfig before allocating device buffers."""
    if not 1 <= forward_chunks <= 8:
        raise ValueError(f"MoE block requires 1..8 chunks per forward, got {forward_chunks}")


def moe_impl_of(model=None, moe_impl: Optional[str] = None) -> str:
    """ "block" or "ttmoe" for a model (its adapter, or its config class)."""
    choice = moe_impl
    if not choice:
        default = getattr(model_adapter(model), "moe_impl", None) or TTMOE
        choice = os.environ.get("MOE_IMPL") or default
        if default == BLOCK and choice == TTMOE:
            raise ValueError("This model runs on the MoE block only. Unset MOE_IMPL=ttmoe.")
    assert choice in (
        BLOCK,
        TTMOE,
    ), f"MOE_IMPL / moe_impl / adapter.moe_impl must be '{BLOCK}' or '{TTMOE}', got {choice!r}"
    return choice


# (softmax: the scores are softmax(logits) over every expert, the top-k of them renormalized - Mistral Large 4's router,
# which has no score correction bias. The block's exp is unshifted: exact while a token's top-k logits stay inside
# fp32 exp's range, (-87.3, 88.7). Measured on Mistral Large 4 over both vLLM golden traces (8192 rows each, all 71 MoE
# layers): logits within [-8.5, 11.0], every token's top-1 logit at least 0.01)
_SCORE_FUNCS = {
    "sigmoid_logit_bias": "SigmoidLogitBias",
    "sigmoid": "Sigmoid",
    "sqrtsoftplus": "SqrtSoftplus",
    "softmax": "Softmax",
}


def _expert_activation(cfg, name: str):
    """The block's ExpertActivation for a config's activation name, its parameters from the config."""
    kinds = moe_block_utils.ExpertActivationKind
    if name == "silu":
        return moe_block_utils.ExpertActivation(kind=kinds.Silu)
    if name == "relu2_softcap":
        return moe_block_utils.ExpertActivation(kind=kinds.Relu2Softcap, limit=cfg.ACTIVATION_TANH_CLAMP_SCALE)
    if name == "situ":
        return moe_block_utils.ExpertActivation(
            kind=kinds.Situ, beta=cfg.ACTIVATION_SITU_BETA, linear_beta=cfg.ACTIVATION_SITU_LINEAR_BETA
        )
    if name == "clamped_silu":
        return moe_block_utils.ExpertActivation(kind=kinds.ClampedSilu, limit=cfg.SWIGLU_LIMIT)
    if name == "swigluoai":
        return moe_block_utils.ExpertActivation(kind=kinds.SwigluOai, limit=cfg.SWIGLU_LIMIT, alpha=cfg.SWIGLU_ALPHA)
    raise AssertionError(
        f"MoE block: no expert activation {name!r} (silu, situ, clamped_silu, swigluoai, relu2_softcap)"
    )


def moe_block_dims(model):
    """(MoEModelDims, the routed experts' activation name) of a model (its adapter, or a config class), all from the
    config's fields: NUM_ROUTED_EXPERTS, NUM_EXPERTS_PER_TOKEN, EMB_SIZE, MOE_INTERMEDIATE_SIZE; the router's SCORE_FUNC
    (sigmoid by default, sqrtsoftplus or softmax) and ROUTE_SCALE; the shared expert's SHARED_EXPERT_INTERMEDIATE_SIZE (default
    MOE_INTERMEDIATE_SIZE x NUM_SHARED_EXPERTS); ROUTED_EXPERT_ACTIVATION / SHARED_EXPERT_ACTIVATION (default silu, with
    their parameters); a latent MoE's ROUTED_EXPERT_HIDDEN_SIZE and LATENT_MOE_USE_NORM."""
    cfg = model_config_of(model)
    groups = getattr(cfg, "NUM_EXPERT_GROUPS", 1)
    assert groups == 1, f"MoE block: {cfg.__name__} routes over {groups} expert groups (the block: one, top-k of all)"
    score = getattr(cfg, "SCORE_FUNC", "sigmoid")
    assert score in _SCORE_FUNCS, f"MoE block: {cfg.__name__} SCORE_FUNC {score!r} (block: {sorted(_SCORE_FUNCS)})"
    routed = getattr(cfg, "ROUTED_EXPERT_ACTIVATION", "silu")
    shared_hidden = getattr(cfg, "SHARED_EXPERT_INTERMEDIATE_SIZE", None)
    if shared_hidden is None:
        shared_hidden = cfg.MOE_INTERMEDIATE_SIZE * getattr(cfg, "NUM_SHARED_EXPERTS", 1)
    kw = {}
    latent = getattr(cfg, "ROUTED_EXPERT_HIDDEN_SIZE", None)
    if latent is not None and latent != cfg.EMB_SIZE:
        kw = dict(latent_dim=latent, latent_norm=bool(getattr(cfg, "LATENT_MOE_USE_NORM", False)))
    dims = moe_block_utils.MoEModelDims(
        num_experts=cfg.NUM_ROUTED_EXPERTS,
        top_k=cfg.NUM_EXPERTS_PER_TOKEN,
        emb_dim=cfg.EMB_SIZE,
        routed_expert_hidden_dim=cfg.MOE_INTERMEDIATE_SIZE,
        routed_expert_activation=_expert_activation(cfg, routed),
        router=moe_block_utils.RouterSpec(
            score_func=getattr(moe_block_utils.RouterScoreFunc, _SCORE_FUNCS[score]), route_scale=cfg.ROUTE_SCALE
        ),
        shared_expert_hidden_dim=shared_hidden,
        shared_expert_activation=_expert_activation(cfg, getattr(cfg, "SHARED_EXPERT_ACTIVATION", routed)),
        **kw,
    )
    return dims, routed


def moe_block_enabled(model=None, moe_impl: Optional[str] = None) -> bool:
    """True when a prefill block of this model (its adapter, or its config class) builds the MoE block instead of
    TtMoe."""
    return moe_impl_of(model, moe_impl) == BLOCK


FABRIC_DEFAULT_PAYLOAD = 4352  # the fabric's default packet payload (4 x 1088 B)


_SPLIT_ROWS_ENV = "MOE_BLOCK_SPLIT_ROWS"
_SPLIT_ROWS_VALUES = ("0", "1", "3")
_split_rows_override_logged = False


def moe_block_split_rows(model_cfg=None) -> int:
    """How the block sends a combine row: 0 whole (the meshes' fabric payload raised to a row); 1 half a row's payload
    (GLM-5.3: 6208 B, 2 packets a row); 3 the fabric's default payload (4352 B, a GLM-5.3 row in 3 packets). The dispatch
    and the combine send a row above the payload as the fewest packets that fit, on its one route (the combine's
    trailer with the last). The model config's MOE_BLOCK_SPLIT_ROWS (GLM-5.3: 1), else 0.
    $MOE_BLOCK_SPLIT_ROWS ("0" / "1" / "3"; anything else raises) overrides it for every model, on purpose: it is the
    lab knob the runner applies to whatever model it runs (GLM and Kimi-K3 experiments alike), so a value exported for
    one model also changes the others. Logged once a process when it differs from the model's value.
    Perf (GLM-5.3 4x4 [RING,RING] 10240, traced): the combine 1378 us whole rows | ~1400 at 2 packets | ~1470 at 3;
    moe_head +80 / +258 and moe_tail +17 / +63 at 6208 / 4352 B."""
    global _split_rows_override_logged
    cfg = model_config_of(model_cfg)
    own = int(getattr(cfg, "MOE_BLOCK_SPLIT_ROWS", 0)) if cfg is not None else 0
    v = os.environ.get(_SPLIT_ROWS_ENV, "").strip()
    if not v:
        return own
    if v not in _SPLIT_ROWS_VALUES:
        raise ValueError(
            f"${_SPLIT_ROWS_ENV}={os.environ[_SPLIT_ROWS_ENV]!r}: must be one of {', '.join(_SPLIT_ROWS_VALUES)} "
            "(or unset for the model's own MOE_BLOCK_SPLIT_ROWS)"
        )
    split = int(v)
    if split != own and not _split_rows_override_logged:
        _split_rows_override_logged = True
        name = getattr(cfg, "__name__", "the model")
        logger.info(f"${_SPLIT_ROWS_ENV}={split} overrides {name}'s MOE_BLOCK_SPLIT_ROWS={own}")
    return split


def moe_block_fabric_payload(emb_dim: int, split: int) -> int:
    """Fabric payload bytes the block's combine needs: one row (emb_dim bf16) plus its trailer, 64-B aligned - or half
    a row plus the trailer with split 1 (the fabric's default with 3), and never below one fp32 tile (the head's router
    logits packets). `split`: the model's moe_block_split_rows."""
    if split == 3:
        return FABRIC_DEFAULT_PAYLOAD
    row_bytes = emb_dim if split else 2 * emb_dim
    return max(4096, (row_bytes + 32 + 63) // 64 * 64)


def moe_block_fabric_payload_size(model_cfg, fabric_payload: int, moe_impl: Optional[str] = None) -> int:
    """The fabric payload a mesh of this model opens with: the model's own, raised to one combine row of the routed
    width (Kimi-K3: the latent) when the MoE block is the model's MoE - or, when the model splits its rows
    (moe_block_split_rows), its FABRIC_PAYLOAD_SIZE raised to the split row's payload."""
    if not moe_block_enabled(model_cfg, moe_impl):
        return fabric_payload
    cfg = model_config_of(model_cfg)
    width = getattr(cfg, "ROUTED_EXPERT_HIDDEN_SIZE", None) or cfg.EMB_SIZE
    split = moe_block_split_rows(cfg)
    if split:  # (not TtMoe's whole-token raise of the payload: the model's own and the split row)
        fabric_payload = getattr(cfg, "FABRIC_PAYLOAD_SIZE", 0)
    return max(fabric_payload, moe_block_fabric_payload(width, split))


def moe_block_device_params(model_cfg, params: dict, moe_impl: Optional[str] = None) -> dict:
    """A device_params dict (a mesh fixture's) with its fabric router's payload raised to moe_block_fabric_payload_size.
    L1_SMALL and the fabric config stay the caller's."""
    from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_fabric_router_config

    router = params.get("fabric_router_config")
    own = router.max_packet_payload_size_bytes if router is not None else 0
    payload = moe_block_fabric_payload_size(model_cfg, own, moe_impl)
    if payload == own:
        return params
    return {**params, "fabric_router_config": create_fabric_router_config(payload)}
