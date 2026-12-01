# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge configuration, read from the checkpoint's config.json."""

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class VisionConfig:
    hidden: int
    layers: int
    heads: int
    mlp: int
    patch: int
    merge: int
    eps: float
    hidden_act: str


@dataclass(frozen=True)
class ProjectorConfig:
    hidden: int
    out: int
    # Hard-coded in the upstream patch merger rather than read from the config.
    norm_eps: float = 1e-6


@dataclass(frozen=True)
class TextConfig:
    hidden: int
    layers: int
    mlp: int
    heads: int
    kv_heads: int
    head_dim: int
    eps: float
    vocab: int
    rope_theta: float
    mrope_section: tuple


@dataclass(frozen=True)
class ActionConfig:
    # Fields without defaults come from config.json; only values the checkpoint does not carry have defaults.
    n_waypoints: int
    fourier_feats: int
    max_freq: float
    in_proj_hidden: int
    in_proj_layers: int
    int_method: str
    use_classifier_free_guidance: bool
    dt: float
    accel_mean: float
    accel_std: float
    curvature_mean: float
    curvature_std: float
    v_lambda: float
    v_ridge: float
    slip_gradient: float
    expert_non_causal_attention: bool
    action_dim: int = 2
    steps: int = 10
    # Upstream `ActionInProj`'s RMSNorm default; the checkpoint does not carry it.
    in_proj_norm_eps: float = 1e-5


@dataclass(frozen=True)
class TokenIds:
    future_start: int
    future_id0: int
    history_id0: int
    history_vocab: int
    future_vocab: int
    image: int
    eos: int


@dataclass(frozen=True)
class Alpamayo2EdgeConfig:
    vision: VisionConfig
    projector: ProjectorConfig
    text: TextConfig
    expert: TextConfig
    action: ActionConfig
    tokens: TokenIds
    model_dir: Path


def num_layers_override():
    """Depth limit shared by vision, LM and expert (LM == expert), for fast bring-up runs."""
    value = os.environ.get("ALPAMAYO_NUM_LAYERS")
    if value is None or value == "":
        return None
    layers = int(value)
    if layers < 1:
        raise ValueError(f"ALPAMAYO_NUM_LAYERS must be >= 1, got {layers}")
    return layers


# The snapshot every measured number in README.md was taken at, so a new upload on the hub cannot silently move them.
# A commit hash: a branch or tag would follow the hub.
MODEL_REVISION = "b92b6aa326bd3e2235db28f248ad5a30b5890e64"


def resolve_model_dir() -> Path:
    """The `nvidia/Alpamayo2-Edge` snapshot at `MODEL_REVISION`, or at `ALPAMAYO_REVISION` when that is set."""
    from huggingface_hub import snapshot_download

    revision = os.environ.get("ALPAMAYO_REVISION") or MODEL_REVISION
    return Path(snapshot_download("nvidia/Alpamayo2-Edge", revision=revision))


def _text_config(raw: dict, layers: int) -> TextConfig:
    return TextConfig(
        hidden=raw["hidden_size"],
        layers=layers,
        mlp=raw["intermediate_size"],
        heads=raw["num_attention_heads"],
        kv_heads=raw["num_key_value_heads"],
        head_dim=raw["head_dim"],
        eps=raw["rms_norm_eps"],
        vocab=raw["vocab_size"],
        rope_theta=float(raw["rope_parameters"]["rope_theta"]),
        mrope_section=tuple(raw["rope_parameters"]["mrope_section"]),
    )


# `action_space_cfg` fields only the official encoding of trajectories into actions reads, which inference does not
# run. A field in neither this set nor `ActionConfig` is a new upstream setting and fails `load_config`.
_ENCODING_ONLY_FIELDS = {
    "accel_bounds",
    "curvature_bounds",
    "a_lambda",
    "a_ridge",
    "kappa_lambda",
    "kappa_ridge",
    "theta_lambda",
    "theta_ridge",
}


def _action_config(raw: dict) -> ActionConfig:
    expert = raw["expert_config"]
    in_proj = expert["action_in_proj_cfg"]
    space = {k: v for k, v in expert["action_space_cfg"].items() if k not in {"_target_", *_ENCODING_ONLY_FIELDS}}
    known = {f.name for f in fields(ActionConfig)}
    unknown = set(space) - known
    if unknown:
        raise ValueError(f"unhandled action_space_cfg fields: {sorted(unknown)}")
    return ActionConfig(
        fourier_feats=in_proj["num_fourier_feats"],
        max_freq=in_proj["max_freq"],
        in_proj_hidden=in_proj["hidden_size"],
        in_proj_layers=in_proj["num_enc_layers"],
        int_method=expert["diffusion_cfg"]["int_method"],
        use_classifier_free_guidance=expert["diffusion_cfg"]["use_classifier_free_guidance"],
        # Upstream's default when the checkpoint leaves it out.
        expert_non_causal_attention=expert.get("expert_non_causal_attention", True),
        **space,
    )


def validate_supported(cfg: Alpamayo2EdgeConfig) -> None:
    """Rejects checkpoint settings that the TT path does not implement.

    Raises:
        ValueError: The flow is guided or not Euler, the expert attends causally, the vision MLP is not tanh GELU,
            the expert cannot read the LM's KV cache layer for layer, the action tokens are not whole tiles of the
            cache, or the text EOS is the CoT anchor.
    """
    acfg = cfg.action
    if acfg.use_classifier_free_guidance or acfg.int_method != "euler":
        raise ValueError("Alpamayo2Edge inference is unguided Euler flow matching")
    if not acfg.expert_non_causal_attention:
        raise ValueError("only the non-causal action expert is implemented")
    if cfg.vision.hidden_act != "gelu_pytorch_tanh":
        raise ValueError(
            f"only the tanh-approximated GELU is implemented in the vision MLP, got {cfg.vision.hidden_act}"
        )
    for name in ("layers", "kv_heads", "head_dim"):
        if getattr(cfg.text, name) != getattr(cfg.expert, name):
            raise ValueError(f"LM and expert must share KV-cache geometry ({name})")
    # The expert writes its action rows into the cache with fill_cache, a whole tile at a time.
    if acfg.n_waypoints % 32 != 0:
        raise ValueError(f"the action token count must be a multiple of 32, got {acfg.n_waypoints}")
    # The CoT sampling bans the text EOS, so the CoT can only end at the anchor.
    if cfg.tokens.eos == cfg.tokens.future_start:
        raise ValueError("the text EOS is the CoT anchor")


def load_config(model_dir: Path) -> Alpamayo2EdgeConfig:
    """The checkpoint's config with the `ALPAMAYO_NUM_LAYERS` override, checked by `validate_supported`."""
    model_dir = Path(model_dir)
    with open(model_dir / "config.json") as f:
        raw = json.load(f)

    vlm = raw["vlm_config"]
    vis = vlm["vision_config"]
    llm = vlm["text_config"]
    expert = raw["expert_config"]
    expert_dims = expert["expert_update_cfg"]
    ids = raw["traj_ids"]

    override = num_layers_override()

    def pick(full: int) -> int:
        if override is not None and override > full:
            raise ValueError(f"ALPAMAYO_NUM_LAYERS={override} is deeper than the checkpoint's {full}-layer stack")
        return full if override is None else override

    vision_layers = pick(vis["num_hidden_layers"])
    text_layers = pick(llm["num_hidden_layers"])
    expert_layers = pick(expert_dims["num_hidden_layers"])

    # The expert's llm_config is overridden by expert_update_cfg for the fields it lists.
    expert_raw = {**expert["llm_config"], **{k: v for k, v in expert_dims.items() if k != "num_hidden_layers"}}

    cfg = Alpamayo2EdgeConfig(
        vision=VisionConfig(
            hidden=vis["hidden_size"],
            layers=vision_layers,
            heads=vis["num_attention_heads"],
            mlp=vis["intermediate_size"],
            patch=vis["patch_size"],
            merge=vis["spatial_merge_size"],
            eps=vis["layer_norm_eps"],
            hidden_act=vis["hidden_act"],
        ),
        projector=ProjectorConfig(hidden=vlm["projector_hidden_size"], out=llm["hidden_size"]),
        text=_text_config(llm, text_layers),
        expert=_text_config(expert_raw, expert_layers),
        action=_action_config(raw),
        tokens=TokenIds(
            future_start=ids["future_start"],
            future_id0=ids["future_id0"],
            history_id0=ids["history_id0"],
            history_vocab=raw["history_vocab_size"],
            future_vocab=raw["future_vocab_size"],
            image=vlm["image_token_id"],
            eos=llm["eos_token_id"],
        ),
        model_dir=model_dir,
    )
    validate_supported(cfg)
    return cfg
