# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge vision tower, projector, language model, action expert and prompt settings, read from
the HF config.

Shared by the PyTorch reference and the TTNN model.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_channels: int = 3
    patch_size: int = 16
    num_patches: int = 256
    spatial_merge_size: int = 2
    layer_norm_eps: float = 1e-6
    # Not in the HF config; the HF projector hard-codes it.
    projector_layer_norm_eps: float = 1e-6
    projector_hidden_size: int = 11520
    text_hidden_size: int = 2048

    @classmethod
    def from_hf_config(cls, config: dict, num_hidden_layers: int | None = None) -> "VisionConfig":
        vlm = config["vlm_config"]
        vision = vlm["vision_config"]
        assert vision["hidden_act"] == "gelu_pytorch_tanh", vision["hidden_act"]
        assert (
            num_hidden_layers is None or 1 <= num_hidden_layers <= vision["num_hidden_layers"]
        ), f"num_hidden_layers must be 1..{vision['num_hidden_layers']}, got {num_hidden_layers}"
        return cls(
            hidden_size=vision["hidden_size"],
            intermediate_size=vision["intermediate_size"],
            num_hidden_layers=vision["num_hidden_layers"] if num_hidden_layers is None else num_hidden_layers,
            num_attention_heads=vision["num_attention_heads"],
            num_channels=vision["num_channels"],
            patch_size=vision["patch_size"],
            num_patches=vision["num_patches"],
            spatial_merge_size=vision["spatial_merge_size"],
            layer_norm_eps=vision["layer_norm_eps"],
            projector_hidden_size=vlm["projector_hidden_size"],
            text_hidden_size=vlm["text_config"]["hidden_size"],
        )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def patches_per_token(self) -> int:
        """Patches the projector merges into one image token."""
        return self.spatial_merge_size**2


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int = 2048
    intermediate_size: int = 9216
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1e8
    # Rotary frequency pairs driven by the temporal, height and width position, interleaved T, H, W.
    mrope_section: tuple[int, int, int] = (24, 20, 20)
    vocab_size: int = 135168

    @classmethod
    def from_hf_config(cls, config: dict, num_hidden_layers: int | None = None) -> "TextConfig":
        return cls._from_text_config(config["vlm_config"]["text_config"], num_hidden_layers)

    @classmethod
    def expert_from_hf_config(cls, config: dict, num_hidden_layers: int | None = None) -> "TextConfig":
        """The action expert's decoder: the language model's architecture, narrower, with as many layers;
        layer i reads the language model's layer i KV cache, so the KV head geometry is the same."""
        expert = cls._from_text_config(config["expert_config"]["llm_config"], num_hidden_layers)
        language_model = cls.from_hf_config(config, num_hidden_layers)
        for field in ("num_hidden_layers", "num_key_value_heads", "head_dim"):
            assert getattr(expert, field) == getattr(language_model, field), f"the expert's {field} differs"
        return expert

    @classmethod
    def _from_text_config(cls, text: dict, num_hidden_layers: int | None) -> "TextConfig":
        assert text["hidden_act"] == "relu2", text["hidden_act"]
        assert not text["attention_bias"] and not text["mlp_bias"], "the TTNN model has no projection biases"
        assert not text["tie_word_embeddings"], "the reference loads lm_head separately"
        rope = text["rope_parameters"]
        assert rope["rope_type"] == "default", rope["rope_type"]
        assert (
            num_hidden_layers is None or 1 <= num_hidden_layers <= text["num_hidden_layers"]
        ), f"num_hidden_layers must be 1..{text['num_hidden_layers']}, got {num_hidden_layers}"
        return cls(
            hidden_size=text["hidden_size"],
            intermediate_size=text["intermediate_size"],
            num_hidden_layers=text["num_hidden_layers"] if num_hidden_layers is None else num_hidden_layers,
            num_attention_heads=text["num_attention_heads"],
            num_key_value_heads=text["num_key_value_heads"],
            head_dim=text["head_dim"],
            rms_norm_eps=text["rms_norm_eps"],
            rope_theta=float(rope["rope_theta"]),
            mrope_section=tuple(rope["mrope_section"]),
            vocab_size=text["vocab_size"],
        )


@dataclass(frozen=True)
class ActionConfig:
    """The action expert's tokens, their input projection and the flow sampler: one token per waypoint,
    an action of ``action_dim`` values each, integrated over ``flow_steps`` Euler steps."""

    n_waypoints: int = 64
    action_dim: int = 2
    fourier_feats: int = 20
    max_freq: float = 100.0
    in_proj_hidden: int = 512
    in_proj_layers: int = 2
    # Not in the HF config: upstream hard-codes the trunk's RMSNorm eps and leaves the output LayerNorm's
    # at PyTorch's default.
    in_proj_norm_eps: float = 1e-5
    in_proj_layer_norm_eps: float = 1e-5
    flow_steps: int = 10

    @classmethod
    def from_hf_config(cls, config: dict) -> "ActionConfig":
        expert = config["expert_config"]
        assert expert[
            "expert_non_causal_attention"
        ], "the expert attends to its tokens and the cache without a causal mask"
        flow = expert["diffusion_cfg"]
        assert flow["int_method"] == "euler", flow["int_method"]
        assert not flow["use_classifier_free_guidance"], "the expert runs one velocity per step"
        in_proj = expert["action_in_proj_cfg"]
        return cls(
            n_waypoints=expert["action_space_cfg"]["n_waypoints"],
            fourier_feats=in_proj["num_fourier_feats"],
            max_freq=float(in_proj["max_freq"]),
            in_proj_hidden=in_proj["hidden_size"],
            in_proj_layers=in_proj["num_enc_layers"],
            flow_steps=flow.get("num_inference_steps", cls.flow_steps),
        )


@dataclass(frozen=True)
class ActionSpaceConfig:
    """The course-heading unicycle action space the expert's actions decode in: normalized acceleration
    and curvature per ``dt`` step, the speed estimate's smoothing, and the training rig's sideslip
    gradient, which sets only the decoded rotations."""

    accel_mean: float
    accel_std: float
    curvature_mean: float
    curvature_std: float
    dt: float = 0.1
    v_lambda: float = 1e-6
    v_ridge: float = 1e-4
    slip_gradient: float = 2.5e-3

    @classmethod
    def from_hf_config(cls, config: dict) -> "ActionSpaceConfig":
        space = config["expert_config"]["action_space_cfg"]
        assert space["_target_"].endswith("UnicycleAccelCurvatureCourseActionSpace"), space["_target_"]
        return cls(
            accel_mean=space["accel_mean"],
            accel_std=space["accel_std"],
            curvature_mean=space["curvature_mean"],
            curvature_std=space["curvature_std"],
            dt=space["dt"],
            v_lambda=space["v_lambda"],
            v_ridge=space["v_ridge"],
            slip_gradient=space.get("slip_gradient", cls.slip_gradient),
        )


@dataclass(frozen=True)
class PromptConfig:
    """Special tokens, prompt layout and history tokenizer of the driving task."""

    image_token_id: int = 19
    eos_token_id: int = 11
    # Placeholder the ego history tokens replace.
    history_pad_id: int = 135087
    # Trajectory codes: ``history_vocab_size`` history codes and ``future_vocab_size`` future codes,
    # each a contiguous id range from its first id.
    history_first_id: int = 131072
    history_vocab_size: int = 1000
    future_first_id: int = 132072
    future_vocab_size: int = 3000
    # ``<|traj_future_start|>``: the chain of thought ends here and the action expert takes over.
    future_start_id: int = 135084
    tokens_per_history_traj: int = 57
    include_camera_ids: bool = True
    system_prompt: str | None = None
    # Per-step history deltas are binned uniformly between these bounds, per axis.
    history_xyz_min: tuple[float, float, float] = (-4.0, -4.0, -10.0)
    history_xyz_max: tuple[float, float, float] = (4.0, 4.0, 10.0)

    @classmethod
    def from_hf_config(cls, config: dict) -> "PromptConfig":
        assert config.get("frame_label", "relative_time") == "relative_time", config.get("frame_label")
        assert config.get("token_layout", "camera_ts") == "camera_ts", config.get("token_layout")
        assert not config.get("encode_as_video", False), "frames are encoded as images"
        history = config["hist_traj_tokenizer_cfg"]
        # The history ends at the ego origin, the newest pose.
        assert history.get("pad_origin_at_beginning") is False, history
        assert history.get("num_bins", cls.history_vocab_size) == config["history_vocab_size"], history
        ids = config["traj_ids"]
        return cls(
            image_token_id=config["vlm_config"]["image_token_id"],
            eos_token_id=config["vlm_config"]["text_config"]["eos_token_id"],
            history_pad_id=ids["history_pad"],
            history_first_id=ids["history_id0"],
            history_vocab_size=config["history_vocab_size"],
            future_first_id=ids["future_id0"],
            future_vocab_size=config["future_vocab_size"],
            future_start_id=ids["future_start"],
            tokens_per_history_traj=config["tokens_per_history_traj"],
            include_camera_ids=config["include_camera_ids"],
            system_prompt=config.get("system_prompt"),
            history_xyz_min=tuple(history.get("ego_xyz_min", cls.history_xyz_min)),
            history_xyz_max=tuple(history.get("ego_xyz_max", cls.history_xyz_max)),
        )

    @property
    def history_steps(self) -> int:
        # T poses give T - 1 deltas of three tokens each.
        return self.tokens_per_history_traj // 3 + 1
