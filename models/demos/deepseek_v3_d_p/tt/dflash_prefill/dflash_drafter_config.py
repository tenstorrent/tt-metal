# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Config for the DFlash *drafters* whose context KV the prefill path builds.

Two attention modes:

* ``"gqa"`` (default): Kimi-K2.6/K2.7-DFlash and RadixArk's Kimi-K3-DSpark. Values are from the HF
  checkout ``Kimi-K2.6-DFlash/config.json`` (architecture ``DFlashDraftModel``, a Qwen3-style GQA model).
  Prefill writes separate K and V caches per kv-head. See issue #49586.
* ``"mla"``: ``lightseekorg/kimi-k3-dflash2`` (``DFlash2DraftModel``, ``attention_mode: mla``) and
  Inferact's ``Kimi-K3-DSpark`` (``K3DSparkModel``), the two drafters tt-blaze decodes with MLA
  (``blaze/models/dflash/k3_mla_blaze_config.py``). Prefill writes ONE latent cache row per token,
  ``[kv_a_layernorm(c_kv) | rope(k_pe)]`` (512 + 64 = 576), which serves as both K and V.

Every default here is checkpoint-specific (dims, target-layer taps, rope) — do NOT reuse for another
drafter without re-deriving from its own ``config.json``. :func:`kimi_k3_dflash2_mla_config` is the
K3 DFlash2 preset (tests, and the fallback for keys an MLA checkpoint config omits).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

ATTENTION_MODES = ("gqa", "mla")

# HF architecture names of the MLA drafters (see the module docstring).
MLA_ARCHITECTURES = ("DFlash2DraftModel", "K3DSparkModel")


def yarn_get_mscale(scale: float, mscale: float) -> float:
    """DeepSeek / TorchSpec YaRN amplitude ``0.1 * mscale * ln(scale) + 1`` (1 when scale <= 1)."""
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


@dataclass(frozen=True)
class DFlashDrafterConfig:
    hidden_size: int = 7168
    head_dim: int = 128
    num_attention_heads: int = 64
    num_key_value_heads: int = 8  # GQA
    num_hidden_layers: int = 6  # draft layers
    # Verifier layers this drafter attaches to. None = the checkpoint config did not declare it: this field
    # exists ONLY to be cross-checked against the loaded verifier, so it must never default to a value that
    # would satisfy that check (61 is Kimi-K2.x's own depth, i.e. exactly the answer being verified). None is
    # falsy, so the build guard (`assert num_target_layers`) rejects a checkpoint that omits the key.
    num_target_layers: int | None = None
    base_model: str | None = None
    rms_norm_eps: float = 1e-5
    initializer_range: float = 0.02  # std for random-weight tests (config.json initializer_range)
    block_size: int = 8  # speculative block (decode-time)
    context_len: int = 4096  # spec-decode KV window
    mask_token_id: int = 163838
    # residual-stream taps of the 61-layer verifier (0-indexed layer OUTPUTS) whose hiddens
    # are concatenated (in this order) into the FC context feature.
    target_layer_ids: tuple[int, ...] = (1, 12, 24, 35, 47, 58)
    # deepseek_yarn rope (config.json rope_parameters) — identical params to the Kimi target,
    # but applied to the FULL head_dim (128) in Qwen3 half-split style, not the MLA 64-dim pe.
    rope_theta: float = 50000.0
    rope_factor: float = 64.0
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    rope_orig_max_pos: int = 4096
    rope_mscale: float = 1.0
    rope_mscale_all_dim: float = 1.0
    rope_convention: str = "interleaved"
    # Kimi-K3-DSpark (architectures DSparkDraftModel): the DFlash context-KV path plus its yarn cos/sin amplitude.
    is_dspark: bool = False
    # "gqa" (K/V caches per kv-head) or "mla" (one 576-wide latent cache). See the module docstring.
    attention_mode: str = "gqa"
    # MLA only: c_kv width and the rotated k_pe width of kv_a_proj_with_mqa's output.
    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 64
    # Per-draft-layer sliding window (None = full attention), parsed from checkpoint `layer_types` +
    # `sliding_window`. Empty for GQA configs or legacy presets that don't declare per-layer windows.
    layer_sliding_windows: tuple[int | None, ...] = ()

    def __post_init__(self):
        if self.attention_mode not in ATTENTION_MODES:
            raise ValueError(f"attention_mode {self.attention_mode!r} must be one of {ATTENTION_MODES}")
        taps = self.target_layer_ids
        if not taps or any(type(t) is not int or t < 0 for t in taps):
            raise ValueError(f"target_layer_ids must be a non-empty sequence of nonnegative integers, got {taps}")
        if len(set(taps)) != len(taps):
            raise ValueError(f"target_layer_ids must be unique, got {taps}")
        if self.num_target_layers is not None and max(taps) >= self.num_target_layers:
            raise ValueError(f"target_layer_ids must be within [0, {self.num_target_layers}), got {taps}")
        if self.layer_sliding_windows and len(self.layer_sliding_windows) != self.num_hidden_layers:
            raise ValueError(
                f"layer_sliding_windows length {len(self.layer_sliding_windows)} != "
                f"num_hidden_layers {self.num_hidden_layers}"
            )

    @property
    def is_mla(self) -> bool:
        return self.attention_mode == "mla"

    @property
    def uniform_sliding_window(self) -> int | None:
        """Shared sliding window (tokens) when every draft layer uses the same sliding window, else None."""
        if (
            self.layer_sliding_windows
            and all(w is not None and w > 0 for w in self.layer_sliding_windows)
            and len(set(self.layer_sliding_windows)) == 1
        ):
            return int(self.layer_sliding_windows[0])
        return None

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim  # 8 * 128 = 1024

    @property
    def latent_dim(self) -> int:
        """MLA cache row width: normed c_kv then roped k_pe (512 + 64 = 576)."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def rope_dim(self) -> int:
        """Width the rope table rotates: the whole GQA head (Qwen3), or MLA's k_pe slice only."""
        return self.qk_rope_head_dim if self.is_mla else self.head_dim

    @property
    def rope_yarn_amplitude(self) -> float:
        """``m(factor, mscale) / m(factor, mscale_all_dim)``: the cos/sin scale TorchSpec's YaRN (and blaze's
        ``mla_golden.yarn_inv_freq``) bakes in. ``mla/rope.py``'s tables are pure rotations, so a non-unit
        amplitude has to be folded into the weights that feed RoPE (RoPE is linear). 1.0 for both K3 MLA
        drafters (mscale == mscale_all_dim == 1)."""
        return yarn_get_mscale(self.rope_factor, self.rope_mscale) / yarn_get_mscale(
            self.rope_factor, self.rope_mscale_all_dim
        )

    @property
    def target_feature_size(self) -> int:
        return len(self.target_layer_ids) * self.hidden_size  # 6 * 7168 = 43008

    def validate_fc_shape(self, shape) -> None:
        """The checkpoint stores one full hidden-width column block per tap, in checkpoint order."""
        expected = (self.hidden_size, self.target_feature_size)
        if tuple(shape) != expected:
            raise ValueError(f"fc.weight shape {tuple(shape)} must be {expected} for {len(self.target_layer_ids)} taps")

    @staticmethod
    def hf_attention_mode(c) -> str:
        """``"mla"`` when the HF config declares an MLA drafter, else ``"gqa"``.

        Checked in order: an explicit ``attention_mode`` (top level or under ``dflash_config``), a known MLA
        architecture name, then the presence of ``kv_lora_rank`` (only MLA configs carry it)."""
        dfc = dict(getattr(c, "dflash_config", None) or {})
        mode = getattr(c, "attention_mode", None) or dfc.get("attention_mode")
        if mode is not None:
            mode = str(mode).lower()
            if mode not in ATTENTION_MODES:
                raise ValueError(f"drafter config attention_mode {mode!r} is not one of {ATTENTION_MODES}")
            return mode
        if any(a in MLA_ARCHITECTURES for a in (getattr(c, "architectures", None) or ())):
            return "mla"
        return "mla" if getattr(c, "kv_lora_rank", None) is not None else "gqa"

    @classmethod
    def from_hf_config(cls, c) -> "DFlashDrafterConfig":
        """Build the device drafter config from an already-loaded HF config object."""
        if cls.hf_attention_mode(c) == "mla":
            return cls._from_hf_config_mla(c)
        rs = dict(getattr(c, "rope_scaling", None) or getattr(c, "rope_parameters", None) or {})
        dfc = dict(getattr(c, "dflash_config", None) or {})
        d = cls()  # defaults fill anything the checkpoint config omits
        return cls(
            hidden_size=c.hidden_size,
            head_dim=getattr(c, "head_dim", c.hidden_size // c.num_attention_heads),
            num_attention_heads=c.num_attention_heads,
            num_key_value_heads=c.num_key_value_heads,
            num_hidden_layers=c.num_hidden_layers,
            # Top-level key in the drafter's config.json (61 for Kimi-K2.x), NOT under dflash_config. It is
            # the drafter's own declaration of which verifier it attaches to, so the runtime cross-checks it
            # against the verifier's num_hidden_layers before building. Absent -> None (the fail-closed default).
            num_target_layers=(int(v) if (v := getattr(c, "num_target_layers", None)) is not None else None),
            rms_norm_eps=c.rms_norm_eps,
            target_layer_ids=tuple(dfc.get("target_layer_ids", d.target_layer_ids)),
            rope_theta=float(rs.get("rope_theta") or getattr(c, "rope_theta", None) or d.rope_theta),
            rope_factor=float(rs.get("factor", d.rope_factor)),
            rope_beta_fast=float(rs.get("beta_fast", d.rope_beta_fast)),
            rope_beta_slow=float(rs.get("beta_slow", d.rope_beta_slow)),
            rope_orig_max_pos=int(rs.get("original_max_position_embeddings", d.rope_orig_max_pos)),
            rope_mscale=float(rs.get("mscale", d.rope_mscale)),
            rope_mscale_all_dim=float(rs.get("mscale_all_dim", d.rope_mscale_all_dim)),
            is_dspark="DSparkDraftModel" in (getattr(c, "architectures", None) or ()),
        )

    @classmethod
    def _from_hf_config_mla(cls, c) -> "DFlashDrafterConfig":
        """MLA drafter (K3 / K3.1 DFlash2, Inferact DSpark). Verified against the released
        ``RadixArk/Kimi-K3.1-Dflash2-Preview/config.json``: taps, block and mask token sit under
        ``dflash_config``, MLA widths and ``num_target_layers`` at the top level, and YaRN under
        ``rope_scaling`` / ``rope_parameters``.

        Require the tap list and the attention window policy. They determine which layers contribute
        and whether migration exports a Snapshot or full-history KV. Log other preset defaults."""
        from loguru import logger

        rs = dict(getattr(c, "rope_scaling", None) or getattr(c, "rope_parameters", None) or {})
        dfc = dict(getattr(c, "dflash_config", None) or {})
        d = kimi_k3_dflash2_mla_config()
        fallback_fields: list[str] = []

        def get(name, default):
            v = getattr(c, name, None)
            if v is None:
                fallback_fields.append(name)
                return default
            return v

        def get_rs(name, default):
            if name not in rs or rs[name] is None:
                fallback_fields.append(f"rope.{name}")
                return default
            return rs[name]

        taps = dfc.get("target_layer_ids", getattr(c, "target_layer_ids", None))
        if not taps:
            raise ValueError(
                "MLA drafter config.json must declare non-empty `target_layer_ids` (under `dflash_config` or "
                "at top level); refusing to fall back to the K3 preset taps"
            )
        rope_theta = rs.get("rope_theta") or getattr(c, "rope_theta", None)
        if rope_theta is None:
            fallback_fields.append("rope_theta")
            rope_theta = d.rope_theta
        num_layers = int(get("num_hidden_layers", d.num_hidden_layers))
        raw_layer_types = getattr(c, "layer_types", None)
        raw_sliding_window = getattr(c, "sliding_window", None)
        if raw_layer_types is not None:
            if len(raw_layer_types) != num_layers:
                raise ValueError(
                    f"MLA drafter config layer_types length {len(raw_layer_types)} != num_hidden_layers {num_layers}"
                )
            windows: list[int | None] = []
            for idx, lt in enumerate(raw_layer_types):
                if lt == "sliding_attention":
                    if raw_sliding_window is None or int(raw_sliding_window) <= 0:
                        raise ValueError(
                            f"MLA drafter layer {idx} declares 'sliding_attention' but sliding_window="
                            f"{raw_sliding_window!r} is missing or non-positive"
                        )
                    windows.append(int(raw_sliding_window))
                elif lt == "full_attention":
                    windows.append(None)
                else:
                    raise ValueError(
                        f"MLA drafter layer {idx} has unknown layer_type {lt!r} "
                        "(expected 'sliding_attention' or 'full_attention')"
                    )
            layer_sliding_windows = tuple(windows)
        elif raw_sliding_window is not None:
            if int(raw_sliding_window) <= 0:
                raise ValueError(f"MLA drafter sliding_window={raw_sliding_window!r} must be positive")
            layer_sliding_windows = (int(raw_sliding_window),) * num_layers
        else:
            raise ValueError("MLA drafter config.json must declare layer_types or sliding_window")
        sliding_vals = [w for w in layer_sliding_windows if w is not None]
        context_len = max(sliding_vals) if sliding_vals else d.context_len
        cfg = cls(
            attention_mode="mla",
            base_model=getattr(c, "base_model", None),
            hidden_size=int(get("hidden_size", d.hidden_size)),
            head_dim=int(get("v_head_dim", d.head_dim)),
            num_attention_heads=int(get("num_attention_heads", d.num_attention_heads)),
            # MLA caches ONE latent head; num_key_value_heads (if present) describes the un-absorbed form.
            num_key_value_heads=1,
            num_hidden_layers=num_layers,
            num_target_layers=(int(v) if (v := getattr(c, "num_target_layers", None)) is not None else None),
            rms_norm_eps=float(get("rms_norm_eps", d.rms_norm_eps)),
            block_size=int(dfc["block_size"] if dfc.get("block_size") is not None else get("block_size", d.block_size)),
            context_len=context_len,
            mask_token_id=int(
                dfc["mask_token_id"] if dfc.get("mask_token_id") is not None else get("mask_token_id", d.mask_token_id)
            ),
            target_layer_ids=tuple(taps),
            rope_theta=float(rope_theta),
            rope_factor=float(get_rs("factor", d.rope_factor)),
            rope_beta_fast=float(get_rs("beta_fast", d.rope_beta_fast)),
            rope_beta_slow=float(get_rs("beta_slow", d.rope_beta_slow)),
            rope_orig_max_pos=int(get_rs("original_max_position_embeddings", d.rope_orig_max_pos)),
            rope_mscale=float(get_rs("mscale", d.rope_mscale)),
            rope_mscale_all_dim=float(get_rs("mscale_all_dim", d.rope_mscale_all_dim)),
            kv_lora_rank=int(get("kv_lora_rank", d.kv_lora_rank)),
            qk_rope_head_dim=int(get("qk_rope_head_dim", d.qk_rope_head_dim)),
            layer_sliding_windows=layer_sliding_windows,
        )
        if fallback_fields:
            logger.warning(
                f"MLA drafter config fell back to K3 DFlash2 preset defaults for missing fields: "
                f"{', '.join(fallback_fields)}"
            )
        return cfg

    @classmethod
    def from_pretrained(cls, path: str) -> "DFlashDrafterConfig":
        """Read the declared MLA window policy before AutoConfig can synthesize layer_types."""
        from transformers import AutoConfig, PretrainedConfig

        raw, _ = PretrainedConfig.get_config_dict(path)
        config = SimpleNamespace(**raw)
        if cls.hf_attention_mode(config) == "mla":
            return cls.from_hf_config(config)
        return cls.from_hf_config(AutoConfig.from_pretrained(path, trust_remote_code=True))


def kimi_k3_dflash2_mla_config(**overrides) -> DFlashDrafterConfig:
    """Kimi-K3 ``lightseekorg/kimi-k3-dflash2`` preset (synthetic tests and fallback for omitted keys):
    five MLA layers (layers 0-3 sliding 4096, layer 4 full), five taps 19/37/66/78/90, 64 heads, block 8,
    YaRN theta 50000 / factor 32 / original 32768 / mscale 1.

    For Kimi-K3.1 (``RadixArk/Kimi-K3.1-Dflash2-Preview``: six taps 7/23/51/67/83/91, 96 heads, all five
    layers sliding 1024), see :func:`kimi_k3_1_dflash2_mla_config` (and production always parses the
    checkpoint's ``config.json`` via :meth:`DFlashDrafterConfig.from_pretrained`)."""
    cfg = DFlashDrafterConfig(
        attention_mode="mla",
        hidden_size=7168,
        head_dim=128,  # v_head_dim; unused by the prefill context path
        num_attention_heads=64,
        num_key_value_heads=1,
        num_hidden_layers=5,
        num_target_layers=93,
        rms_norm_eps=1e-5,
        block_size=8,
        context_len=4096,  # sliding window of K3 draft layers 0-3; layer 4 is full
        mask_token_id=163592,
        target_layer_ids=(19, 37, 66, 78, 90),
        rope_theta=50000.0,
        rope_factor=32.0,
        rope_beta_fast=32.0,
        rope_beta_slow=1.0,
        rope_orig_max_pos=32768,
        rope_mscale=1.0,
        rope_mscale_all_dim=1.0,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        layer_sliding_windows=(4096, 4096, 4096, 4096, None),
    )
    if "num_hidden_layers" in overrides and "layer_sliding_windows" not in overrides:
        overrides = {**overrides, "layer_sliding_windows": ()}
    return replace(cfg, **overrides) if overrides else cfg


def kimi_k3_1_dflash2_mla_config(**overrides) -> DFlashDrafterConfig:
    """``RadixArk/Kimi-K3.1-Dflash2-Preview`` preset (matches blaze ``kimi_k31_dflash2_mla.model_config.json``):
    five MLA layers all attending a 1024-token sliding window, 96 heads, six taps 7/23/51/67/83/91 of the
    93-layer Kimi-K3.1-Pro verifier, YaRN theta 50000 / factor 32 / original 32768 / mscale 1."""
    n_layers = overrides.get("num_hidden_layers", 5)
    defaults = dict(
        num_attention_heads=96,
        block_size=5,
        context_len=1024,
        mask_token_id=163824,
        target_layer_ids=(7, 23, 51, 67, 83, 91),
        layer_sliding_windows=(1024,) * n_layers,
    )
    return kimi_k3_dflash2_mla_config(**(defaults | overrides))
