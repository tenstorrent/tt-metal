# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""RoPE of Qwen3.8-Flash-Next: plain or static YaRN, as HF Qwen4ExpTextRotaryEmbedding computes it.

The served config extends the context with YaRN (factor 4, from 262,144 to 1,048,576 positions) through vLLM's
--hf-overrides. YaRN applies to every request, short or long: it changes inv_freq (dims above the correction range
are divided by the factor, the range itself is blended by a linear ramp) and multiplies cos and sin by
attention_scaling = 0.1 ln(factor) + 1. The scaling acts on the rotated dims only (rope_dim of head_dim); it is
baked into the tables and must not be folded into the SDPA scale.

The correction range is the one the GPU references ran with: vLLM computes it from 4 x
original_max_position_embeddings, HF from original_max_position_embeddings (run_config.MROPE_POSITIONS_FACTOR_ENV).
vLLM does so only for parameters with an mrope_section (the served override has one); without it both use HF's range.
Everything else is HF's computation, so the HF references of the tests take the range through hf_rope_config.

Precision, as HF: fp32 positions times fp32 inv_freq, cos / sin in fp32, times attention_scaling, then bf16. The
fp32 angle error at position 1,048,575 is about 0.02 rad; the GPU references carry the same error, so the angles
stay fp32 (not fp64, and never bf16).

Text positions only: for text the three M-RoPE streams (T, H, W) are equal, so the interleaved M-RoPE layout is the
identity and the tables are indexed by one position.

The tables replace the shared qwen36 rope_tp.rot_mats_prefill / rot_mats_decode (plain RoPE) for Flash-Next;
apply_partial_rope_prefill / _decode are unchanged.
"""
import copy
import json
import math
from dataclasses import dataclass, field

import torch

import ttnn

# QWEN38_HF_OVERRIDES: same JSON as vLLM's --hf-overrides; applies the served RoPE config to runs without vLLM.
from models.demos.qwen38_flash_next.tt.run_config import (
    HF_OVERRIDES_ENV,
    HF_OVERRIDES_NONE,
    hf_overrides,
    mrope_positions_factor,
    run_hf_overrides,
)

ROPE_TYPES = ("default", "yarn")
# Positions per chunk of the fp32 table computation (bounds the transient host memory at 1M positions).
_TABLE_CHUNK = 1 << 16


def _merge(base, updates):
    """Recursive dict update, as vLLM applies a nested --hf-overrides dict to the config."""
    out = dict(base)
    for k, v in updates.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _apply_overrides(rope_parameters, raw):
    """rope_parameters with the --hf-overrides JSON raw applied. Only {"text_config": {"rope_parameters": {...}}} is
    supported: other keys would be silently ignored, so they raise."""
    overrides = json.loads(raw)
    if set(overrides) != {"text_config"} or set(overrides["text_config"]) != {"rope_parameters"}:
        raise ValueError(f"{HF_OVERRIDES_ENV} supports only text_config.rope_parameters, got {raw}")
    return _merge(rope_parameters, overrides["text_config"]["rope_parameters"])


def rope_parameters_from_env(rope_parameters):
    """The checkpoint's rope_parameters with an explicitly set QWEN38_HF_OVERRIDES applied; None when it is unset or
    'none'. Checked against the hf_config vLLM passes (a set variable must agree with it)."""
    raw = hf_overrides()
    if raw is None or raw.strip().lower() == HF_OVERRIDES_NONE:
        return None
    return _apply_overrides(rope_parameters, raw)


def rope_parameters_without_vllm(rope_parameters):
    """The RoPE a run without vLLM (bench, demo, tests, HF references) uses -> (rope_parameters or None, source):
    QWEN38_HF_OVERRIDES when set, else the model card's YaRN that the server runs (run_config.run_hf_overrides);
    None with QWEN38_HF_OVERRIDES=none (config.json's RoPE)."""
    raw, source = run_hf_overrides()
    return (None if raw is None else _apply_overrides(rope_parameters, raw)), source


def yarn_correction_range(dim, theta, beta_fast, beta_slow, max_position, truncate=True):
    """HF _compute_yarn_parameters.find_correction_range: dims below low keep the plain frequency, dims above high are
    divided by the factor."""

    def correction_dim(rotations):
        return dim * math.log(max_position / (rotations * 2 * math.pi)) / (2 * math.log(theta))

    low, high = correction_dim(beta_fast), correction_dim(beta_slow)
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    return max(low, 0), min(high, dim - 1)


def hf_rope_config(text_config, positions_factor=None):
    """text_config as the transformers RoPE code must see it to compute the served inv_freq: for YaRN a copy whose
    original_max_position_embeddings is positions_factor times the override's (None: the run's,
    run_config.mrope_positions_factor), the position count the correction range is computed from. With the explicit
    factor of the override that field sets nothing else: the interpolated frequencies and the attention scaling come
    from the factor. YaRN parameters without an mrope_section always take the count once (positions_factor does not
    apply). Plain RoPE: text_config itself."""
    params = text_config.rope_parameters
    if params.get("rope_type", "default") != "yarn":
        return text_config
    if params.get("factor") is None or params.get("original_max_position_embeddings") is None:
        raise ValueError(f"YaRN needs factor and original_max_position_embeddings, got {params}")
    if "mrope_section" not in params:
        # vLLM enlarges the count only in its M-RoPE embedding, which it builds for parameters with an mrope_section;
        # a YaRN config without one gets its ordinary YaRN embedding, whose range is HF's.
        positions_factor = 1
    elif positions_factor is None:
        positions_factor = mrope_positions_factor()
    assert positions_factor >= 1, f"positions_factor {positions_factor}"
    cfg = copy.deepcopy(text_config)
    correction = params["original_max_position_embeddings"] * positions_factor
    cfg.rope_parameters = {**params, "original_max_position_embeddings": correction}
    return cfg


@dataclass(frozen=True)
class RopeConfig:
    rope_type: str  # "default" or "yarn"
    dim: int  # rotated leading dims of each head (head_dim * partial_rotary_factor)
    theta: float
    attention_scaling: float  # multiplies cos and sin (1.0 for default)
    factor: float = 1.0
    original_max_position: int | None = None  # YaRN: the checkpoint's trained context
    correction_max_position: int | None = None  # YaRN: the length the correction range is computed from
    correction_range: tuple[int, int] | None = None
    inv_freq: torch.Tensor = field(default=None, compare=False, repr=False)  # fp32 [dim / 2]

    @classmethod
    def from_text_config(cls, text_config, positions_factor=None):
        """inv_freq and attention_scaling of text_config.rope_parameters, from the transformers RoPE init functions
        (with their defaults: beta_fast 32, beta_slow 1, truncate, attention_factor from the factor).

        positions_factor: YaRN only. The correction range is computed from positions_factor x
        original_max_position_embeddings: 4 as vLLM's MRotaryEmbedding (1,048,576: range (16, 24)), 1 as HF (262,144:
        range (14, 22)); inv_freq differs in dims 15-23. None: the run's (run_config.mrope_positions_factor)."""
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        params = text_config.rope_parameters
        rope_type = params.get("rope_type", "default")
        if rope_type not in ROPE_TYPES:
            raise ValueError(f"rope_type {rope_type!r} is not supported (only {ROPE_TYPES})")
        theta = params["rope_theta"]
        head_dim = getattr(text_config, "head_dim", None) or text_config.hidden_size // text_config.num_attention_heads
        dim = int(head_dim * params.get("partial_rotary_factor", 1.0))
        if rope_type == "default":
            # HF Qwen4ExpTextRotaryEmbedding.compute_default_rope_parameters.
            inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
            return cls("default", dim, theta, 1.0, inv_freq=inv_freq)

        cfg = hf_rope_config(text_config, positions_factor)
        original = params["original_max_position_embeddings"]
        correction = cfg.rope_parameters["original_max_position_embeddings"]
        inv_freq, attention_scaling = ROPE_INIT_FUNCTIONS["yarn"](cfg)
        correction_range = yarn_correction_range(
            dim,
            theta,
            params.get("beta_fast") or 32,
            params.get("beta_slow") or 1,
            correction,
            params.get("truncate", True),
        )
        return cls(
            "yarn",
            dim,
            theta,
            float(attention_scaling),
            factor=float(params["factor"]),
            original_max_position=original,
            correction_max_position=correction,
            correction_range=correction_range,
            inv_freq=inv_freq.float(),
        )

    @property
    def max_position(self):
        """Positions the config covers: original x factor with YaRN, None (the checkpoint's limit) without."""
        return None if self.rope_type == "default" else int(self.original_max_position * self.factor)

    def describe(self):
        if self.rope_type == "default":
            return f"rope_type=default theta={self.theta:g} dim={self.dim} mscale=1"
        return (
            f"rope_type=yarn factor={self.factor:g} original_max_position={self.original_max_position} "
            f"correction_max_position={self.correction_max_position} (low, high)={self.correction_range} "
            f"mscale={self.attention_scaling:.7f} theta={self.theta:g} dim={self.dim}"
        )


def cos_sin(rope: RopeConfig, positions):
    """fp32 (cos, sin) [N, dim] at the given positions, in HF's op order (pos.float() * inv_freq, cos / sin,
    * attention_scaling; the two halves are equal)."""
    freqs = torch.as_tensor(positions).float()[:, None] * rope.inv_freq.float()
    cos = freqs.cos() * rope.attention_scaling
    sin = freqs.sin() * rope.attention_scaling
    return torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)


class RopeTables:
    """bf16 cos / sin of every position below max_seq_len, computed once on host (fp32, then bf16); prefill, decode
    and the QSA indexer slice them by position and upload the rows they need."""

    def __init__(self, rope: RopeConfig, max_seq_len):
        self.rope = rope
        self.max_seq_len = max_seq_len
        self.cos = torch.empty(max_seq_len, rope.dim, dtype=torch.bfloat16)
        self.sin = torch.empty(max_seq_len, rope.dim, dtype=torch.bfloat16)
        for start in range(0, max_seq_len, _TABLE_CHUNK):
            stop = min(start + _TABLE_CHUNK, max_seq_len)
            cos, sin = cos_sin(rope, torch.arange(start, stop))
            self.cos[start:stop] = cos.to(torch.bfloat16)
            self.sin[start:stop] = sin.to(torch.bfloat16)

    @property
    def dim(self):
        return self.rope.dim

    def host(self, positions):
        """bf16 (cos, sin) [N, dim] at the given positions (any order, e.g. every ratio-th for the QSA blocks)."""
        positions = torch.as_tensor(positions, dtype=torch.long).flatten()
        if positions.numel() and (positions.min() < 0 or positions.max() >= self.max_seq_len):
            raise ValueError(f"positions [{positions.min()}, {positions.max()}] outside [0, {self.max_seq_len})")
        return self.cos[positions], self.sin[positions]

    def device_table(self, mesh):
        """The whole table on every chip, bf16 ROW_MAJOR [1, 1, max_seq_len, 2 * dim]: row p = [cos(p) | sin(p)], the
        rows of host(p). A decode step looks up its positions in it (ttnn.embedding) instead of uploading cos / sin;
        the lookup copies the rows, so the values are exactly host's. max_seq_len * dim * 4 bytes per chip (64 MiB at
        262,144 positions, 256 MiB at 1M with the 64 rotated dims)."""
        return ttnn.from_torch(
            torch.cat((self.cos, self.sin), dim=-1)[None, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def _put(self, mesh, t, shape):
        return ttnn.from_torch(
            t.reshape(shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def rows(self, mesh, positions):
        """Replicated (cos, sin) [1, 1, N, dim] at the given positions (the prefill layout)."""
        cos, sin = self.host(positions)
        shape = (1, 1, cos.shape[0], self.dim)
        return self._put(mesh, cos, shape), self._put(mesh, sin, shape)

    def prefill(self, mesh, length, start=0):
        """Replicated (cos, sin) [1, 1, length, dim] of positions start .. start + length - 1."""
        return self.rows(mesh, torch.arange(start, start + length))

    def decode(self, mesh, positions):
        """Replicated (cos, sin) [1, B, 1, dim] at the per-user positions [B] (apply_partial_rope_decode's layout)."""
        cos, sin = self.host(positions)
        shape = (1, cos.shape[0], 1, self.dim)
        return self._put(mesh, cos, shape), self._put(mesh, sin, shape)
