# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests that pin ``MLAReference``'s SSMax and LeRoPE to HuggingFace's Mistral Large 4. No device, no ttnn.

``MLAReference`` is what the device tests of these two features compare against, so it is compared here with
``MistralLarge4TextAttention.forward`` written out in its expanded form (per-head keys and values, every token
visible, i.e. dense causal attention as the device tests run it), around HF's own three position-dependent pieces:
the rotary embedding (YaRN frequencies times ``exp(alpha)``), the interleaved rotation and the softmax scaling.

Those pieces come from one of two sources, both run by every test:

  * ``hf``: the classes of ``transformers.models.mistral_large4``. The repository's pinned transformers does not
    have that model, so these rows skip there; they run in an environment with a transformers that does
    (``PYTHONPATH=<repo> <venv>/bin/python -m pytest --noconftest -c /dev/null <this file>``).
  * ``transcribed``: their text copied below, on top of transformers' own YaRN function. One test shows the
    copies return what the classes return, bit for bit, where the classes exist.
"""

import importlib
import types

import pytest
import torch
from transformers.modeling_rope_utils import _compute_yarn_parameters

from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.reference.mla_reference import MLAReference

ROPE_LAYER, NOPE_LAYER = 2, 3
HIDDEN, HEADS, SEQ = 96, 4, 40
QK, ROPE, V, LATENT = 128, 64, 128, 512  # the checkpoint's qk_head_dim, qk_rope_head_dim, v_head_dim, kv_lora_rank
MAX_REL_ERROR = 1e-4  # fp32, same math in a different order
# First positions of the compared window: the start, a second 2560-token chunk, and the model's last positions,
# where the fastest pairs' float32 angles are multiples of 1/16 rad or coarser.
STARTS = (0, 2560, 1_048_576 - SEQ)


def _config():
    config = mistral_large_4_hf_config()
    config.hidden_size = HIDDEN
    config.num_attention_heads = HEADS
    config.attention_dropout = 0.0
    generator = torch.Generator().manual_seed(3)
    # The checkpoint's alpha spans -0.35 .. 0.93.
    config.lerope_alpha = (torch.rand(ROPE // 2, generator=generator) * 1.3 - 0.35).tolist()
    return config


def _weights(layer):
    """HF shapes of one layer's attention. The SSMax values span the checkpoint's (scale -0.08 .. 0.17, bias
    0.9 .. 1.2), so the factor differs by head and changes sign of slope across heads."""
    rope = ROPE if layer == ROPE_LAYER else 0
    generator = torch.Generator().manual_seed(7 + layer)

    def linear(out_features, in_features, std=0.1):
        return torch.randn(out_features, in_features, generator=generator) * std

    return {
        "q_proj.weight": linear(HEADS * QK, HIDDEN),
        "kv_a_proj_with_mqa.weight": linear(LATENT + rope, HIDDEN),
        "kv_a_layernorm.weight": torch.rand(LATENT, generator=generator) + 0.5,
        "kv_b_proj.weight": linear(HEADS * (QK - rope + V), LATENT),
        "o_proj.weight": linear(HIDDEN, HEADS * V),
        "softmax_scaling.scale": torch.rand(HEADS, generator=generator) * 0.25 - 0.08,
        "softmax_scaling.bias": torch.rand(HEADS, generator=generator) * 0.3 + 0.9,
    }


def _hidden():
    return torch.randn(1, SEQ, HIDDEN, generator=torch.Generator().manual_seed(11))


# ---------------------------------------------------------------------------------------------------
# HF's position-dependent pieces, from transformers or transcribed.
# ---------------------------------------------------------------------------------------------------
def _yarn_config(config):
    """What transformers' YaRN function reads, from the fields of the in-tree config."""
    rope_scaling = config.rope_scaling
    return types.SimpleNamespace(
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": config.rope_theta,
            "factor": rope_scaling["factor"],
            "original_max_position_embeddings": rope_scaling["original_max_position_embeddings"],
            "beta_fast": rope_scaling["beta_fast"],
            "beta_slow": rope_scaling["beta_slow"],
            "attention_factor": 1.0,
        },
        head_dim=config.qk_rope_head_dim,  # MistralLarge4TextConfig points head_dim at the rope slice
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        max_position_embeddings=config.max_position_embeddings,
        standardize_rope_params=lambda: None,
    )


class _Transcribed:
    """modeling_mistral_large4.py, transformers main f65e834c383: MistralLarge4TextRotaryEmbedding.forward,
    apply_rotary_pos_emb_interleave and MistralLarge4TextSoftmaxScaling.forward."""

    def __init__(self, config, weights):
        self.inv_freq, self.attention_scaling = _compute_yarn_parameters(_yarn_config(config))
        self.alpha = torch.tensor(config.lerope_alpha, dtype=torch.float32)
        self.scale, self.bias = weights["softmax_scaling.scale"], weights["softmax_scaling.bias"]

    def cos_sin(self, x, position_ids):
        scaled_inv_freq = self.inv_freq.to(dtype=torch.float) * self.alpha.to(dtype=torch.float).exp()
        freqs = position_ids[..., None].float() * scaled_inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    @staticmethod
    def rotate(q, k, cos, sin, unsqueeze_dim=1):
        cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        q1, q2 = q[..., 0::2], q[..., 1::2]
        q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        k1, k2 = k[..., 0::2], k[..., 1::2]
        k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        return q_embed, k_embed

    def ssmax(self, query_states, position_ids):
        log_pos = (position_ids + 1).float().log()  # convert to float to avoid overflow
        log_pos, scale, bias = (x.to(query_states.dtype) for x in (log_pos, self.scale, self.bias))
        scale = scale[None, :, None] * log_pos[:, None, :] + bias[None, :, None]
        return query_states * scale.unsqueeze(-1)


class _FromTransformers:
    """The classes themselves."""

    def __init__(self, config, weights):
        hf = importlib.import_module("transformers.models.mistral_large4.modeling_mistral_large4")
        text_config = importlib.import_module(
            "transformers.models.mistral_large4.configuration_mistral_large4"
        ).MistralLarge4TextConfig(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            max_position_embeddings=config.max_position_embeddings,
            rope_parameters=_yarn_config(config).rope_parameters,
        )
        self._rotary = hf.MistralLarge4TextRotaryEmbedding(text_config)
        self._scaling = hf.MistralLarge4TextSoftmaxScaling(config.num_attention_heads)
        with torch.no_grad():
            self._rotary.alpha.copy_(torch.tensor(config.lerope_alpha))
            self._scaling.scale.copy_(weights["softmax_scaling.scale"])
            self._scaling.bias.copy_(weights["softmax_scaling.bias"])
        self.rotate = hf.apply_rotary_pos_emb_interleave

    def cos_sin(self, x, position_ids):
        with torch.no_grad():
            return self._rotary(x, position_ids)

    def ssmax(self, query_states, position_ids):
        with torch.no_grad():
            return self._scaling(query_states, position_ids, head_dim_first=True)


def _has_hf_mistral_large4():
    try:
        importlib.import_module("transformers.models.mistral_large4.modeling_mistral_large4")
    except ImportError:
        return False
    return True


@pytest.fixture(params=["hf", "transcribed"])
def pieces(request):
    if request.param == "transcribed":
        return _Transcribed
    if not _has_hf_mistral_large4():
        pytest.skip("this transformers has no mistral_large4 (see the module docstring)")
    return _FromTransformers


# ---------------------------------------------------------------------------------------------------
# MistralLarge4TextAttention.forward, expanded keys and values, dense causal.
# ---------------------------------------------------------------------------------------------------
def _hf_attention(pieces, layer, weights, hidden, position_ids, rms_norm_eps, *, ssmax=True):
    seq = hidden.shape[1]
    rope = ROPE if layer == ROPE_LAYER else 0
    nope = QK - rope
    q = (hidden @ weights["q_proj.weight"].T).view(1, seq, HEADS, QK).transpose(1, 2)
    q_pass, q_rot = torch.split(q, [nope, rope], dim=-1)
    compressed = hidden @ weights["kv_a_proj_with_mqa.weight"].T
    kv_pass, k_rot = torch.split(compressed, [LATENT, rope], dim=-1)
    k_pass = (
        kv_pass * torch.rsqrt(kv_pass.pow(2).mean(-1, keepdim=True) + rms_norm_eps) * weights["kv_a_layernorm.weight"]
    )
    k_rot = k_rot.view(1, 1, seq, rope)
    if rope:
        cos, sin = pieces.cos_sin(hidden, position_ids)
        q_rot, k_rot = pieces.rotate(q_rot, k_rot, cos, sin)
    query = torch.cat((q_pass, q_rot), dim=-1)
    if ssmax:
        query = pieces.ssmax(query, position_ids)
    kv = (k_pass @ weights["kv_b_proj.weight"].T).view(1, seq, HEADS, nope + V).transpose(1, 2)
    k_nope, values = torch.split(kv, [nope, V], dim=-1)
    keys = torch.cat((k_nope, k_rot.expand(-1, HEADS, -1, -1)), dim=-1)
    scores = query @ keys.transpose(-1, -2) * QK**-0.5
    scores = scores.masked_fill(torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1), float("-inf"))
    out = torch.softmax(scores, dim=-1) @ values
    return out.transpose(1, 2).reshape(1, seq, HEADS * V) @ weights["o_proj.weight"].T


def _reference_output(config, layer, weights, hidden, position_ids):
    reference = MLAReference(config, layer_idx=layer).eval()
    reference.attention.load_state_dict(weights)
    with torch.no_grad():
        out, _, _ = reference(hidden, position_ids=position_ids)
    return out


def _rel_error(actual, expected):
    return ((actual - expected).norm() / expected.norm()).item()


def _positions(start):
    return (start + torch.arange(SEQ))[None]


@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("layer", [ROPE_LAYER, NOPE_LAYER], ids=["rope_layer", "nope_layer"])
def test_reference_is_hf_attention_with_ssmax_and_lerope(pieces, layer, start):
    config, weights, hidden = _config(), _weights(layer), _hidden()
    expected = _hf_attention(pieces(config, weights), layer, weights, hidden, _positions(start), config.rms_norm_eps)
    assert _rel_error(_reference_output(config, layer, weights, hidden, _positions(start)), expected) < MAX_REL_ERROR


@pytest.mark.parametrize("start", STARTS[1:])
@pytest.mark.parametrize(
    "fault",
    ["scale_dropped", "bias_dropped", "position_offset_dropped", "alpha_ignored", "alpha_wrong_pair"],
)
def test_the_comparison_detects_a_wrong_reference(pieces, fault, start):
    """Each fault moves the reference's output away from HF's by far more than the bound above: the comparison
    would not pass a reference that lacked the feature."""
    config, weights, hidden = _config(), _weights(ROPE_LAYER), _hidden()
    expected = _hf_attention(
        pieces(config, weights), ROPE_LAYER, weights, hidden, _positions(start), config.rms_norm_eps
    )
    faulty_weights, positions = dict(weights), _positions(start)
    if fault == "scale_dropped":  # the factor is the bias alone, no ln(pos + 1) term
        faulty_weights["softmax_scaling.scale"] = torch.zeros(HEADS)
    elif fault == "bias_dropped":
        faulty_weights["softmax_scaling.bias"] = torch.zeros(HEADS)
    elif fault == "position_offset_dropped":  # the window treated as the first tokens of the sequence
        positions = _positions(0)
    elif fault == "alpha_ignored":
        config.lerope_alpha = [0.0] * (ROPE // 2)
    elif fault == "alpha_wrong_pair":  # one pair's alpha off by 0.05
        config.lerope_alpha = [config.lerope_alpha[0] + 0.05] + config.lerope_alpha[1:]
    assert _rel_error(_reference_output(config, ROPE_LAYER, faulty_weights, hidden, positions), expected) > 0.01


def test_ssmax_changes_the_output_it_is_tested_on():
    """Without SSMax HF's own output is elsewhere, so the tests above do compare a scaled attention."""
    config, weights, hidden = _config(), _weights(ROPE_LAYER), _hidden()
    hf = _Transcribed(config, weights)
    scaled = _hf_attention(hf, ROPE_LAYER, weights, hidden, _positions(2560), config.rms_norm_eps)
    unscaled = _hf_attention(hf, ROPE_LAYER, weights, hidden, _positions(2560), config.rms_norm_eps, ssmax=False)
    assert _rel_error(unscaled, scaled) > 0.01


def test_transcribed_pieces_are_the_transformers_classes():
    if not _has_hf_mistral_large4():
        pytest.skip("this transformers has no mistral_large4 (see the module docstring)")
    config, weights, hidden = _config(), _weights(ROPE_LAYER), _hidden()
    hf, copied = _FromTransformers(config, weights), _Transcribed(config, weights)
    generator = torch.Generator().manual_seed(5)
    q_rot = torch.randn(1, HEADS, SEQ, ROPE, generator=generator)
    k_rot = torch.randn(1, 1, SEQ, ROPE, generator=generator)
    query = torch.randn(1, HEADS, SEQ, QK, generator=generator)
    for start in STARTS:
        position_ids = _positions(start)
        cos_sin = hf.cos_sin(hidden, position_ids)
        for ours, theirs in zip(copied.cos_sin(hidden, position_ids), cos_sin):
            assert torch.equal(ours, theirs)
        for ours, theirs in zip(copied.rotate(q_rot, k_rot, *cos_sin), hf.rotate(q_rot, k_rot, *cos_sin)):
            assert torch.equal(ours, theirs)
        assert torch.equal(copied.ssmax(query, position_ids), hf.ssmax(query, position_ids))
