# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared synthetic HuggingFace checkpoint fixtures and assertion helpers for Qwen3 and NanoGPT HF I/O tests."""

from __future__ import annotations

import numpy as np
import pytest

import ttml
import ttnn
from ttml.common.utils import build_causal_mask
from ttml.models import WeightTyingType
from ttml.models.nanogpt import NanoGPTConfig
from ttml.models.qwen3 import Qwen3Config

# Shared BF16 logit parity bounds against transformers float32 reference (a broken RoPE/Conv1D/QK-norm/KV mapping
# exceeds hundreds of ULP).
LOGITS_MAX_ULP = 32.0
LOGITS_P99_ULP = 8.0


def _save_synthetic_hf(
    directory,
    model_cls,
    config,
    *,
    hidden: int,
    vocab: int,
    seq: int,
    norm_suffixes: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Build a small random HF causal LM, save it in bf16 to *directory*, and return ``(ids, fp32_logits)``."""
    torch = pytest.importorskip("torch")

    torch.manual_seed(0)
    model = model_cls(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(norm_suffixes):
                param.copy_(torch.rand_like(param) + 0.5)  # distinct gains, so a misordered norm shows
            else:
                param.copy_(torch.randn_like(param) * hidden**-0.5)
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()
    ids = np.random.default_rng(7).integers(0, vocab, (1, seq))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


# ---------------------------------------------------------------------------
# Qwen3 test dimensions & fixtures
# ---------------------------------------------------------------------------

QWEN3_HIDDEN = 64
QWEN3_HEADS = 4
QWEN3_KV_HEADS = 2
QWEN3_HEAD_DIM = 32
QWEN3_LAYERS = 2
QWEN3_INTERMEDIATE = 128
QWEN3_VOCAB = 120  # not a multiple of 32: the untied embedding is padded to 128 rows
QWEN3_SEQ = 32
QWEN3_ROPE_THETA = 1_000_000.0


def hf_qwen3(directory, tied: bool, bias: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Save a small random ``Qwen3ForCausalLM`` into *directory* in bf16; return a prompt and HF's float32 logits."""
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        hidden_size=QWEN3_HIDDEN,
        intermediate_size=QWEN3_INTERMEDIATE,
        num_hidden_layers=QWEN3_LAYERS,
        num_attention_heads=QWEN3_HEADS,
        num_key_value_heads=QWEN3_KV_HEADS,
        head_dim=QWEN3_HEAD_DIM,
        vocab_size=QWEN3_VOCAB,
        max_position_embeddings=QWEN3_SEQ,
        attention_bias=bias,
        tie_word_embeddings=tied,
        rope_theta=QWEN3_ROPE_THETA,
    )
    return _save_synthetic_hf(
        directory,
        transformers.Qwen3ForCausalLM,
        config,
        hidden=QWEN3_HIDDEN,
        vocab=QWEN3_VOCAB,
        seq=QWEN3_SEQ,
        norm_suffixes=("norm.weight",),
    )


def ttml_qwen3_config(tied: bool, bias: bool = False) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=QWEN3_HIDDEN,
        intermediate_size=QWEN3_INTERMEDIATE,
        num_hidden_layers=QWEN3_LAYERS,
        num_attention_heads=QWEN3_HEADS,
        num_key_value_heads=QWEN3_KV_HEADS,
        head_dim=QWEN3_HEAD_DIM,
        vocab_size=QWEN3_VOCAB,
        max_position_embeddings=QWEN3_SEQ,
        attention_bias=bias,
        rope_theta=QWEN3_ROPE_THETA,
        weight_tying=WeightTyingType.Enabled if tied else WeightTyingType.Disabled,
    )


# ---------------------------------------------------------------------------
# NanoGPT / GPT-2 test dimensions & fixtures
# ---------------------------------------------------------------------------

GPT2_EMBD = 64
GPT2_HEADS = 2
GPT2_LAYERS = 2
GPT2_VOCAB = 120  # not a multiple of 32: an untied embedding is padded to 128 rows
GPT2_POSITIONS = 64
GPT2_IGNORED_SUFFIXES = (".attn.bias", ".attn.masked_bias")


def hf_gpt2(directory, tied: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Save a small random ``GPT2LMHeadModel`` into *directory* in bf16; return a prompt and HF's float32 logits."""
    transformers = pytest.importorskip("transformers")
    config = transformers.GPT2Config(
        n_embd=GPT2_EMBD,
        n_head=GPT2_HEADS,
        n_layer=GPT2_LAYERS,
        vocab_size=GPT2_VOCAB,
        n_positions=GPT2_POSITIONS,
        n_ctx=GPT2_POSITIONS,
        tie_word_embeddings=tied,
    )
    return _save_synthetic_hf(
        directory,
        transformers.GPT2LMHeadModel,
        config,
        hidden=GPT2_EMBD,
        vocab=GPT2_VOCAB,
        seq=GPT2_POSITIONS,
        norm_suffixes=(".ln_1.weight", ".ln_2.weight", ".ln_f.weight"),
    )


def ttml_nanogpt_config(
    *,
    vocab_size: int = GPT2_VOCAB,
    tied: bool = True,
    block_size: int = GPT2_POSITIONS,
    bias: bool = True,
    positional_embedding_type: str = "trainable",
) -> NanoGPTConfig:
    return NanoGPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_embd=GPT2_EMBD,
        n_layer=GPT2_LAYERS,
        n_head=GPT2_HEADS,
        dropout=0.0,
        bias=bias,
        weight_tying=WeightTyingType.Enabled if tied else WeightTyingType.Disabled,
        positional_embedding_type=positional_embedding_type,
    )


def strip_ignored(tensors: dict[str, np.ndarray], suffixes: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Return *tensors* excluding keys ending with any suffix in *suffixes*."""
    if not suffixes:
        return tensors
    return {k: v for k, v in tensors.items() if not k.endswith(suffixes)}


# ---------------------------------------------------------------------------
# Shared test assertion & snapshot helpers
# ---------------------------------------------------------------------------


def assert_hf_spec_root_contract(model_cls, cfg, anchor_suffix: str, expect_error) -> None:
    """Verify pure-data config, ``resolve_root`` input guards, and explicit/inferred root prefixes on ``hf_spec``."""
    assert not hasattr(cfg, "hf_spec") and not hasattr(cfg, "hf_layout") and not hasattr(cfg, "patch_hf_config")
    with expect_error(TypeError, "iterable of parameter names"):
        model_cls.hf_spec(cfg, f"Root/{anchor_suffix}")
    with expect_error(TypeError, "parameter_names elements must be str"):
        model_cls.hf_spec(cfg, [123])  # type: ignore[list-item]
    with expect_error(ValueError, "non-empty"):
        model_cls.hf_spec(cfg, [""])
    with expect_error(TypeError, "root must be str or None"):
        model_cls.hf_spec(cfg, root=42)  # type: ignore[arg-type]
    with expect_error(ValueError, "non-empty"):
        model_cls.hf_spec(cfg, root="")

    assert f"Custom/{anchor_suffix}" in model_cls.hf_spec(cfg, root="Custom").ttml_names
    assert (
        f"Wrapper/backbone/{anchor_suffix}"
        in model_cls.hf_spec(cfg, [f"Wrapper/backbone/{anchor_suffix}", "Adapter/lora_a"]).ttml_names
    )
    assert f"Explicit/{anchor_suffix}" in model_cls.hf_spec(cfg, [f"Other/{anchor_suffix}"], root="Explicit").ttml_names
    assert callable(model_cls.hf_spec(cfg).patch_hf_config)


def snapshot_params(model) -> dict[str, np.ndarray]:
    """Copy every model parameter to host float32 arrays for before/after failure-atomicity checks."""
    return {name: param.to_numpy(ttnn.DataType.FLOAT32) for name, param in model.parameters().items()}


def assert_params_unchanged(model, before: dict[str, np.ndarray]) -> None:
    """Assert every parameter of *model* still equals its *before* snapshot bit-for-bit."""
    for name, expected in before.items():
        assert np.array_equal(model.parameters()[name].to_numpy(ttnn.DataType.FLOAT32), expected), name


def ttml_causal_logits(model, ids: np.ndarray, seq_len: int, vocab: int, *, composer=None) -> np.ndarray:
    """Run a TTML eval forward pass and return ``(seq_len, vocab)`` float32 logits (gathering via *composer* on a mesh)."""
    model.eval()
    tokens = ttml.autograd.Tensor.from_numpy(
        ids.astype(np.uint32).reshape(1, 1, 1, seq_len),
        ttnn.Layout.ROW_MAJOR,
        ttnn.DataType.UINT32,
    )
    logits = model(tokens, build_causal_mask(seq_len, device=True))
    raw = (
        logits.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
        if composer is not None
        else logits.to_numpy(ttnn.DataType.FLOAT32)
    )
    got = raw.reshape(seq_len, -1)[:, :vocab]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return got
