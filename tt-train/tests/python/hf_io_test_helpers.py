# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared synthetic HuggingFace checkpoint fixtures and assertion helpers for Qwen3, NanoGPT, and DeepSeek HF I/O tests."""

from __future__ import annotations

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
import ttnn
from ttml.common.utils import build_causal_mask
from ttml.models import WeightTyingType
from ttml.models.deepseek import DeepSeekConfig
from ttml.models.nanogpt import NanoGPTConfig
from ttml.models.qwen3 import Qwen3Config

# Shared BF16 logit parity bounds against transformers float32 reference (a broken RoPE/Conv1D/QK-norm/KV mapping
# exceeds hundreds of ULP; DeepSeek uses 2x for MLA + sigmoid top-k MoE routing sensitivity).
LOGITS_MAX_ULP = 32.0
LOGITS_P99_ULP = 8.0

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

QWEN3_LOGITS_MAX_ULP = LOGITS_MAX_ULP
QWEN3_LOGITS_P99_ULP = LOGITS_P99_ULP


def hf_qwen3(directory, tied: bool, bias: bool = False):
    """Save a small random ``Qwen3ForCausalLM`` into *directory* in bf16; return a prompt and HF's float32 logits."""
    torch = pytest.importorskip("torch")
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
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(torch.rand_like(param) + 0.5)  # distinct gains, so a misordered norm shows
            else:
                param.copy_(torch.randn_like(param) * QWEN3_HIDDEN**-0.5)
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()
    ids = np.random.default_rng(7).integers(0, QWEN3_VOCAB, (1, QWEN3_SEQ))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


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

GPT2_LOGITS_MAX_ULP = LOGITS_MAX_ULP
GPT2_LOGITS_P99_ULP = LOGITS_P99_ULP


def hf_gpt2(directory, tied: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Save a small random ``GPT2LMHeadModel`` into *directory* in bf16; return a prompt and HF's float32 logits.

    Uses Llama-style init (norm gains in [0.5, 1.5], weights scaled by ``GPT2_EMBD**-0.5``) so Q/K swaps and Conv1D
    transpose errors both stand out sharply above the BF16 ULP bound.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    config = transformers.GPT2Config(
        n_embd=GPT2_EMBD,
        n_head=GPT2_HEADS,
        n_layer=GPT2_LAYERS,
        vocab_size=GPT2_VOCAB,
        n_positions=GPT2_POSITIONS,
        tie_word_embeddings=tied,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith((".ln_1.weight", ".ln_2.weight", ".ln_f.weight")):
                param.copy_(torch.rand_like(param) + 0.5)
            else:
                param.copy_(torch.randn_like(param) * GPT2_EMBD**-0.5)
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()
    ids = np.random.default_rng(7).integers(0, GPT2_VOCAB, (1, GPT2_POSITIONS))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


def ttml_nanogpt_config(
    tied: bool = True,
    block_size: int = GPT2_POSITIONS,
    bias: bool = True,
    positional_embedding_type: str = "trainable",
) -> NanoGPTConfig:
    return NanoGPTConfig(
        vocab_size=GPT2_VOCAB,
        block_size=block_size,
        n_embd=GPT2_EMBD,
        n_layer=GPT2_LAYERS,
        n_head=GPT2_HEADS,
        dropout=0.0,
        bias=bias,
        positional_embedding_type=positional_embedding_type,
        weight_tying=WeightTyingType.Enabled if tied else WeightTyingType.Disabled,
    )


# ---------------------------------------------------------------------------
# DeepSeek-V3 test dimensions & fixtures
# ---------------------------------------------------------------------------

DEEPSEEK_DIM = 64
DEEPSEEK_INTER_DIM = 128
DEEPSEEK_MOE_INTER_DIM = 64
DEEPSEEK_LAYERS = 2
DEEPSEEK_DENSE_LAYERS = 1
DEEPSEEK_HEADS = 4
DEEPSEEK_ROUTED_EXPERTS = 4
DEEPSEEK_SHARED_EXPERTS = 1
DEEPSEEK_ACTIVATED_EXPERTS = 2
DEEPSEEK_EXPERT_GROUPS = 2
DEEPSEEK_LIMITED_GROUPS = 1
DEEPSEEK_KV_LORA_RANK = 32
DEEPSEEK_QK_NOPE_DIM = 32
DEEPSEEK_QK_ROPE_DIM = 32
DEEPSEEK_V_HEAD_DIM = 32
DEEPSEEK_VOCAB = 120  # not a multiple of 32: tok_emb and head are tile-padded to 128 rows
DEEPSEEK_SEQ = 32
DEEPSEEK_ROPE_THETA = 10000.0
DEEPSEEK_ROUTE_SCALE = 2.5

# BF16 logit parity bounds against transformers float32 reference. Set to 2x the dense-model bound (32/8) for MLA +
# sigmoid top-k MoE routing sensitivity; zeroing e_score_correction_bias or swapping experts exceeds the bound.
DEEPSEEK_LOGITS_MAX_ULP = 2.0 * LOGITS_MAX_ULP
DEEPSEEK_LOGITS_P99_ULP = 2.0 * LOGITS_P99_ULP


def hf_deepseek(directory, *, q_lora_rank: int = 32, expert_bias_f32: bool = False):
    """Save a small random ``DeepseekV3ForCausalLM`` into *directory* in bf16; return a prompt and HF's fp32 logits.

    When *expert_bias_f32* is True, keeps ``e_score_correction_bias`` as float32 on disk (matching HF's
    ``_keep_in_fp32_modules_strict`` re-save behavior).
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    config = transformers.DeepseekV3Config(
        vocab_size=DEEPSEEK_VOCAB,
        hidden_size=DEEPSEEK_DIM,
        intermediate_size=DEEPSEEK_INTER_DIM,
        moe_intermediate_size=DEEPSEEK_MOE_INTER_DIM,
        num_hidden_layers=DEEPSEEK_LAYERS,
        first_k_dense_replace=DEEPSEEK_DENSE_LAYERS,
        num_attention_heads=DEEPSEEK_HEADS,
        num_key_value_heads=DEEPSEEK_HEADS,
        n_routed_experts=DEEPSEEK_ROUTED_EXPERTS,
        n_shared_experts=DEEPSEEK_SHARED_EXPERTS,
        num_experts_per_tok=DEEPSEEK_ACTIVATED_EXPERTS,
        n_group=DEEPSEEK_EXPERT_GROUPS,
        topk_group=DEEPSEEK_LIMITED_GROUPS,
        routed_scaling_factor=DEEPSEEK_ROUTE_SCALE,
        norm_topk_prob=True,
        q_lora_rank=q_lora_rank if q_lora_rank > 0 else None,
        kv_lora_rank=DEEPSEEK_KV_LORA_RANK,
        qk_nope_head_dim=DEEPSEEK_QK_NOPE_DIM,
        qk_rope_head_dim=DEEPSEEK_QK_ROPE_DIM,
        v_head_dim=DEEPSEEK_V_HEAD_DIM,
        max_position_embeddings=4096,
        rope_theta=DEEPSEEK_ROPE_THETA,
        rope_interleave=True,
        rope_scaling=None,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    # Seed 7 with 2x gate scale keeps every token's MoE group-routing margin >= 0.08 (>10 BF16 ULPs) so BF16 rounding
    # cannot flip group selection while exercising both expert groups and preserving negative-control sensitivity.
    torch.manual_seed(7)
    model = transformers.DeepseekV3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(torch.rand_like(param) + 0.5)
            elif name.endswith("mlp.gate.weight"):
                param.copy_(torch.randn_like(param) * (2.0 * DEEPSEEK_DIM**-0.5))
            else:
                param.copy_(torch.randn_like(param) * DEEPSEEK_DIM**-0.5)
        for name, buf in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                # Non-zero distinct biases large enough to flip top-k routing if omitted or misordered.
                buf.copy_(torch.linspace(0.15, -0.15, buf.numel()))
    model.to(torch.bfloat16)
    if expert_bias_f32:
        with torch.no_grad():
            for name, buf in model.named_buffers():
                if name.endswith("e_score_correction_bias"):
                    # Keep in float32 with values that exercise F32 -> BF16 rounding on load.
                    buf.data = torch.linspace(0.1501, -0.1499, buf.numel(), dtype=torch.float32)
    model.save_pretrained(directory)
    model.float()
    ids = np.random.default_rng(7).integers(0, DEEPSEEK_VOCAB, (1, DEEPSEEK_SEQ))

    # Pin the >= 0.08 group-routing margin so any future transformers init change fails loudly here.
    min_margins: list[float] = []

    def _check_margin(gate_mod, inputs, _output):
        x = inputs[0].reshape(-1, gate_mod.weight.shape[1]).float()
        scores = torch.sigmoid(x @ gate_mod.weight.float().T) + gate_mod.e_score_correction_bias.float()
        per_group = scores.view(-1, DEEPSEEK_EXPERT_GROUPS, DEEPSEEK_ROUTED_EXPERTS // DEEPSEEK_EXPERT_GROUPS)
        group_scores = per_group.topk(min(2, per_group.shape[-1]), dim=-1).values.sum(dim=-1)
        sorted_groups = group_scores.sort(dim=-1, descending=True).values
        margin = float((sorted_groups[:, 0] - sorted_groups[:, 1]).min().item())
        min_margins.append(margin)

    handles = [
        layer.mlp.gate.register_forward_hook(_check_margin) for layer in model.model.layers[DEEPSEEK_DENSE_LAYERS:]
    ]
    try:
        with torch.no_grad():
            logits = model(torch.from_numpy(ids)).logits[0].numpy()
    finally:
        for handle in handles:
            handle.remove()
    assert min_margins and min(min_margins) >= 0.08, (
        f"hf_deepseek MoE group-routing margin {min_margins} fell below 0.08; "
        "adjust seed or gate scale so BF16 rounding cannot flip top-k group selection"
    )
    return ids, logits


def ttml_deepseek_config(
    *,
    moe_type: str = "sparse_ep",
    q_lora_rank: int = 32,
    use_tp: bool = False,
    n_shared_experts: int = DEEPSEEK_SHARED_EXPERTS,
    moe_axis_name: str | None = None,
) -> DeepSeekConfig:
    return DeepSeekConfig(
        vocab_size=DEEPSEEK_VOCAB,
        dim=DEEPSEEK_DIM,
        inter_dim=DEEPSEEK_INTER_DIM,
        moe_inter_dim=DEEPSEEK_MOE_INTER_DIM,
        n_layers=DEEPSEEK_LAYERS,
        n_dense_layers=DEEPSEEK_DENSE_LAYERS,
        n_heads=DEEPSEEK_HEADS,
        n_routed_experts=DEEPSEEK_ROUTED_EXPERTS,
        n_shared_experts=n_shared_experts,
        n_activated_experts=DEEPSEEK_ACTIVATED_EXPERTS,
        n_expert_groups=DEEPSEEK_EXPERT_GROUPS,
        n_limited_groups=DEEPSEEK_LIMITED_GROUPS,
        score_func="sigmoid",
        route_scale=DEEPSEEK_ROUTE_SCALE,
        moe_type=moe_type,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=DEEPSEEK_KV_LORA_RANK,
        qk_nope_head_dim=DEEPSEEK_QK_NOPE_DIM,
        qk_rope_head_dim=DEEPSEEK_QK_ROPE_DIM,
        v_head_dim=DEEPSEEK_V_HEAD_DIM,
        max_seq_len=DEEPSEEK_SEQ,
        rope_theta=DEEPSEEK_ROPE_THETA,
        rms_norm_eps=1e-6,
        use_tp=use_tp,
        moe_axis_name=moe_axis_name,
    )


# ---------------------------------------------------------------------------
# Shared test assertion & fake-DCP metadata helpers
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


def assert_hf_reloaded_matches(model_cls, export_dir, source_dir, **from_pretrained_kwargs) -> None:
    """Reload *export_dir* and *source_dir* via ``from_pretrained`` and assert bit-identical state dicts."""
    torch = pytest.importorskip("torch")

    reloaded = model_cls.from_pretrained(str(export_dir), **from_pretrained_kwargs)
    original = model_cls.from_pretrained(str(source_dir), **from_pretrained_kwargs)
    reloaded_sd = reloaded.state_dict()
    original_sd = original.state_dict()
    assert reloaded_sd.keys() == original_sd.keys()
    for name, expected in original_sd.items():
        assert torch.equal(reloaded_sd[name], expected), f"mismatch on {name}"


def ttml_causal_logits(model, ids: np.ndarray, seq_len: int, vocab: int, *, use_mask: bool = True) -> np.ndarray:
    """Run a single-device TTML eval forward pass and return ``(seq_len, vocab)`` float32 logits."""
    model.eval()
    tokens = ttml.autograd.Tensor.from_numpy(
        ids.astype(np.uint32).reshape(1, 1, 1, seq_len),
        ttnn.Layout.ROW_MAJOR,
        ttnn.DataType.UINT32,
    )
    mask = build_causal_mask(seq_len, device=True) if use_mask else None
    logits = model(tokens, mask)
    got = logits.to_numpy(ttnn.DataType.FLOAT32).reshape(seq_len, -1)[:, :vocab]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return got


def make_fake_tensor_info(
    key: str,
    shape: tuple[int, ...],
    *,
    dtype: str = "F32",
    role: str = "param",
    live_keys: tuple[str, ...] | None = None,
) -> dcp.TensorInfo:
    """Build a replicated host-side ``dcp.TensorInfo`` for device-free ``formats.hf`` tests."""
    label = dcp.Label.normalized([dcp.Placement.replicate()], [1], [(0,)], rank=len(shape))
    prefixed = key if key.startswith("model/") else f"model/{key}"
    return dcp.TensorInfo(
        key=prefixed,
        role=role,
        dtype=dtype,
        layout="TILE",
        label=label,
        local_shape=shape,
        transform=dcp.Identity(),
        live_keys=(prefixed,) if live_keys is None else live_keys,
        tp_split=(1,) * len(shape),
    )


def make_fake_dcp_entry(
    key: str,
    shape: tuple[int, ...],
    *,
    dtype: str = "F32",
    role: str = "param",
    live_keys: tuple[str, ...] | None = None,
    chunks: list[dcp.Chunk] | None = None,
) -> dcp.Entry:
    """Build a replicated ``dcp.Entry`` whose *key* is already full (e.g. ``"model/M/w"`` or ``"optimizer/..."``)."""
    label = dcp.Label.normalized([dcp.Placement.replicate()], [1], [(0,)], rank=len(shape))
    return dcp.Entry(
        key=key,
        role=role,
        dtype=dtype,
        layout="TILE",
        global_shape=shape,
        canonical_shape=shape,
        transform=dcp.Identity(),
        label=label,
        tp_split=(1,) * len(shape),
        chunks=[] if chunks is None else chunks,
        live_keys=(key,) if live_keys is None else live_keys,
    )
