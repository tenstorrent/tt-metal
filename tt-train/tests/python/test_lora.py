# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for LoRA (Low-Rank Adaptation) module.

Covers:
- LoraConfig dataclass (all fields, defaults, custom values)
- Weight freezing (base model frozen, LoRA adapters trainable)
- LoraLinear injection into target modules
- LoRA adapter shapes (lora_A, lora_B)
- Scaling (standard and rsLoRA)
- Bias trainability
- trainable_modules for selective unfreezing
- Dropout configuration
- Trainable parameter count vs total (parameter efficiency)
- Optimizer state size proportional to LoRA adapters
- Forward pass validity
- Full training step (forward + backward + optimizer)
- Frozen params unchanged after training
- Train/eval mode propagation

Tests exercise both NanoGPT (nanogpt config) and Llama (nanollama config).
"""

import math

import numpy as np
import pytest

import ttnn
import ttml
from lora_test_helpers import (
    SWIGLU_LORA_MAX_REL_L2,
    block_diagonal_mask,
    grad_to_numpy,
    lora_linear_reference_grads,
    swiglu_lora_reference,
)
from ttml.models import RunnerType, WeightTyingType
from ttml.models.llama import Llama, LlamaConfig
from ttml.models.nanogpt import NanoGPTConfig, create_nanogpt
from ttml.modules import AbstractModuleBase, LinearLayer, LoraBlocks, LoraConfig, LoraLinear, LoraModel, RunMode


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def toy_llama_config():
    """Toy Llama config for fast tests (tile-aligned dims)."""
    return LlamaConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
        max_position_embeddings=64,
        rope_theta=10000.0,
        attention_dropout=0.0,
        mlp_dropout=0.0,
        runner_type=RunnerType.Default,
        weight_tying=WeightTyingType.Disabled,
    )


@pytest.fixture
def toy_gpt_config():
    """Toy NanoGPT config for fast tests (tile-aligned dims)."""
    return NanoGPTConfig(
        vocab_size=64,
        block_size=64,
        n_embd=64,
        n_layer=2,
        n_head=2,
        dropout=0.0,
        bias=True,
    )


def _count_trainable_params(model) -> int:
    total = 0
    for _, param in model.parameters().items():
        if param.get_requires_grad():
            n = 1
            for d in param.shape():
                n *= d
            total += n
    return total


def _count_total_params(model) -> int:
    total = 0
    for _, param in model.parameters().items():
        n = 1
        for d in param.shape():
            n *= d
        total += n
    return total


def _count_trainable_tensors(model) -> int:
    return sum(1 for p in model.parameters().values() if p.get_requires_grad())


# =============================================================================
# LoRA Scaling Tests
# =============================================================================


class TestLoraScaling:
    @pytest.mark.parametrize("rank,alpha", [(4, 8.0), (8, 16.0), (16, 32.0), (32, 1.0)])
    def test_standard_scaling(self, rank, alpha):
        config = LoraConfig(rank=rank, alpha=alpha, use_rslora=False)
        linear = LinearLayer(64, 64)
        lora_linear = LoraLinear(linear, config)
        assert lora_linear.scaling == pytest.approx(alpha / rank)

    @pytest.mark.parametrize("rank,alpha", [(4, 8.0), (8, 16.0), (16, 32.0)])
    def test_rslora_scaling(self, rank, alpha):
        config = LoraConfig(rank=rank, alpha=alpha, use_rslora=True)
        linear = LinearLayer(64, 64)
        lora_linear = LoraLinear(linear, config)
        assert lora_linear.scaling == pytest.approx(alpha / math.sqrt(rank))


# =============================================================================
# LoRA Dropout Tests
# =============================================================================


class TestLoraDropout:
    """Test LoRA dropout is stored correctly."""

    @pytest.mark.parametrize("dropout", [0.0, 0.05, 0.1, 0.5])
    def test_dropout_stored(self, dropout):
        config = LoraConfig(rank=4, alpha=8.0, lora_dropout=dropout)
        linear = LinearLayer(64, 64)
        lora_linear = LoraLinear(linear, config)
        assert lora_linear.dropout_prob == dropout


# =============================================================================
# Weight Freezing Tests
# =============================================================================


class TestLoraWeightFreezing:
    """Test that LoRA correctly freezes base model weights and keeps adapters trainable."""

    def test_all_base_params_frozen_llama(self, toy_llama_config):
        model = Llama(toy_llama_config)

        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear", "out_linear"])
        lora_model = LoraModel(model, lora_config)

        for name, param in lora_model.parameters().items():
            if "lora_A" in name or "lora_B" in name:
                assert param.get_requires_grad(), f"LoRA param {name} should be trainable"
            else:
                assert not param.get_requires_grad(), f"Base param {name} should be frozen"

    def test_all_base_params_frozen_nanogpt(self, toy_gpt_config):
        model = create_nanogpt(toy_gpt_config)

        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear", "out_linear"])
        lora_model = LoraModel(model, lora_config)

        for name, param in lora_model.parameters().items():
            if "lora_A" in name or "lora_B" in name:
                assert param.get_requires_grad(), f"LoRA param {name} should be trainable"
            else:
                assert not param.get_requires_grad(), f"Base param {name} should be frozen"


# =============================================================================
# LoRA Injection Tests
# =============================================================================


class TestLoraInjection:
    """Test that LoRA correctly replaces target LinearLayers with LoraLinear."""

    def test_target_modules_replaced_llama(self, toy_llama_config):
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(
            rank=4,
            alpha=8.0,
            target_modules=["qkv_linear", "out_linear"],
        )
        lora_model = LoraModel(model, lora_config)

        for block in lora_model.model.blocks:
            assert isinstance(block.attention.qkv_linear, LoraLinear)
            assert isinstance(block.attention.out_linear, LoraLinear)

    def test_non_target_modules_unchanged_llama(self, toy_llama_config):
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear"])
        lora_model = LoraModel(model, lora_config)

        for block in lora_model.model.blocks:
            assert isinstance(block.attention.qkv_linear, LoraLinear)
            assert isinstance(block.attention.out_linear, LinearLayer)
            assert isinstance(block.mlp.w_gate_up, LinearLayer)
            assert isinstance(block.mlp.w2, LinearLayer)

    def test_target_modules_replaced_nanogpt(self, toy_gpt_config):
        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(
            rank=4,
            alpha=8.0,
            target_modules=["qkv_linear", "out_linear", "fc1", "fc2"],
        )
        lora_model = LoraModel(model, lora_config)

        for block in lora_model.model.blocks:
            assert isinstance(block.attention.qkv_linear, LoraLinear)
            assert isinstance(block.attention.out_linear, LoraLinear)
            assert isinstance(block.mlp.fc1, LoraLinear)
            assert isinstance(block.mlp.fc2, LoraLinear)

    def test_non_target_modules_unchanged_nanogpt(self, toy_gpt_config):
        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear"])
        lora_model = LoraModel(model, lora_config)

        for block in lora_model.model.blocks:
            assert isinstance(block.attention.qkv_linear, LoraLinear)
            assert isinstance(block.attention.out_linear, LinearLayer)
            assert isinstance(block.mlp.fc1, LinearLayer)
            assert isinstance(block.mlp.fc2, LinearLayer)

    def test_empty_target_modules_no_injection(self, toy_llama_config):
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=[])
        lora_model = LoraModel(model, lora_config)

        for name, _ in lora_model.parameters().items():
            assert "lora_A" not in name and "lora_B" not in name

    def test_lora_adapter_shapes_llama(self, toy_llama_config):
        rank = 4
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(rank=rank, alpha=8.0, target_modules=["qkv_linear"])
        lora_model = LoraModel(model, lora_config)

        for block in lora_model.model.blocks:
            ll = block.attention.qkv_linear
            assert isinstance(ll, LoraLinear)
            assert tuple(ll.lora_A.tensor.shape()) == (
                1,
                1,
                rank,
                ll.in_features,
            )
            assert tuple(ll.lora_B.tensor.shape()) == (
                1,
                1,
                ll.out_features,
                rank,
            )

    def test_lora_adapter_shapes_nanogpt(self, toy_gpt_config):
        rank = 4
        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(rank=rank, alpha=8.0, target_modules=["qkv_linear"])
        lora_model = LoraModel(model, lora_config)

        for block in lora_model.model.blocks:
            ll = block.attention.qkv_linear
            assert isinstance(ll, LoraLinear)
            assert tuple(ll.lora_A.tensor.shape()) == (
                1,
                1,
                rank,
                ll.in_features,
            )
            assert tuple(ll.lora_B.tensor.shape()) == (
                1,
                1,
                ll.out_features,
                rank,
            )


# =============================================================================
# Bias Trainability Tests
# =============================================================================


class TestLoraBiasTrainability:
    """Test LoRA bias trainability configuration."""

    def test_bias_frozen_by_default(self, toy_gpt_config):
        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(
            rank=4,
            alpha=8.0,
            target_modules=["qkv_linear", "out_linear"],
            is_bias_trainable=False,
        )
        lora_model = LoraModel(model, lora_config)

        for name, param in lora_model.parameters().items():
            if "bias" in name:
                assert not param.get_requires_grad(), f"Bias {name} should be frozen"

    def test_bias_trainable_when_enabled(self, toy_gpt_config):
        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(
            rank=4,
            alpha=8.0,
            target_modules=["qkv_linear", "out_linear"],
            is_bias_trainable=True,
        )
        lora_model = LoraModel(model, lora_config)

        for block in lora_model.model.blocks:
            qkv = block.attention.qkv_linear
            out = block.attention.out_linear
            if qkv.bias is not None:
                assert qkv.bias.tensor.get_requires_grad()
            if out.bias is not None:
                assert out.bias.tensor.get_requires_grad()


# =============================================================================
# Trainable Modules Tests
# =============================================================================


class TestLoraTrainableModules:
    """Test selective unfreezing via trainable_modules."""

    def test_trainable_modules_unfreezes_params(self, toy_llama_config):
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(
            rank=4,
            alpha=8.0,
            target_modules=["qkv_linear"],
            trainable_modules=["tok_emb"],
        )
        lora_model = LoraModel(model, lora_config)

        tok_emb_found = False
        for name, param in lora_model.parameters().items():
            if "tok_emb" in name:
                assert param.get_requires_grad(), f"tok_emb param {name} should be trainable"
                tok_emb_found = True
        assert tok_emb_found, "Should find tok_emb parameters"

    def test_trainable_modules_unfreezes_params_nanogpt(self, toy_gpt_config):
        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(
            rank=4,
            alpha=8.0,
            target_modules=["qkv_linear"],
            trainable_modules=["tok_emb"],
        )
        lora_model = LoraModel(model, lora_config)

        tok_emb_found = False
        for name, param in lora_model.parameters().items():
            if "tok_emb" in name:
                assert param.get_requires_grad(), f"tok_emb param {name} should be trainable"
                tok_emb_found = True
        assert tok_emb_found


# =============================================================================
# Trainable Parameter Count Tests
# =============================================================================


class TestLoraTrainableParameterCount:
    """Verify trainable parameter count is small and matches LoRA math."""

    def test_exact_trainable_count_llama(self, toy_llama_config):
        """Verify exact trainable parameter count matches LoRA math for Llama."""
        rank = 4
        hidden = toy_llama_config.hidden_size
        num_kv_heads = toy_llama_config.num_key_value_heads
        num_heads = toy_llama_config.num_attention_heads
        head_dim = hidden // num_heads
        kv_dim = num_kv_heads * head_dim * 2

        model = Llama(toy_llama_config)
        lora_config = LoraConfig(
            rank=rank,
            alpha=8.0,
            target_modules=["qkv_linear", "out_linear"],
        )
        lora_model = LoraModel(model, lora_config)

        # Per layer: lora_A + lora_B for each target
        #   qkv_linear: rank*hidden + qkv_dim*rank
        #   out_linear: rank*hidden + hidden*rank
        qkv_dim = hidden + kv_dim
        per_layer = rank * hidden + qkv_dim * rank + rank * hidden + hidden * rank
        expected = per_layer * toy_llama_config.num_hidden_layers
        actual = _count_trainable_params(lora_model)
        assert actual == expected, f"Expected {expected} trainable params, got {actual}"

        total = _count_total_params(lora_model)
        assert total == 133952

    def test_exact_trainable_count_nanogpt(self, toy_gpt_config):
        """Verify exact trainable parameter count for NanoGPT."""
        rank = 4
        embd = toy_gpt_config.n_embd

        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(
            rank=rank,
            alpha=8.0,
            target_modules=["qkv_linear", "out_linear"],
        )
        lora_model = LoraModel(model, lora_config)

        # qkv_linear: in=embd, out=embd*3 -> lora_A: rank*embd, lora_B: (embd*3)*rank
        # out_linear: in=embd, out=embd    -> lora_A: rank*embd, lora_B: embd*rank
        per_layer = rank * embd + (embd * 3) * rank + rank * embd + embd * rank
        expected = per_layer * toy_gpt_config.n_layer
        actual = _count_trainable_params(lora_model)
        assert actual == expected, f"Expected {expected} trainable params, got {actual}"

        total = _count_total_params(lora_model)
        assert total == 115456

    def test_rank_affects_param_count(self, toy_llama_config):
        """Doubling rank should double trainable parameters."""
        model_r4 = Llama(toy_llama_config)
        lora_r4 = LoraModel(
            model_r4,
            LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear"]),
        )
        count_r4 = _count_trainable_params(lora_r4)

        model_r8 = Llama(toy_llama_config)
        lora_r8 = LoraModel(
            model_r8,
            LoraConfig(rank=8, alpha=16.0, target_modules=["qkv_linear"]),
        )
        count_r8 = _count_trainable_params(lora_r8)

        assert count_r8 == count_r4 * 2

    def test_more_targets_more_params(self, toy_llama_config):
        """Targeting more modules should increase trainable parameter count."""
        model1 = Llama(toy_llama_config)
        lora1 = LoraModel(
            model1,
            LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear"]),
        )
        count1 = _count_trainable_params(lora1)

        model3 = Llama(toy_llama_config)
        lora3 = LoraModel(
            model3,
            LoraConfig(
                rank=4,
                alpha=8.0,
                target_modules=["qkv_linear", "out_linear"],
            ),
        )
        count3 = _count_trainable_params(lora3)

        assert count3 > count1


# =============================================================================
# Optimizer State Size Tests
# =============================================================================


class TestLoraOptimizerState:
    """Verify that optimizer state is proportional to LoRA adapters, not full model."""

    def test_optimizer_state_matches_trainable_llama(self, toy_llama_config):
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear", "out_linear"])
        lora_model = LoraModel(model, lora_config)

        trainable_count = _count_trainable_tensors(lora_model)
        total_count = len(lora_model.parameters())
        assert trainable_count < total_count
        assert trainable_count > 0

        adamw_cfg = ttml.optimizers.AdamWConfig.make(0.001, 0.9, 0.999, 1e-8, 0.01)
        optimizer = ttml.optimizers.AdamW(lora_model.parameters(), adamw_cfg)

        state = optimizer.get_state_dict()
        for key, tensors in state.items():
            if isinstance(tensors, list) and len(tensors) > 0:
                assert len(tensors) == trainable_count, (
                    f"State '{key}' has {len(tensors)} entries, "
                    f"expected {trainable_count} (trainable param tensors)"
                )

    def test_optimizer_state_matches_trainable_nanogpt(self, toy_gpt_config):
        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear", "out_linear"])
        lora_model = LoraModel(model, lora_config)

        trainable_count = _count_trainable_tensors(lora_model)
        total_count = len(lora_model.parameters())
        assert trainable_count < total_count

        adamw_cfg = ttml.optimizers.AdamWConfig.make(0.001, 0.9, 0.999, 1e-8, 0.01)
        optimizer = ttml.optimizers.AdamW(lora_model.parameters(), adamw_cfg)

        state = optimizer.get_state_dict()
        for key, tensors in state.items():
            if isinstance(tensors, list) and len(tensors) > 0:
                assert len(tensors) == trainable_count, (
                    f"State '{key}' has {len(tensors)} entries, "
                    f"expected {trainable_count} (trainable param tensors)"
                )


# =============================================================================
# Forward Pass Tests
# =============================================================================


class TestLoraForwardPass:
    """Test LoRA-wrapped models produce valid forward pass outputs."""

    def test_forward_llama(self, toy_llama_config):
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(
            rank=4,
            alpha=8.0,
            target_modules=["qkv_linear", "out_linear"],
        )
        lora_model = LoraModel(model, lora_config)
        lora_model.eval()

        batch_size = 2
        seq_len = toy_llama_config.max_position_embeddings

        tokens = np.random.randint(0, toy_llama_config.vocab_size, size=(batch_size, 1, 1, seq_len)).astype(np.uint32)
        input_tensor = ttml.autograd.Tensor.from_numpy(
            tokens, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
        )

        logits = lora_model(input_tensor, None)
        logits_shape = logits.shape()

        assert len(logits_shape) == 4
        assert logits_shape[0] == batch_size
        assert logits_shape[2] == seq_len
        assert logits_shape[3] == toy_llama_config.vocab_size

        logits_np = logits.to_numpy(ttnn.DataType.FLOAT32)
        assert np.all(np.isfinite(logits_np)), "Logits should be finite"

        ttml.autograd.AutoContext.get_instance().reset_graph()

    def test_forward_nanogpt(self, toy_gpt_config):
        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(
            rank=4,
            alpha=8.0,
            target_modules=["qkv_linear", "out_linear", "fc1", "fc2"],
        )
        lora_model = LoraModel(model, lora_config)
        lora_model.eval()

        batch_size = 2
        seq_len = toy_gpt_config.block_size

        tokens = np.random.randint(0, toy_gpt_config.vocab_size, size=(batch_size, 1, 1, seq_len)).astype(np.uint32)
        input_tensor = ttml.autograd.Tensor.from_numpy(
            tokens, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
        )

        logits = lora_model(input_tensor, None)
        logits_shape = logits.shape()

        assert len(logits_shape) == 4
        assert logits_shape[0] == batch_size
        assert logits_shape[2] == seq_len
        assert logits_shape[3] == toy_gpt_config.vocab_size

        logits_np = logits.to_numpy(ttnn.DataType.FLOAT32)
        assert np.all(np.isfinite(logits_np)), "Logits should be finite"

        ttml.autograd.AutoContext.get_instance().reset_graph()

    def test_forward_with_all_mlp_targets_llama(self, toy_llama_config):
        """LoRA on all linear layers including MLP."""
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(
            rank=4,
            alpha=8.0,
            target_modules=["qkv_linear", "out_linear", "w_gate_up", "w2"],
        )
        lora_model = LoraModel(model, lora_config)
        lora_model.eval()

        batch_size = 2
        seq_len = toy_llama_config.max_position_embeddings

        tokens = np.random.randint(0, toy_llama_config.vocab_size, size=(batch_size, 1, 1, seq_len)).astype(np.uint32)
        input_tensor = ttml.autograd.Tensor.from_numpy(
            tokens, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
        )

        logits = lora_model(input_tensor, None)
        logits_np = logits.to_numpy(ttnn.DataType.FLOAT32)
        assert np.all(np.isfinite(logits_np))

        ttml.autograd.AutoContext.get_instance().reset_graph()


# =============================================================================
# Training Step Tests
# =============================================================================


class TestLoraTrainingStep:
    """Test full training steps (forward + backward + optimizer) with LoRA models."""

    def test_training_step_llama(self, toy_llama_config):
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(
            rank=4,
            alpha=8.0,
            target_modules=["qkv_linear", "out_linear"],
        )
        lora_model = LoraModel(model, lora_config)
        lora_model.train()

        batch_size = 2
        seq_len = toy_llama_config.max_position_embeddings

        adamw_cfg = ttml.optimizers.AdamWConfig.make(0.001, 0.9, 0.999, 1e-8, 0.01)
        optimizer = ttml.optimizers.AdamW(lora_model.parameters(), adamw_cfg)

        tokens = np.random.randint(0, toy_llama_config.vocab_size, size=(batch_size, 1, 1, seq_len)).astype(np.uint32)
        input_tensor = ttml.autograd.Tensor.from_numpy(
            tokens, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
        )
        targets = np.random.randint(0, toy_llama_config.vocab_size, size=(batch_size, seq_len)).astype(np.uint32)
        target_tensor = ttml.autograd.Tensor.from_numpy(
            targets, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
        )

        optimizer.zero_grad()
        logits = lora_model(input_tensor, None)
        loss = ttml.ops.loss.cross_entropy_loss(logits, target_tensor, reduce=ttml.ops.ReduceType.MEAN)
        loss.backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        optimizer.step()

        loss_np = loss.to_numpy(ttnn.DataType.FLOAT32)
        assert np.isfinite(loss_np).all(), "Loss should be finite"

    def test_training_step_nanogpt(self, toy_gpt_config):
        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear", "out_linear"])
        lora_model = LoraModel(model, lora_config)
        lora_model.train()

        batch_size = 2
        seq_len = toy_gpt_config.block_size

        adamw_cfg = ttml.optimizers.AdamWConfig.make(0.001, 0.9, 0.999, 1e-8, 0.01)
        optimizer = ttml.optimizers.AdamW(lora_model.parameters(), adamw_cfg)

        tokens = np.random.randint(0, toy_gpt_config.vocab_size, size=(batch_size, 1, 1, seq_len)).astype(np.uint32)
        input_tensor = ttml.autograd.Tensor.from_numpy(
            tokens, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
        )
        targets = np.random.randint(0, toy_gpt_config.vocab_size, size=(batch_size, seq_len)).astype(np.uint32)
        target_tensor = ttml.autograd.Tensor.from_numpy(
            targets, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
        )

        optimizer.zero_grad()
        logits = lora_model(input_tensor, None)
        loss = ttml.ops.loss.cross_entropy_loss(logits, target_tensor, reduce=ttml.ops.ReduceType.MEAN)
        loss.backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        optimizer.step()

        loss_np = loss.to_numpy(ttnn.DataType.FLOAT32)
        assert np.isfinite(loss_np).all(), "Loss should be finite"

    def test_only_lora_params_updated_llama(self, toy_llama_config):
        """Frozen params must not change; at least some LoRA params must change."""
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear"])
        lora_model = LoraModel(model, lora_config)
        lora_model.train()

        frozen_before = {}
        lora_before = {}
        for name, param in lora_model.parameters().items():
            arr = param.to_numpy(ttnn.DataType.FLOAT32).copy()
            if param.get_requires_grad():
                lora_before[name] = arr
            else:
                frozen_before[name] = arr

        batch_size = 2
        seq_len = toy_llama_config.max_position_embeddings

        adamw_cfg = ttml.optimizers.AdamWConfig.make(0.01, 0.9, 0.999, 1e-8, 0.01)
        optimizer = ttml.optimizers.AdamW(lora_model.parameters(), adamw_cfg)

        tokens = np.random.randint(0, toy_llama_config.vocab_size, size=(batch_size, 1, 1, seq_len)).astype(np.uint32)
        input_tensor = ttml.autograd.Tensor.from_numpy(
            tokens, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
        )
        targets = np.random.randint(0, toy_llama_config.vocab_size, size=(batch_size, seq_len)).astype(np.uint32)
        target_tensor = ttml.autograd.Tensor.from_numpy(
            targets, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
        )

        optimizer.zero_grad()
        logits = lora_model(input_tensor, None)
        loss = ttml.ops.loss.cross_entropy_loss(logits, target_tensor, reduce=ttml.ops.ReduceType.MEAN)
        loss.backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        optimizer.step()

        for name, before in frozen_before.items():
            after = lora_model.parameters()[name].to_numpy(ttnn.DataType.FLOAT32)
            assert np.allclose(before, after, atol=1e-6), f"Frozen param {name} should not change during training"

        any_changed = False
        for name, before in lora_before.items():
            after = lora_model.parameters()[name].to_numpy(ttnn.DataType.FLOAT32)
            if not np.allclose(before, after, atol=1e-6):
                any_changed = True
                break
        assert any_changed, "At least some LoRA params should change after training"

    def test_only_lora_params_updated_nanogpt(self, toy_gpt_config):
        """Frozen params must not change; at least some LoRA params must change."""
        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear"])
        lora_model = LoraModel(model, lora_config)
        lora_model.train()

        frozen_before = {}
        lora_before = {}
        for name, param in lora_model.parameters().items():
            arr = param.to_numpy(ttnn.DataType.FLOAT32).copy()
            if param.get_requires_grad():
                lora_before[name] = arr
            else:
                frozen_before[name] = arr

        batch_size = 2
        seq_len = toy_gpt_config.block_size

        adamw_cfg = ttml.optimizers.AdamWConfig.make(0.01, 0.9, 0.999, 1e-8, 0.01)
        optimizer = ttml.optimizers.AdamW(lora_model.parameters(), adamw_cfg)

        tokens = np.random.randint(0, toy_gpt_config.vocab_size, size=(batch_size, 1, 1, seq_len)).astype(np.uint32)
        input_tensor = ttml.autograd.Tensor.from_numpy(
            tokens, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
        )
        targets = np.random.randint(0, toy_gpt_config.vocab_size, size=(batch_size, seq_len)).astype(np.uint32)
        target_tensor = ttml.autograd.Tensor.from_numpy(
            targets, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
        )

        optimizer.zero_grad()
        logits = lora_model(input_tensor, None)
        loss = ttml.ops.loss.cross_entropy_loss(logits, target_tensor, reduce=ttml.ops.ReduceType.MEAN)
        loss.backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        optimizer.step()

        for name, before in frozen_before.items():
            after = lora_model.parameters()[name].to_numpy(ttnn.DataType.FLOAT32)
            assert np.allclose(before, after, atol=1e-6), f"Frozen param {name} should not change during training"

        any_changed = False
        for name, before in lora_before.items():
            after = lora_model.parameters()[name].to_numpy(ttnn.DataType.FLOAT32)
            if not np.allclose(before, after, atol=1e-6):
                any_changed = True
                break
        assert any_changed, "At least some LoRA params should change after training"


# =============================================================================
# Train/Eval Mode Propagation Tests
# =============================================================================


class TestLoraTrainEvalMode:
    """Test train/eval mode propagation through LoRA-wrapped models."""

    def test_mode_propagation_llama(self, toy_llama_config):
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear"])
        lora_model = LoraModel(model, lora_config)

        lora_model.eval()
        assert lora_model.get_run_mode() == RunMode.EVAL

        lora_model.train()
        assert lora_model.get_run_mode() == RunMode.TRAIN

    def test_mode_propagation_nanogpt(self, toy_gpt_config):
        model = create_nanogpt(toy_gpt_config)
        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear"])
        lora_model = LoraModel(model, lora_config)

        lora_model.eval()
        assert lora_model.get_run_mode() == RunMode.EVAL

        lora_model.train()
        assert lora_model.get_run_mode() == RunMode.TRAIN

    def test_lora_linear_inherits_mode(self, toy_llama_config):
        model = Llama(toy_llama_config)
        lora_config = LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear"])
        lora_model = LoraModel(model, lora_config)

        lora_model.eval()
        for block in lora_model.model.blocks:
            assert block.attention.qkv_linear.get_run_mode() == RunMode.EVAL

        lora_model.train()
        for block in lora_model.model.blocks:
            assert block.attention.qkv_linear.get_run_mode() == RunMode.TRAIN


# =============================================================================
# LoraBlocks, block-diagonal adapters, and SwiGLU LoRA fallback
# =============================================================================


def test_lora_blocks_and_model_config_validation(expect_error):
    assert LoraBlocks((32, 16), (True, False)).rows == (32, 16)
    with expect_error(ValueError, "positive"):
        LoraBlocks((-32, 96), (True, True))
    with expect_error(ValueError, "positive"):
        LoraBlocks((0, 64), (True, False))
    with expect_error(TypeError, "must be int, not bool"):
        LoraBlocks((True, 32), (True, False))
    with expect_error(TypeError, "sequence of positive ints"):
        LoraBlocks({32, 16}, (True, False))  # type: ignore[arg-type]
    with expect_error(TypeError, "sequence of positive ints"):
        LoraBlocks(memoryview(b"ab"), (True, False))  # type: ignore[arg-type]
    with expect_error(TypeError, "sequence of bools"):
        LoraBlocks((32, 16), "TF")  # type: ignore[arg-type]
    with expect_error(TypeError, "sequence of bools"):
        LoraBlocks((32, 16), {True, False})  # type: ignore[arg-type]
    with expect_error(TypeError, "sequence of bools"):
        LoraBlocks((32, 16), bytearray(b"\x01\x00"))  # type: ignore[arg-type]
    with expect_error(TypeError, "bools"):
        LoraBlocks((32, 16), (True, "False"))  # type: ignore[arg-type]
    with expect_error(ValueError, "adapted flags"):
        LoraBlocks((32, 16), (True,))
    with expect_error(ValueError, "no block is adapted"):
        LoraBlocks((32, 16), (False, False))

    # LoraConfig copies target_blocks defensively; LoraModel re-validates mutated configs and compiles regexes before
    # freezing any base parameter.
    import re

    frozen = []

    class _FakeParam:
        def set_requires_grad(self, flag: bool) -> None:
            frozen.append(flag)

    class _FakeBase:
        def named_parameters(self):
            return [("w", _FakeParam())]

        def named_modules(self):
            return []

    caller_blocks = {"q_proj": LoraBlocks((32,), (True,))}
    cfg = LoraConfig(rank=4, target_modules=["q_proj"], target_blocks=caller_blocks)
    caller_blocks["q_proj"] = "mutated"  # type: ignore[assignment]
    assert isinstance(cfg.target_blocks["q_proj"], LoraBlocks)

    mutated_targets = LoraConfig(rank=4, target_modules=["q_proj"])
    mutated_targets.target_modules = "q_proj"  # type: ignore[assignment]
    with expect_error(TypeError, "target_modules"):
        LoraModel(_FakeBase(), mutated_targets)

    mutated_blocks = LoraConfig(rank=4, target_modules=["q_proj"])
    mutated_blocks.target_blocks["q_proj"] = "bad"  # type: ignore[assignment]
    with expect_error(TypeError, "LoraBlocks"):
        LoraModel(_FakeBase(), mutated_blocks)

    with expect_error(re.error, "unterminated character set"):
        LoraModel(_FakeBase(), LoraConfig(rank=4, target_modules=["[unclosed"]))
    with expect_error(re.error, "unterminated character set"):
        LoraModel(
            _FakeBase(),
            LoraConfig(rank=4, target_modules=["q_proj"], target_blocks={"[unclosed": LoraBlocks((32,), (True,))}),
        )
    assert not frozen, "invalid LoraConfig must fail before freezing base parameters"


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"rank": 0}, ValueError, "rank must be positive"),
        ({"rank": -1}, ValueError, "rank must be positive"),
        ({"rank": True}, TypeError, "rank must be int"),
        ({"rank": 4.5}, TypeError, "rank must be int"),
        ({"alpha": 0}, ValueError, "alpha must be a finite positive"),
        ({"alpha": float("inf")}, ValueError, "alpha must be a finite positive"),
        ({"alpha": float("nan")}, ValueError, "alpha must be a finite positive"),
        ({"alpha": True}, ValueError, "alpha must be a finite positive"),
        ({"lora_dropout": -0.1}, ValueError, r"in \[0, 1\)"),
        ({"lora_dropout": 1.0}, ValueError, r"in \[0, 1\)"),
        ({"lora_dropout": float("nan")}, ValueError, "must be finite"),
        ({"lora_dropout": False}, TypeError, "must be a finite real number"),
        ({"use_rslora": 1}, TypeError, "use_rslora must be bool"),
        ({"is_bias_trainable": 1}, TypeError, "is_bias_trainable must be bool"),
        ({"verbose": 1}, TypeError, "verbose must be bool"),
        ({"target_modules": "q_proj"}, TypeError, "target_modules"),
        ({"target_modules": [""]}, ValueError, "non-empty strings"),
        ({"trainable_modules": "norm"}, TypeError, "trainable_modules"),
        ({"trainable_modules": [""]}, ValueError, "non-empty strings"),
        ({"target_blocks": ["bad"]}, TypeError, "target_blocks"),
        ({"target_blocks": {123: LoraBlocks((32,), (True,))}}, TypeError, "keys must be str"),
        ({"target_blocks": {"": LoraBlocks((32,), (True,))}}, ValueError, "keys must be non-empty strings"),
        ({"target_blocks": {"q_proj": "bad"}}, TypeError, "LoraBlocks"),
        ({"target_blocks": {"q_proj": None}}, TypeError, "LoraBlocks"),
    ],
)
def test_lora_config_validates_fields(expect_error, kwargs, error, message):
    with expect_error(error, message):
        LoraConfig(**kwargs)


def test_lora_model_refuses_deepseek_mlp_and_expert_projections(expect_error):
    from ttml.models.deepseek.moe import Expert
    from ttml.models.deepseek.transformer import DeepSeekMLP

    class _FakeLinear(AbstractModuleBase):
        pass

    def _stub_deepseek(cls):
        mod = cls.__new__(cls)
        AbstractModuleBase.__init__(mod)
        mod.w1 = _FakeLinear()
        return mod

    with expect_error(NotImplementedError, "DeepSeekMLP.*fused swiglu"):
        LoraModel(_stub_deepseek(DeepSeekMLP), LoraConfig(rank=4, target_modules=["w1"]))

    with expect_error(NotImplementedError, "Expert.*fused swiglu"):
        LoraModel(_stub_deepseek(Expert), LoraConfig(rank=4, target_modules=["w1"]))

    class _FakeMoE(AbstractModuleBase):
        def __init__(self):
            super().__init__()
            self.shared_experts = _stub_deepseek(DeepSeekMLP)

    with expect_error(NotImplementedError, r"shared_experts\.w1.*DeepSeekMLP"):
        LoraModel(_FakeMoE(), LoraConfig(rank=4, target_modules=[r"shared_experts\.w1"]))


@pytest.mark.requires_device
@pytest.mark.parametrize(
    ("rows", "adapted", "rank", "frozen_b"),
    [
        ((32, 16, 16), (True, False, True), 8, False),
        ((32, 16, 16), (True, False, False), 8, False),
        ((64,), (True,), 8, False),
        ((32, 16, 16), (True, False, True), 8, True),
    ],
    ids=["two_slots_r8", "single_slot_partial_r8", "single_block_all_adapted_r8", "two_slots_frozen_b"],
)
def test_lora_linear_blocks_backward_matches_reference(rows, adapted, rank, frozen_b):
    """Single-device ``LoraLinear`` backward with ``LoraBlocks`` across trainable and frozen-B paths."""
    seq = 32
    dim = sum(rows)
    base = LinearLayer(dim, dim, has_bias=False)
    layer = LoraLinear(base, LoraConfig(rank=rank, alpha=2.0 * rank), LoraBlocks(rows, adapted))
    rng = np.random.default_rng(14 if frozen_b else 12)
    b_init = rng.uniform(-0.5, 0.5, (1, 1, dim, rank)).astype(np.float32)
    layer.lora_B.tensor.set_value(
        ttml.autograd.Tensor.from_numpy(b_init, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()
    )
    if frozen_b:
        layer.lora_B.tensor.set_requires_grad(False)
        assert not layer._lora_B().get_requires_grad()

    x = ttml.autograd.Tensor.from_numpy(
        rng.standard_normal((1, 1, seq, dim)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    x.set_requires_grad(True)
    g = ttml.autograd.Tensor.from_numpy(
        rng.standard_normal((1, 1, seq, dim)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )

    loss = ttml.ops.unary.mean(layer(x) * g)
    loss.backward(False)

    slots = sum(adapted)
    mask = block_diagonal_mask(rows, adapted, rank)
    x_ref = x.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    g_ref = g.to_numpy(ttnn.DataType.FLOAT32)[0, 0] / (seq * dim)
    w_ref = layer.weight.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    a_ref = layer.lora_A.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    b_ref = layer.lora_B.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    b_bd = np.tile(b_ref, (1, slots)) * mask
    ref_dA, ref_dB_bd, ref_dx = lora_linear_reference_grads(x_ref, w_ref, a_ref, b_bd, g_ref, layer.scaling)

    checks = [(grad_to_numpy(layer.lora_A.tensor), ref_dA, "dA"), (grad_to_numpy(x), ref_dx, "dx")]
    if frozen_b:
        assert not layer.lora_B.tensor.is_grad_initialized()
    else:
        ref_dB = (ref_dB_bd * mask).reshape(dim, slots, rank).sum(axis=1)
        dB = grad_to_numpy(layer.lora_B.tensor)
        checks.append((dB, ref_dB, "dB"))
        if (~mask.any(axis=1)).any():
            assert not dB[~mask.any(axis=1)].any(), "unadapted rows get no grad"
    for got, ref, name in checks:
        np.testing.assert_allclose(got, ref, rtol=5e-2, atol=2e-2 * np.abs(ref).max(), err_msg=name)


@pytest.mark.requires_device
@pytest.mark.parametrize(
    ("rows", "adapted", "rank"),
    [
        ((32, 16, 16), (True, False, True), 8),
        ((32, 16, 16), (True, False, False), 8),
    ],
    ids=["two_slots_r8", "single_slot_partial_r8"],
)
def test_block_diagonal_forward_and_backward_are_bit_exact(rows, adapted, rank):
    """``_block_diagonal`` forward equals ``tile(B) * mask`` bit-for-bit in BF16 (including under ``no_grad()``),
    and its slot-sum backward equals ``(g * mask).sum(axis=1)`` bit-for-bit."""
    from ttml.common.utils import no_grad
    from ttml.modules.lora import _block_diagonal, _create_block_constants

    dim = sum(rows)
    slots = sum(adapted)
    rng = np.random.default_rng(77)
    b_np = rng.uniform(-1.0, 1.0, (1, 1, dim, rank)).astype(np.float32)
    b_tensor = ttml.autograd.Tensor.from_numpy(b_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    b_tensor.set_requires_grad(True)

    constants = _create_block_constants(LoraBlocks(rows, adapted), rank)
    b_bf16 = b_tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    mask = block_diagonal_mask(rows, adapted, rank)
    expected_fwd = np.tile(b_bf16, (1, slots)) * mask

    with no_grad():
        no_grad_out = _block_diagonal(b_tensor, constants)
        assert no_grad_out.get_node() is None
        np.testing.assert_array_equal(no_grad_out.to_numpy(ttnn.DataType.FLOAT32)[0, 0], expected_fwd)

    out = _block_diagonal(b_tensor, constants)
    np.testing.assert_array_equal(out.to_numpy(ttnn.DataType.FLOAT32)[0, 0], expected_fwd)

    g_np = rng.uniform(-1.0, 1.0, (1, 1, dim, slots * rank)).astype(np.float32)
    g_tensor = ttml.autograd.Tensor.from_numpy(g_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    out.set_grad(g_tensor.get_value())
    out.backward(False)

    g_bf16 = g_tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    expected_dB = (g_bf16 * mask).reshape(dim, slots, rank).sum(axis=1)
    dB = grad_to_numpy(b_tensor)
    np.testing.assert_array_equal(dB, expected_dB)
    assert not dB[~mask.any(axis=1)].any(), "unadapted rows must stay strictly zero"


@pytest.mark.requires_device
def test_qwen3_mlp_swiglu_lora_fallback_backward():
    """Wrapped projections in ``Qwen3MLP`` match a float32 NumPy SwiGLU+LoRA reference in forward and backward."""
    from ttml.models.qwen3.transformer import Qwen3MLP

    rng = np.random.default_rng(21)
    seq, dim, inter_dim, rank = 32, 64, 128, 8
    proj_names = ("gate_proj", "up_proj", "down_proj")
    module = Qwen3MLP(dim, inter_dim)
    lora = LoraModel(module, LoraConfig(rank=rank, alpha=2.0 * rank, target_modules=list(proj_names)))
    for name, param in lora.parameters().items():
        if name.endswith("/lora_B"):
            b_init = rng.uniform(-0.3, 0.3, tuple(param.shape())).astype(np.float32)
            param.set_value(
                ttml.autograd.Tensor.from_numpy(b_init, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()
            )

    x = ttml.autograd.Tensor.from_numpy(
        rng.standard_normal((1, 1, seq, dim)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    x.set_requires_grad(True)
    g = ttml.autograd.Tensor.from_numpy(
        rng.standard_normal((1, 1, seq, dim)).astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    out = lora(x)
    loss = ttml.ops.unary.mean(out * g)
    loss.backward(False)

    projs = [getattr(module, name) for name in proj_names]
    w_a_b = [
        (
            p.weight.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
            p.lora_A.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
            p.lora_B.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
        )
        for p in projs
    ]
    ref_out, ref_1, ref_3, ref_2, ref_dx = swiglu_lora_reference(
        x.to_numpy(ttnn.DataType.FLOAT32)[0, 0],
        *w_a_b[0],
        *w_a_b[1],
        *w_a_b[2],
        g.to_numpy(ttnn.DataType.FLOAT32)[0, 0] / (seq * dim),
        projs[0].scaling,
    )
    checks = [(out.to_numpy(ttnn.DataType.FLOAT32)[0, 0], ref_out, "output"), (grad_to_numpy(x), ref_dx, "dx")]
    for name, proj, (ref_da, ref_db) in zip(proj_names, projs, (ref_1, ref_3, ref_2), strict=True):
        checks.append((grad_to_numpy(proj.lora_A.tensor), ref_da, f"{name}.lora_A"))
        checks.append((grad_to_numpy(proj.lora_B.tensor), ref_db, f"{name}.lora_B"))
    for got, ref, what in checks:
        assert np.all(np.isfinite(got)), f"Qwen3MLP {what}: non-finite"
        rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        assert (
            rel < SWIGLU_LORA_MAX_REL_L2
        ), f"Qwen3MLP {what}: relative L2 error {rel:.3f} exceeds {SWIGLU_LORA_MAX_REL_L2}"


@pytest.mark.requires_device
def test_unwrapped_qwen3_mlp_keeps_fused_swiglu_and_leaf_fsdp_falls_back(monkeypatch):
    """Unwrapped ``Qwen3MLP`` calls fused ``ttml.ops.swiglu.swiglu``; wrapping any projection (or leaf FSDP) skips it."""
    from ttml.models.qwen3.transformer import Qwen3MLP

    calls = 0
    real_swiglu = ttml.ops.swiglu.swiglu

    def _spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_swiglu(*args, **kwargs)

    monkeypatch.setattr(ttml.ops.swiglu, "swiglu", _spy)
    mlp = Qwen3MLP(64, 128)
    x = ttml.autograd.Tensor.from_numpy(
        np.ones((1, 1, 32, 64), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    )
    mlp(x)
    assert calls == 1, "plain Qwen3MLP must keep using fused ttml.ops.swiglu.swiglu"

    # Leaf-level FSDP marker disables direct weight bypass.
    mlp.gate_proj._fsdp_state = object()
    mlp(x)
    assert calls == 1, "leaf-FSDP projection must fall back instead of bypassing _fsdp_state hooks"
    del mlp.gate_proj._fsdp_state

    lora = LoraModel(mlp, LoraConfig(rank=4, alpha=8.0, target_modules=["gate_proj"]))
    lora(x)
    assert calls == 1, "LoRA-wrapped Qwen3MLP must not call fused swiglu"


@pytest.mark.requires_device
def test_lora_linear_blocks_must_be_the_declared_segments(expect_error):
    """On a ``LinearLayer`` that declares fused segments, ``LoraBlocks`` must be those segments, as on a
    column-parallel layer: other rows would give each projection's adapter another projection's rows."""
    segments = (("q", 32), ("k", 16), ("v", 16))
    config = LoraConfig(rank=4, alpha=8.0)
    LoraLinear(
        LinearLayer(64, 64, has_bias=False, fused_segments=segments),
        config,
        LoraBlocks((32, 16, 16), (True, False, True)),
    )
    for rows in ((16, 32, 16), (32, 32)):
        with expect_error(
            ValueError, r"need the layer to declare the same fused_segments \(it declares \(32, 16, 16\)\)"
        ):
            LoraLinear(
                LinearLayer(64, 64, has_bias=False, fused_segments=segments),
                config,
                LoraBlocks(rows, (True,) * len(rows)),
            )
    # A layer that declares no segments takes the blocks as given.
    LoraLinear(LinearLayer(64, 64, has_bias=False), config, LoraBlocks((16, 32, 16), (True, False, True)))


@pytest.mark.requires_device
def test_overlapping_target_blocks_patterns_are_refused(expect_error):
    class _TwoLinears(AbstractModuleBase):
        def __init__(self):
            super().__init__()
            self.qkv_linear = LinearLayer(32, 64, has_bias=False)

    cfg = LoraConfig(
        rank=4,
        alpha=8.0,
        target_modules=[r"qkv_linear"],
        target_blocks={
            r"qkv": LoraBlocks((32, 32), (True, False)),
            r"linear": LoraBlocks((32, 32), (False, True)),
        },
    )
    with expect_error(ValueError, "multiple target_blocks"):
        LoraModel(_TwoLinears(), cfg)
    with expect_error(ValueError, "matched no layer"):
        LoraModel(
            _TwoLinears(),
            LoraConfig(
                rank=4,
                alpha=8.0,
                target_modules=[r"qkv_linear"],
                target_blocks={r"nonexistent": LoraBlocks((32, 32), (True, False))},
            ),
        )
    with expect_error(ValueError, "layer of 64"):
        LoraLinear(
            LinearLayer(32, 64, has_bias=False), LoraConfig(rank=4, alpha=8.0), LoraBlocks((16, 16), (True, False))
        )


# =============================================================================
# Disabling Adapters
# =============================================================================


class TestLoraDisableAdapters:
    """LoraModel.disable_adapters() runs the base model and puts the adapters back afterwards."""

    def test_disable_adapters_matches_the_base_model(self, toy_llama_config):
        model = Llama(toy_llama_config)
        model.eval()
        shape = (2, 1, 1, toy_llama_config.max_position_embeddings)
        tokens = np.random.randint(0, toy_llama_config.vocab_size, size=shape).astype(np.uint32)
        inputs = ttml.autograd.Tensor.from_numpy(tokens, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32)

        def logits(m):
            with ttml.common.utils.no_grad():
                return m(inputs, None).to_numpy(ttnn.DataType.FLOAT32)

        base = logits(model)
        lora_model = LoraModel(model, LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear", "out_linear"]))
        lora_model.eval()
        # lora_B starts at zero, which leaves the output unchanged; fill it so that the adapters matter.
        rng = np.random.default_rng(123)
        for name, param in lora_model.parameters().items():
            if name.endswith("lora_B"):
                values = rng.normal(0.0, 0.2, size=tuple(param.shape())).astype(np.float32)
                param.assign(ttml.autograd.Tensor.from_numpy(values, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16))

        adapted = logits(lora_model)
        assert not np.allclose(adapted, base, atol=1e-4)
        with lora_model.disable_adapters():
            np.testing.assert_array_equal(logits(lora_model), base)
        np.testing.assert_array_equal(logits(lora_model), adapted)

    def test_disable_adapters_restores_after_nesting_and_errors(self, toy_llama_config, expect_error):
        lora_model = LoraModel(
            Llama(toy_llama_config), LoraConfig(rank=4, alpha=8.0, target_modules=["qkv_linear", "out_linear"])
        )
        layers = [m for m in lora_model.modules() if isinstance(m, LoraLinear)]
        assert layers and not any(layer._adapters_disabled for layer in layers)
        with expect_error(RuntimeError, "boom"):
            with lora_model.disable_adapters():
                with lora_model.disable_adapters():
                    pass
                assert all(layer._adapters_disabled for layer in layers)
                raise RuntimeError("boom")
        assert not any(layer._adapters_disabled for layer in layers)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
