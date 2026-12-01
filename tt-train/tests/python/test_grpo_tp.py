# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GRPO on a [1, 2] tensor-parallel mesh: the batch layout, the policy log-probs and the weight export."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ttnn
import ttml
from ttml.models import EmbeddingPlacement, WeightTyingType
from ttml.models.llama import Llama, LlamaConfig
from ttml.parallel import TPStrategy
from ttml.trainers.grpo_trainer.distributed import resolve_batch_layout
from ttml.trainers.grpo_trainer.grpo_trainer import policy_nlog_probs

pytestmark = pytest.mark.requires_device

HIDDEN = 64
NUM_HEADS = 4
NUM_KV_HEADS = 2
INTERMEDIATE = 128
VOCAB = 128
SEQ = 32


def tiny_tp_llama() -> Llama:
    return Llama(
        LlamaConfig(
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            num_hidden_layers=2,
            num_attention_heads=NUM_HEADS,
            num_key_value_heads=NUM_KV_HEADS,
            vocab_size=VOCAB,
            max_position_embeddings=SEQ,
            weight_tying=WeightTyingType.Enabled,
            tp_strategy=TPStrategy.TENSOR,
            embedding_placement=EmbeddingPlacement.VocabParallel,
        )
    )


def test_batch_layout_tp(tp_mesh):
    layout = resolve_batch_layout()
    assert layout.num_shards == 1
    assert layout.mapper is None and layout.composer is None
    assert layout.seed_axes is None
    assert layout.grad_sync_world_size == 1

    rows = np.arange(4 * SEQ, dtype=np.float32).reshape(4, SEQ)
    uploaded = ttml.autograd.Tensor.from_numpy(rows, ttnn.Layout.ROW_MAJOR, ttnn.DataType.FLOAT32, layout.mapper)
    read = layout.to_torch(uploaded.get_value())
    assert tuple(read.shape) == (4, SEQ)
    np.testing.assert_array_equal(read.numpy(), rows)
    np.testing.assert_array_equal(ttnn.to_torch(ttnn.get_device_tensors(uploaded.get_value())[1]).numpy(), rows)


def test_policy_nlog_probs_tp(tp_mesh):
    model = tiny_tp_llama()
    rng = np.random.default_rng(0)
    inputs = rng.integers(0, VOCAB, size=(2, SEQ), dtype=np.uint32)
    targets = rng.integers(0, VOCAB, size=(2, SEQ), dtype=np.uint32)

    nlog = policy_nlog_probs(model, inputs, targets)

    # Reference: the plain loss on the logits gathered over the tp axis.
    logits = model(
        ttml.autograd.Tensor.from_numpy(inputs.reshape(2, 1, 1, SEQ), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32), None
    )
    full = ttml.ops.distributed.all_gather(logits, 3, cluster_axis=tp_mesh.axis_index("tp"))
    tgt = ttml.autograd.Tensor.from_numpy(targets, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    want = ttml.ops.loss.cross_entropy_loss(full, tgt, ttml.ops.ReduceType.NONE)

    layout = resolve_batch_layout()
    got = layout.to_torch(nlog.get_value()).float().reshape(2, SEQ)
    ref = layout.to_torch(want.get_value()).float().reshape(2, SEQ)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
    ttml.autograd.AutoContext.get_instance().reset_graph()
