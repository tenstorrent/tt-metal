# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A Llama with use_cp on a [1, 2] CP mesh gives the logits and gradients of the same Llama without CP."""

import numpy as np
import pytest

import ttnn
import ttml
from ttml.datasets import causal_lm_cp_collate_fn
from ttml.models.llama import Llama, LlamaConfig

SEQ, VOCAB = 128, 256
CONFIG = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    vocab_size=VOCAB,
    max_position_embeddings=SEQ,
)


def _gather(tensor):
    return np.asarray(ttml.Sharding.from_tensor(tensor).gather(tensor), dtype=np.float32)


def _grads(model):
    return {name: _gather(t.get_grad_tensor()) for name, t in model.named_parameters()}


def _loss(logits, labels):
    loss = ttml.ops.loss.cross_entropy_loss(logits, labels, ttml.ops.ReduceType.MEAN)
    loss.backward(False)


def _run_reference(tokens, labels):
    """Logits, weights and gradients of a Llama without CP, on the sequence replicated on each device."""
    model = Llama(LlamaConfig(**CONFIG))
    ids = ttml.autograd.Tensor.from_numpy(tokens.reshape(1, 1, 1, SEQ), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    targets = ttml.autograd.Tensor.from_numpy(labels.reshape(1, SEQ), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    logits = model(ids, None)
    _loss(logits, targets)
    device = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 0)
    weights = {name: _gather(tensor) for name, tensor in model.named_parameters()}
    result = logits.to_numpy(composer=composer)[:1], weights, _grads(model)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return result


def _run_cp(tokens, labels, weights, sharding):
    """Logits in natural order and cp-synced gradients of the same Llama with use_cp."""
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.initialize_parallelism_context(
        ttml.autograd.DistributedConfig(
            cp=ttml.autograd.ContextParallelConfig(sharding=getattr(ttml.autograd.CpSharding, sharding))
        )
    )
    model = Llama(LlamaConfig(**CONFIG, use_cp=True))
    for name, tensor in model.named_parameters():
        ttml.autograd.assign_numpy(tensor, weights[name])
    batch = causal_lm_cp_collate_fn([{"input_ids": tokens.tolist(), "labels": labels.tolist()}], SEQ)
    logits = model(batch.input_ids, None)
    _loss(logits, batch.labels)
    ttml.sync_gradients(model.parameters(), axis_names=("cp",))
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(ctx.get_device(), 2)
    order = np.asarray(ctx.get_parallelism_context().cp_token_order(SEQ))
    result = logits.to_numpy(composer=composer)[:, :, np.argsort(order), :], _grads(model)
    ctx.reset_graph()
    return result


def _relative_l2(got, want):
    return np.linalg.norm(got - want) / np.linalg.norm(want)


@pytest.mark.requires_device
@pytest.mark.parametrize("sharding", ["Contiguous", "ZigZag"])
def test_llama_cp_matches_no_cp(fresh_device_mesh, sharding):
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, VOCAB, size=SEQ).astype(np.uint32)
    labels = rng.integers(0, VOCAB, size=SEQ).astype(np.uint32)
    with fresh_device_mesh((1, 2), ("dp", "cp"), what="cp llama"):
        want_logits, weights, want_grads = _run_reference(tokens, labels)
        got_logits, got_grads = _run_cp(tokens, labels, weights, sharding)

    assert _relative_l2(got_logits, want_logits) < 2e-2
    for name, want in want_grads.items():
        assert _relative_l2(got_grads[name], want) < 5e-2, name
