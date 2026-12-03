# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Python context parallelism: config, mesh naming, CP token order and batch layout, ring attention and a Llama with
CP against the same Llama without CP, on one [1, 2] mesh."""

import numpy as np
import pytest

import ttnn
import ttml
from ttml.common.config import DeviceConfig
from ttml.common.utils import build_mesh
from ttml.datasets import causal_lm_cp_collate_fn
from ttml.models.llama import Llama, LlamaConfig
from ttml.trainers.grpo_trainer.grpo_ttml_model import open_device


def test_distributed_config_carries_cp_options():
    cp = ttml.autograd.ContextParallelConfig(reuse_forward_kv=True, sharding=ttml.autograd.CpSharding.ZigZag)
    config = ttml.autograd.DistributedConfig(enable_tp=True, cp=cp)
    assert config.cp.reuse_forward_kv
    assert config.cp.sharding == ttml.autograd.CpSharding.ZigZag
    assert ttml.autograd.DistributedConfig().cp is None


def test_read_cp_config_from_device_config():
    cp = ttml.autograd.read_cp_config({"enable_cp": True, "cp_sharding": "zigzag", "cp_reuse_forward_kv": True})
    assert cp.sharding == ttml.autograd.CpSharding.ZigZag
    assert cp.reuse_forward_kv
    assert ttml.autograd.read_cp_config({"enable_cp": True}).sharding == ttml.autograd.CpSharding.Contiguous
    assert ttml.autograd.read_cp_config({"enable_tp": True}) is None


@pytest.mark.parametrize(
    "device_config, message",
    [
        ({"cp_sharding": "zigzag"}, "need enable_cp"),
        ({"cp_reuse_forward_kv": True}, "need enable_cp"),
        ({"enable_cp": True, "cp_sharding": "striped"}, "Unknown CP sharding"),
    ],
    ids=["sharding_without_cp", "reuse_without_cp", "unknown_sharding"],
)
def test_read_cp_config_rejects(device_config, message):
    with pytest.raises(RuntimeError, match=message):
        ttml.autograd.read_cp_config(device_config)


@pytest.mark.parametrize("other", ["enable_ddp", "enable_fsdp"])
def test_device_config_rejects_cp_with_data_parallel(other):
    with pytest.raises(ValueError, match="not supported yet"):
        DeviceConfig({"device_config": {"enable_cp": True, other: True, "mesh_shape": [8, 4]}})


@pytest.mark.parametrize(
    "device_config, axis_names",
    [
        ({"enable_cp": True, "mesh_shape": [1, 2]}, ("_0", "cp")),
        ({"enable_cp": True, "enable_tp": True, "mesh_shape": [8, 4]}, ("cp", "tp")),
    ],
    ids=["cp_line", "cp_tp"],
)
def test_build_mesh_names_cp_axis(device_config, axis_names):
    assert build_mesh(DeviceConfig({"device_config": device_config})).axis_names == axis_names


def test_grpo_rejects_cp():
    with pytest.raises(NotImplementedError, match="examples/train/train.py only"):
        open_device("llama", DeviceConfig({"device_config": {"enable_cp": True, "mesh_shape": [1, 2]}}))


def _pctx():
    return ttml.autograd.AutoContext.get_instance().get_parallelism_context()


def _concat(dim):
    device = ttml.autograd.AutoContext.get_instance().get_device()
    return ttml.core.distributed.concat_mesh_to_tensor_composer(device, dim)


LLAMA_SEQ, LLAMA_VOCAB = 128, 256
LLAMA_CONFIG = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    vocab_size=LLAMA_VOCAB,
    max_position_embeddings=LLAMA_SEQ,
)


def _gather(tensor):
    return np.asarray(ttml.Sharding.from_tensor(tensor).gather(tensor), dtype=np.float32)


def _grads(model):
    return {name: _gather(t.get_grad_tensor()) for name, t in model.named_parameters()}


def _backward_loss(logits, labels):
    ttml.ops.loss.cross_entropy_loss(logits, labels, ttml.ops.ReduceType.MEAN).backward(False)


def _llama_tokens():
    rng = np.random.default_rng(0)
    return [rng.integers(0, LLAMA_VOCAB, size=LLAMA_SEQ).astype(np.uint32) for _ in range(2)]


def _run_llama_without_cp():
    """Logits, weights and gradients of a Llama without CP, on the sequence replicated on each device."""
    tokens, labels = _llama_tokens()
    model = Llama(LlamaConfig(**LLAMA_CONFIG))
    ids = ttml.autograd.Tensor.from_numpy(
        tokens.reshape(1, 1, 1, LLAMA_SEQ), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
    )
    targets = ttml.autograd.Tensor.from_numpy(labels.reshape(1, LLAMA_SEQ), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    logits = model(ids, None)
    _backward_loss(logits, targets)
    weights = {name: _gather(tensor) for name, tensor in model.named_parameters()}
    result = logits.to_numpy(composer=_concat(0))[:1], weights, _grads(model)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return result


@pytest.fixture(scope="module")
def cp_mesh(fresh_device_mesh):
    """The [1, 2] mesh with zig-zag CP on, yielded with the Llama reference without CP: once CP is on, every Llama
    built runs ring attention, so the reference is computed first."""
    with fresh_device_mesh((1, 2), ("dp", "cp"), what="cp") as mesh:
        reference = _run_llama_without_cp()
        ttml.autograd.AutoContext.get_instance().initialize_parallelism_context(
            ttml.autograd.DistributedConfig(
                cp=ttml.autograd.ContextParallelConfig(sharding=ttml.autograd.CpSharding.ZigZag)
            )
        )
        yield mesh, reference


@pytest.mark.requires_device
def test_parallelism_context_puts_cp_on_mesh_axis(cp_mesh):
    pctx = _pctx()
    assert pctx.is_cp_enabled()
    assert pctx.get_cp_axis() == cp_mesh[0].axis_index("cp")
    assert pctx.get_cp_size() == 2
    assert pctx.get_cp_config().sharding == ttml.autograd.CpSharding.ZigZag
    assert ttml.autograd.AutoContext.get_instance().is_distributed_context_initialized()


@pytest.mark.requires_device
def test_zigzag_token_order_gives_each_device_a_front_and_a_back_block(cp_mesh):
    np.testing.assert_array_equal(_pctx().cp_token_order(8), [0, 1, 6, 7, 2, 3, 4, 5])


@pytest.mark.requires_device
def test_cp_token_order_rejects_uneven_length(cp_mesh):
    with pytest.raises(RuntimeError, match="divisible by 2 \\* cp_size"):
        _pctx().cp_token_order(10)


@pytest.mark.requires_device
def test_shard_sequence_rejects_seq_dim_out_of_range(cp_mesh):
    with pytest.raises(RuntimeError, match="out of range"):
        ttml.core.distributed.shard_sequence(np.zeros((1, 64), np.uint32), 2, ttnn.Layout.ROW_MAJOR)


@pytest.mark.requires_device
def test_cp_collate_shards_tokens_in_cp_order(cp_mesh):
    seq, short = 64, 40
    examples = [
        {"input_ids": list(range(seq)), "labels": list(range(1, seq + 1))},
        {"input_ids": list(range(100, 100 + short)), "labels": list(range(101, 101 + short))},
    ]
    order = np.asarray(_pctx().cp_token_order(seq))
    batch = causal_lm_cp_collate_fn(examples, seq)

    ids = np.zeros((2, seq), np.uint32)
    ids[0], ids[1, :short] = range(seq), range(100, 100 + short)
    labels = np.zeros((2, seq), np.uint32)
    labels[0], labels[1, :short] = range(1, seq + 1), range(101, 101 + short)
    mask = np.ones((2, seq), np.float32)
    mask[1, short:] = 0.0
    mask *= mask.size / mask.sum()

    np.testing.assert_array_equal(batch.input_ids.to_numpy(composer=_concat(3)).reshape(2, seq), ids[:, order])
    np.testing.assert_array_equal(batch.labels.to_numpy(composer=_concat(1)), labels[:, order])
    np.testing.assert_allclose(batch.loss_mask.to_numpy(composer=_concat(2)).reshape(2, seq), mask[:, order], rtol=1e-2)


@pytest.mark.requires_device
def test_rope_rejects_sequence_shorter_than_cp_tables(cp_mesh):
    params = ttml.ops.rope.build_rope_params(128, 32)
    x = ttml.core.distributed.shard_sequence(np.zeros((1, 1, 64, 32), np.float32), 2, ttnn.Layout.TILE)
    with pytest.raises(RuntimeError, match="Under context parallelism the RoPE tables"):
        ttml.ops.rope.rope(x, params)


@pytest.mark.requires_device
def test_ring_attention_rejects_mask_under_cp(cp_mesh):
    shard = ttml.core.distributed.shard_sequence
    q = shard(np.zeros((1, 1, 64, 64), np.float32), 2, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    mask = ttml.autograd.Tensor.from_numpy(np.ones((1, 1, 32, 64), np.float32), ttnn.Layout.TILE)
    with pytest.raises(RuntimeError, match="mask is not supported in CP mode"):
        ttml.ops.distributed.ring_attention_sdpa(q, q, q, mask)


@pytest.mark.requires_device
def test_ring_attention_zigzag_gqa_head_dim_256(cp_mesh):
    rng = np.random.default_rng(0)
    seq, head_dim = 256, 256
    q = rng.uniform(-1, 1, (1, 6, seq, head_dim)).astype(np.float32)
    k = rng.uniform(-1, 1, (1, 1, seq, head_dim)).astype(np.float32)
    v = rng.uniform(-1, 1, (1, 1, seq, head_dim)).astype(np.float32)
    order = np.asarray(_pctx().cp_token_order(seq))

    shard = ttml.core.distributed.shard_sequence
    sharded = [shard(x, 2, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16) for x in (q, k, v)]
    got = ttml.ops.distributed.ring_attention_sdpa(*sharded).to_numpy(composer=_concat(2))

    device = ttml.autograd.AutoContext.get_instance().get_device()
    replicate = ttnn.replicate_tensor_to_mesh_mapper(device)
    replicated = [
        ttml.autograd.Tensor.from_numpy(x, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, replicate) for x in (q, k, v)
    ]
    want = ttml.ops.attention.scaled_dot_product_attention(*replicated).to_numpy(composer=_concat(0))[:1]
    np.testing.assert_allclose(got[:, :, np.argsort(order), :], want, rtol=2e-2, atol=5e-2)


def _relative_l2(got, want):
    return np.linalg.norm(got - want) / np.linalg.norm(want)


@pytest.mark.requires_device
def test_llama_under_cp_matches_llama_without_cp(cp_mesh):
    _, (want_logits, weights, want_grads) = cp_mesh
    tokens, labels = _llama_tokens()
    model = Llama(LlamaConfig(**LLAMA_CONFIG))
    for name, tensor in model.named_parameters():
        ttml.autograd.assign_numpy(tensor, weights[name])
    batch = causal_lm_cp_collate_fn([{"input_ids": tokens.tolist(), "labels": labels.tolist()}], LLAMA_SEQ)
    logits = model(batch.input_ids, None)
    _backward_loss(logits, batch.labels)
    ttml.sync_gradients(model.parameters())
    order = np.asarray(_pctx().cp_token_order(LLAMA_SEQ))
    got_logits = logits.to_numpy(composer=_concat(2))[:, :, np.argsort(order), :]
    got_grads = _grads(model)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    assert _relative_l2(got_logits, want_logits) < 2e-2
    for name, want in want_grads.items():
        assert _relative_l2(got_grads[name], want) < 5e-2, name
