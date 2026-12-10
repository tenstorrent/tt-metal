# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Python context parallelism: config, mesh naming, CP token order and batch layout, ring attention, and a Llama and a
DeepSeek with CP against the same model without CP, on one [1, 2] mesh."""

import numpy as np
import pytest

import ttnn
import ttml
from ttml.common.config import DeviceConfig
from ttml.common.utils import build_mesh
from ttml.datasets import causal_lm_cp_collate_fn
from ttml.models.deepseek import DeepSeek, DeepSeekConfig
from ttml.models.deepseek.moe_sparse_ep import SparseMoEEP
from ttml.models.llama import Llama, LlamaConfig
from ttml.trainers.grpo_trainer.grpo_ttml_model import open_device

from tensor_helpers import relative_l2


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
        ({"enable_cp": 1}, "enable_cp must be true or false"),
    ],
    ids=["sharding_without_cp", "reuse_without_cp", "non_bool_enable_cp"],
)
def test_read_cp_config_rejects(device_config, message, expect_error):
    with expect_error(RuntimeError, message):
        ttml.autograd.read_cp_config(device_config)


@pytest.mark.parametrize("other", ["enable_ddp", "enable_fsdp", "enable_sp"])
def test_device_config_rejects_cp_with_ddp_fsdp_or_sp(other, expect_error):
    with expect_error(ValueError, "not supported yet"):
        DeviceConfig({"device_config": {"enable_cp": True, "enable_tp": True, other: True, "mesh_shape": [8, 4]}})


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


def test_grpo_rejects_cp(expect_error):
    with expect_error(NotImplementedError, "examples/train/train.py only"):
        open_device("llama", DeviceConfig({"device_config": {"enable_cp": True, "mesh_shape": [1, 2]}}))


def _pctx():
    return ttml.autograd.AutoContext.get_instance().get_parallelism_context()


def _concat(dim):
    device = ttml.autograd.AutoContext.get_instance().get_device()
    return ttml.core.distributed.concat_mesh_to_tensor_composer(device, dim)


SEQ, VOCAB = 128, 256
LLAMA_CONFIG = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    vocab_size=VOCAB,
    max_position_embeddings=SEQ,
)
# Q/K head dim 96 against V head dim 64, as in DeepSeek's MLA. Every token takes every expert, so no top-k choice can
# flip between the two runs on attention outputs that differ by rounding.
DEEPSEEK_CONFIG = dict(
    vocab_size=VOCAB,
    dim=128,
    inter_dim=256,
    moe_inter_dim=64,
    n_layers=2,
    n_dense_layers=1,
    n_heads=2,
    n_routed_experts=4,
    n_activated_experts=4,
    n_expert_groups=1,
    q_lora_rank=0,
    kv_lora_rank=64,
    qk_nope_head_dim=64,
    qk_rope_head_dim=32,
    v_head_dim=64,
    max_seq_len=SEQ,
)
MODELS = {
    "llama": lambda: Llama(LlamaConfig(**LLAMA_CONFIG)),
    "deepseek": lambda: DeepSeek(DeepSeekConfig(**DEEPSEEK_CONFIG)),
}


def _gather(tensor, verify_replicas=False):
    sharding = ttml.Sharding.from_tensor(tensor)
    return np.asarray(sharding.gather(tensor, verify_replicas=verify_replicas), dtype=np.float32)


def _grads(model):
    return {name: _gather(t.get_grad_tensor(), verify_replicas=True) for name, t in model.named_parameters()}


def _backward_loss(logits, labels):
    ttml.parallel.cross_entropy_loss(logits, labels, ttml.ops.ReduceType.MEAN).backward(False)


def _tokens():
    rng = np.random.default_rng(0)
    return [rng.integers(0, VOCAB, size=SEQ).astype(np.uint32) for _ in range(2)]


def _run_without_cp(build_model):
    """Logits, weights and gradients of a model without CP, on the sequence replicated on each device."""
    tokens, labels = _tokens()
    model = build_model()
    ids = ttml.autograd.Tensor.from_numpy(tokens.reshape(1, 1, 1, SEQ), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    targets = ttml.autograd.Tensor.from_numpy(labels.reshape(1, SEQ), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    logits = model(ids, None)
    _backward_loss(logits, targets)
    weights = {name: _gather(tensor) for name, tensor in model.named_parameters()}
    result = logits.to_numpy(composer=_concat(0))[:1], weights, _grads(model)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return result


@pytest.fixture(scope="module")
def cp_mesh(fresh_device_mesh):
    """The [1, 2] mesh with zig-zag CP on, yielded with each model's reference without CP: once CP is on, every model
    built runs ring attention, so the references are computed first."""
    with fresh_device_mesh((1, 2), ("dp", "cp"), what="cp") as mesh:
        references = {name: _run_without_cp(build_model) for name, build_model in MODELS.items()}
        ttml.autograd.AutoContext.get_instance().initialize_parallelism_context(
            ttml.autograd.DistributedConfig(
                cp=ttml.autograd.ContextParallelConfig(sharding=ttml.autograd.CpSharding.ZigZag)
            )
        )
        yield mesh, references


@pytest.mark.requires_device
def test_parallelism_context_puts_cp_on_mesh_axis(cp_mesh):
    pctx = _pctx()
    assert pctx.is_cp_enabled()
    assert pctx.get_cp_axis() == cp_mesh[0].axis_index("cp")
    assert pctx.get_cp_size() == 2
    assert pctx.get_cp_config().sharding == ttml.autograd.CpSharding.ZigZag


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "names", [None, ("dp", "tp"), ("cp", "dp")], ids=["no_named_mesh", "no_cp_axis", "cp_on_axis_0"]
)
def test_sync_gradients_rejects_a_cp_axis_name_off_the_context(cp_mesh, monkeypatch, names, expect_error):
    monkeypatch.setattr(ttml._mesh, "maybe_mesh", lambda: names and ttml.Mesh((1, 2), names))
    with expect_error(ValueError, "named 'cp'"):
        ttml.sync_gradients({})


@pytest.mark.requires_device
def test_zigzag_token_order_gives_each_device_a_front_and_a_back_block(cp_mesh):
    np.testing.assert_array_equal(_pctx().cp_token_order(8), [0, 1, 6, 7, 2, 3, 4, 5])


@pytest.mark.requires_device
def test_shard_sequence_rejects_seq_dim_out_of_range(cp_mesh, expect_error):
    with expect_error(RuntimeError, "out of range"):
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
def test_rope_rejects_sequence_shorter_than_cp_tables(cp_mesh, expect_error):
    params = ttml.ops.rope.build_rope_params(128, 32)
    x = ttml.core.distributed.shard_sequence(np.zeros((1, 1, 64, 32), np.float32), 2, ttnn.Layout.TILE)
    with expect_error(RuntimeError, "Under context parallelism the RoPE tables"):
        ttml.ops.rope.rope(x, params)


@pytest.mark.requires_device
def test_ring_attention_rejects_mask_under_cp(cp_mesh, expect_error):
    shard = ttml.core.distributed.shard_sequence
    q = shard(np.zeros((1, 1, 64, 64), np.float32), 2, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    mask = ttml.autograd.Tensor.from_numpy(np.ones((1, 1, 32, 64), np.float32), ttnn.Layout.TILE)
    with expect_error(RuntimeError, "mask is not supported in CP mode"):
        ttml.ops.distributed.ring_attention_sdpa(q, q, q, mask)


@pytest.mark.requires_device
def test_sparse_ep_rejects_experts_on_the_cp_axis(cp_mesh, expect_error):
    with expect_error(ValueError, "context parallelism shards the sequence over it"):
        SparseMoEEP(DeepSeekConfig(**DEEPSEEK_CONFIG), axis_name="cp")


@pytest.mark.requires_device
@pytest.mark.parametrize("model_name", MODELS)
def test_model_under_cp_matches_model_without_cp(cp_mesh, model_name):
    want_logits, weights, want_grads = cp_mesh[1][model_name]
    tokens, labels = _tokens()
    model = MODELS[model_name]()
    for name, tensor in model.named_parameters():
        ttml.autograd.assign_numpy(tensor, weights[name])
    batch = causal_lm_cp_collate_fn([{"input_ids": tokens.tolist(), "labels": labels.tolist()}], SEQ)
    logits = model(batch.input_ids, None)
    _backward_loss(logits, batch.labels)
    ttml.sync_gradients(model.parameters())
    order = np.asarray(_pctx().cp_token_order(SEQ))
    got_logits = _gather(logits)[:, :, np.argsort(order), :]
    got_grads = _grads(model)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    assert relative_l2(got_logits, want_logits) < 2e-2
    for name, want in want_grads.items():
        assert relative_l2(got_grads[name], want) < 5e-2, name
