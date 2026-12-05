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
from ttml.trainers.grpo_trainer.grpo_ttml_model import weights_ref_hf_dict
from ttml.trainers.grpo_trainer.remote_rollout import weight_wire

pytestmark = pytest.mark.requires_device

HIDDEN = 128
NUM_HEADS = 4
NUM_KV_HEADS = 2
KV_DIM = NUM_KV_HEADS * HIDDEN // NUM_HEADS
INTERMEDIATE = 128
VOCAB = 128
SEQ = 32
NUM_LAYERS = 2


def tiny_tp_llama() -> Llama:
    return Llama(
        LlamaConfig(
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            num_hidden_layers=NUM_LAYERS,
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
    np.testing.assert_array_equal(read.float().numpy(), rows)
    np.testing.assert_array_equal(ttnn.to_torch(ttnn.get_device_tensors(uploaded.get_value())[1]).float().numpy(), rows)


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


def _bf16_block(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """A (1, 1, rows, cols) block, rounded through bf16 so it survives the trip to the device unchanged."""
    return torch.from_numpy(rng.standard_normal((1, 1, rows, cols), dtype=np.float32)).bfloat16().float().numpy()


def _shard_dim(tensor: ttnn.Tensor):
    dims = [p.dim for p in tensor.tensor_topology().placements() if isinstance(p, ttnn.PlacementShard)]
    return dims[0] if dims else None


def _device_block(tensor: ttnn.Tensor, device: int) -> np.ndarray:
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[device]).float().numpy()


def test_export_shards_are_hf_chunks(tp_mesh):
    tp = tp_mesh.axis_size("tp")
    model = tiny_tp_llama()
    params = model.parameters()
    rng = np.random.default_rng(0)

    def assign(name: str, host: np.ndarray) -> None:
        param = params[name]
        ttml.autograd.assign_numpy(param, host, mapper=ttml.Sharding.from_tensor(param).derive_mapper())

    def fused_rows(*blocks: np.ndarray) -> np.ndarray:
        # Device d holds the d-th rows chunk of each block, in block order.
        return np.concatenate(
            [np.split(block, tp, axis=2)[d] for d in range(tp) for block in blocks],
            axis=2,
        )

    expected = {}
    for i in range(NUM_LAYERS):
        p, hf = f"Llama/blocks/{i}", f"model.layers.{i}"
        q, k, v = _bf16_block(rng, HIDDEN, HIDDEN), _bf16_block(rng, KV_DIM, HIDDEN), _bf16_block(rng, KV_DIM, HIDDEN)
        gate, up = _bf16_block(rng, INTERMEDIATE, HIDDEN), _bf16_block(rng, INTERMEDIATE, HIDDEN)
        o, down = _bf16_block(rng, HIDDEN, HIDDEN), _bf16_block(rng, HIDDEN, INTERMEDIATE)
        assign(f"{p}/attention/qkv_linear/weight", fused_rows(q, k, v))
        assign(f"{p}/mlp/w_gate_up/weight", fused_rows(gate, up))
        assign(f"{p}/attention/out_linear/weight", o)
        assign(f"{p}/mlp/w2/weight", down)
        expected.update(
            {
                f"{hf}.self_attn.q_proj.weight": (q, 2),
                f"{hf}.self_attn.k_proj.weight": (k, 2),
                f"{hf}.self_attn.v_proj.weight": (v, 2),
                f"{hf}.mlp.gate_proj.weight": (gate, 2),
                f"{hf}.mlp.up_proj.weight": (up, 2),
                f"{hf}.self_attn.o_proj.weight": (o, 3),
                f"{hf}.mlp.down_proj.weight": (down, 3),
            }
        )
    lm_head = _bf16_block(rng, VOCAB, HIDDEN)
    assign("Llama/fc/weight", lm_head)
    expected["lm_head.weight"] = (lm_head, 2)
    expected["model.embed_tokens.weight"] = (lm_head, 2)

    exported = weights_ref_hf_dict(model)

    assert len(exported) == 3 + 9 * NUM_LAYERS
    for key, tensor in exported.items():
        if key not in expected:
            assert _shard_dim(tensor) is None, key  # the norms
            continue
        full, dim = expected[key]
        assert _shard_dim(tensor) == dim, key
        for d, chunk in enumerate(np.split(full, tp, axis=dim)):
            np.testing.assert_array_equal(_device_block(tensor, d), chunk, err_msg=f"{key} device {d}")
    ttml.autograd.AutoContext.get_instance().reset_graph()


def _hf_shape(key: str):
    name = key.rsplit(".", 2)[-2]
    shapes = {
        "q_proj": (HIDDEN, HIDDEN),
        "k_proj": (KV_DIM, HIDDEN),
        "v_proj": (KV_DIM, HIDDEN),
        "o_proj": (HIDDEN, HIDDEN),
        "gate_proj": (INTERMEDIATE, HIDDEN),
        "up_proj": (INTERMEDIATE, HIDDEN),
        "down_proj": (HIDDEN, INTERMEDIATE),
        "lm_head": (VOCAB, HIDDEN),
        "embed_tokens": (VOCAB, HIDDEN),
    }
    return [1, 1, *shapes.get(name, (1, HIDDEN))]


def test_manifest_of_the_tp_export(tp_mesh):
    tp = tp_mesh.axis_size("tp")
    device = ttml.autograd.AutoContext.get_instance().get_device()
    manifest = weight_wire.build_manifest(weights_ref_hf_dict(tiny_tp_llama()), device.shape)

    weight_wire.check_manifest(manifest, list(device.shape))
    for e in manifest["entries"]:
        want = _hf_shape(e["key"])
        if e["placement"] == "replicated":
            assert e["shape"] == want, e["key"]
            continue
        want[e["shard_dim"]] //= tp
        assert e["shard_shape"] == want, e["key"]
    ttml.autograd.AutoContext.get_instance().reset_graph()


def test_wire_round_trip_on_one_mesh(tp_mesh):
    """The messages of the TP export, received as HostWeightBridge (``to``) and ThreadedWeightBridge (pads) do."""
    device = ttml.autograd.AutoContext.get_instance().get_device()
    exported = weights_ref_hf_dict(tiny_tp_llama())
    manifest = weight_wire.build_manifest(exported, device.shape)
    messages = iter([m for e in manifest["entries"] for m in weight_wire.entry_messages(exported[e["key"]], e)])

    for e, (host,) in weight_wire.receive_entries(manifest, lambda: next(messages), [device]):
        moved = host.to(device, ttnn.DRAM_MEMORY_CONFIG)
        pad = ttnn.allocate_tensor_on_device(
            ttnn.Shape(weight_wire.local_shape(e)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.copy_host_to_device_tensor(host, pad)
        source = exported[e["key"]]
        for received in (moved, pad):
            assert _shard_dim(received) == _shard_dim(source), e["key"]
            for d in range(device.get_num_devices()):
                np.testing.assert_array_equal(
                    _device_block(received, d), _device_block(source, d), err_msg=f"{e['key']} device {d}"
                )
    ttml.autograd.AutoContext.get_instance().reset_graph()
