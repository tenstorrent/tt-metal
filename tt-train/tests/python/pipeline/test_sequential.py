# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Train a split and an unsplit Llama from identical weights on Blackhole Galaxy.

Run on two adjacent chips with the TTNN bidirectional relay mux from #67234:

    tt-run --bare --rank-binding tt-train/tests/python/pipeline/bh_two_stages.yaml \
        -- pytest -s tt-train/tests/python/pipeline/test_sequential.py -k distributed

For TP=4 on each stage (eight chips) use bh_two_stages_tp4.yaml instead.
For FSDP=2 and TP=4 per stage (16 chips), let tt-run choose connected chip groups:

    tt-run --bare --hosts "$(hostname)" -m tt-train/tests/python/pipeline/bh_two_stages_fsdp2_tp4.textproto \
        -- env TTML_PP_TEST_FSDP_SIZE=2 TTML_PP_TEST_TP_SIZE=4 \
        pytest -s tt-train/tests/python/pipeline/test_sequential.py -k distributed

For two 4x4 meshes (32 chips), use bh_two_stages_fsdp4_tp4.textproto and TTML_PP_TEST_FSDP_SIZE=4.
For four stages (32 chips), the rank binding orders the meshes along the physical links:

    tt-run --bare --rank-binding tt-train/tests/python/pipeline/bh_four_stages_fsdp2_tp4.yaml \
        -- env TTML_PP_TEST_FSDP_SIZE=2 TTML_PP_TEST_TP_SIZE=4 \
        pytest -s tt-train/tests/python/pipeline/test_sequential.py -k distributed

The existing tests/tt_metal/distributed/config/bh_galaxy_1x1_chain_rank_bindings.yaml
also exercises a middle stage with two neighbours.
"""

import os

import numpy as np
import pytest

import ttml
import ttnn
from ttml.common.utils import build_causal_mask
from ttml.distributed.pipeline import PipelineLinks, open_pipeline, run_sequential
from ttml.distributed.pipeline.communication import _activation_mapper_config
from ttml.models.llama import Llama, LlamaConfig, LlamaStage
from ttml.parallel import TPStrategy, cross_entropy_loss
from tp_block import device_slices

FSDP_SIZE = int(os.environ.get("TTML_PP_TEST_FSDP_SIZE", "1"))
MICRO_BATCH_SIZE = max(2, FSDP_SIZE)
SEQ_LEN = 64


def _config(tp_size=1, *, num_hidden_layers=4):
    # Keep two query heads and one KV head per chip.
    return LlamaConfig(
        hidden_size=64 * tp_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2 * tp_size,
        num_key_value_heads=tp_size,
        vocab_size=64 * tp_size,
        max_position_embeddings=SEQ_LEN,
        tp_strategy=TPStrategy.TENSOR if tp_size > 1 else TPStrategy.NONE,
    )


def test_pipeline_batch_placement(expect_error):
    tp_only = ttml.Mesh((1, 4), ("fsdp", "tp"))
    assert all(isinstance(p, ttnn.PlacementReplicate) for p in _activation_mapper_config(tp_only, 1).placements)

    mesh = ttml.Mesh((2, 4), ("fsdp", "tp"))
    fsdp, tp = _activation_mapper_config(mesh, 2).placements
    assert isinstance(fsdp, ttnn.PlacementShard) and fsdp.dim == 0
    assert isinstance(tp, ttnn.PlacementReplicate)
    with expect_error(ValueError, "micro_batch_size"):
        _activation_mapper_config(mesh, 3)


@pytest.mark.parametrize("rank", [0, 2])
def test_activation_spec(rank, expect_error):
    # Embedding-only and head-only endpoints can be constructed without a device.
    with ttml.lazy_init():
        stage = LlamaStage.from_partition(_config(), stage_idx=rank, num_stages=3, blocks_per_chunk=[0, 4, 0])
    spec = stage.activation_spec(micro_batch_size=3, seq_len=32)
    assert tuple(spec.shape) == (3, 1, 32, stage.config.hidden_size)
    assert spec.dtype == ttnn.bfloat16
    assert spec.layout == ttnn.TILE_LAYOUT
    assert spec.memory_config.buffer_type == ttnn.BufferType.DRAM

    with expect_error(ValueError, "micro_batch_size"):
        stage.activation_spec(micro_batch_size=0, seq_len=32)
    with expect_error(ValueError, "seq_len"):
        stage.activation_spec(micro_batch_size=1, seq_len=0)
    with expect_error(ValueError, "max_position_embeddings"):
        stage.activation_spec(micro_batch_size=1, seq_len=SEQ_LEN + 1)


def test_schedule_rejects_invalid_calls(expect_error):
    # Empty endpoints exercise the schedule checks without building RoPE tables on a device.
    config = _config(num_hidden_layers=0)
    with ttml.lazy_init():
        stage = LlamaStage.from_partition(config, stage_idx=0, num_stages=1, blocks_per_chunk=[0])
        first = LlamaStage.from_partition(config, stage_idx=0, num_stages=2, blocks_per_chunk=[0, 0])
        interleaved = LlamaStage.from_partition(
            config, stage_idx=0, num_stages=1, num_chunks=2, blocks_per_chunk=[0, 0]
        )
    with expect_error(ValueError, "one chunk"):
        run_sequential(interleaved, PipelineLinks(), None)
    with expect_error(ValueError, "endpoints"):
        run_sequential(first, PipelineLinks(), None)
    with expect_error(ValueError, "needs tokens"):
        run_sequential(stage, PipelineLinks(), None)
    with expect_error(ValueError, "loss function"):
        run_sequential(stage, PipelineLinks(), object())


def _numpy(tensor):
    return ttml.Sharding.from_tensor(tensor).gather(tensor, verify_replicas=True).astype(np.float32)


def _train(stage, links, fsdp_size=1):
    ttml.manual_seed(42)
    reference = Llama(stage.config)
    if fsdp_size > 1:
        for model, blocks in ((reference, reference.blocks), (stage, stage.blocks.values())):
            for block in blocks:
                ttml.fsdp.fully_shard(block)
            ttml.fsdp.fully_shard(model)
    reference.train()
    stage.train()
    full = reference.parameters()
    local = stage.parameters()
    if fsdp_size > 1:
        assert any(ttml.Sharding.from_tensor(p).shard_dim(0) is not None for p in local.values())
    for name, param in local.items():
        mapper = ttml.Sharding.from_tensor(param).derive_mapper()
        ttml.autograd.assign_numpy(param, _numpy(full[name]), mapper=mapper)

    opt_cfg = ttml.optimizers.SGDConfig.make(0.05, 0.0, 0.0, 0.0, False)
    reference_opt = ttml.optimizers.SGD(full, opt_cfg)
    stage_opt = ttml.optimizers.SGD(local, opt_cfg)
    ctx = ttml.autograd.AutoContext.get_instance()
    rng = np.random.default_rng(123)
    mask = ttml.autograd.Tensor.from_numpy(build_causal_mask(SEQ_LEN), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)

    def ids(shape):
        data = rng.integers(0, stage.config.vocab_size, size=shape, dtype=np.uint32)
        mapper = ttml.mesh().axis_mapper("fsdp", tdim=0) if fsdp_size > 1 else None
        return ttml.autograd.Tensor.from_numpy(data, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper)

    for step in range(3):
        tokens, targets = ids((MICRO_BATCH_SIZE, 1, 1, SEQ_LEN)), ids((MICRO_BATCH_SIZE, SEQ_LEN))
        reference_opt.zero_grad()
        stage_opt.zero_grad()
        logits = reference(tokens, mask)
        expected = cross_entropy_loss(logits, targets, reduce=ttml.ops.ReduceType.MEAN)
        expected.backward(False)
        if fsdp_size > 1:
            ttml.sync_gradients(full)
        ctx.reset_graph()

        outputs = []

        def loss_fn(output):
            outputs.append(output)
            return cross_entropy_loss(output, targets, reduce=ttml.ops.ReduceType.MEAN)

        loss = run_sequential(
            stage,
            links,
            tokens if stage.is_first_chunk() else None,
            mask,
            loss_fn=loss_fn if stage.is_last_chunk() else None,
        )
        if fsdp_size > 1:
            ttml.sync_gradients(local)
        if stage.is_last_chunk():
            np.testing.assert_array_equal(_numpy(outputs[0]), _numpy(logits))
            if fsdp_size > 1:
                # Each FSDP row computes its own mean over different samples.
                losses = np.stack(device_slices(loss.get_value()))
                np.testing.assert_array_equal(losses, np.stack(device_slices(expected.get_value())))
            else:
                losses = _numpy(loss)
                np.testing.assert_array_equal(losses, _numpy(expected))
            assert np.isfinite(losses).all()
        else:
            assert loss is None and not outputs

        for name, param in local.items():
            assert param.is_grad_initialized(), name
            np.testing.assert_array_equal(
                _numpy(param.get_grad_tensor()),
                _numpy(full[name].get_grad_tensor()),
                err_msg=f"gradient {name} step {step}",
            )
        reference_opt.step()
        stage_opt.step()
        for name, param in local.items():
            np.testing.assert_array_equal(_numpy(param), _numpy(full[name]), err_msg=f"weight {name} step {step}")
        ctx.reset_graph()


@pytest.mark.requires_device
def test_single_stage():
    stage = LlamaStage.from_partition(_config(), stage_idx=0, num_stages=1)
    _train(stage, PipelineLinks())


@pytest.mark.requires_device
@pytest.mark.multi_device
def test_distributed_sequential():
    if not ttnn.using_distributed_env():
        pytest.skip("launch with tt-run and one mesh per pipeline rank")
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    world = ttml.autograd.AutoContext.get_instance().get_distributed_context()
    if world.size() not in (2, 3, 4):
        pytest.skip("requires two to four stages")
    tp_size = int(os.environ.get("TTML_PP_TEST_TP_SIZE", "1"))
    if tp_size == FSDP_SIZE == 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.MGD_DEFAULT)
    ttml.open_device_mesh(ttml.Mesh((FSDP_SIZE, tp_size), ("fsdp", "tp")))
    try:
        stage = LlamaStage.from_partition(_config(tp_size), stage_idx=world.rank(), num_stages=world.size())
        with open_pipeline(stage, micro_batch_size=MICRO_BATCH_SIZE, seq_len=SEQ_LEN) as links:
            _train(stage, links, FSDP_SIZE)
    finally:
        ttml.close_device_mesh()
