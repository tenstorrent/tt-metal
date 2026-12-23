# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

import ttml
import ttnn
from ttml.common.utils import build_causal_mask
from ttml.distributed.pipeline import StagePartition, split_layer_ranges
from ttml.models import RunnerType, WeightTyingType
from ttml.models.llama import Llama, LlamaConfig, LlamaStage
from ttml.models.llama.transformer import compute_swiglu_intermediate_size


@pytest.fixture
def four_layer_config():
    return LlamaConfig(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
        max_position_embeddings=64,
    )


def _create_causal_mask(seq_len: int) -> ttml.autograd.Tensor:
    return ttml.autograd.Tensor.from_numpy(
        build_causal_mask(seq_len), layout=ttnn.Layout.TILE, new_type=ttnn.DataType.BFLOAT16
    )


def _uint32_tensor(data: np.ndarray) -> ttml.autograd.Tensor:
    return ttml.autograd.Tensor.from_numpy(data, layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32)


def _copy_weights_from_full_model(full_model: Llama, stages: list[LlamaStage]) -> None:
    full_params = full_model.parameters()
    seen: set[str] = set()
    for stage in stages:
        for name, param in stage.parameters().items():
            assert name in full_params, f"stage parameter {name!r} not in full Llama"
            assert name not in seen, f"parameter {name!r} owned by more than one stage"
            seen.add(name)
            param.assign(full_params[name])
    assert seen == set(full_params.keys()), f"missing parameters: {set(full_params.keys()) - seen}"


def _run_chained_stages(
    stages: list[LlamaStage],
    input_tokens: ttml.autograd.Tensor,
    mask: ttml.autograd.Tensor,
    *,
    num_chunks: int,
    unpadded_token_positions: ttml.autograd.Tensor | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    num_stages = len(stages)
    schedule = [(vs % num_stages, vs // num_stages) for vs in range(num_stages * num_chunks)]

    saved: list[tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]] = []
    cur = input_tokens
    for stage_idx, chunk_idx in schedule:
        stage = stages[stage_idx]
        stage_in = (
            cur if stage.is_first_chunk(chunk_idx) else ttml.autograd.create_tensor(cur.get_value(), requires_grad=True)
        )
        stage_out = stage(
            stage_in,
            mask,
            chunk_idx=chunk_idx,
            unpadded_token_positions=unpadded_token_positions,
        )
        saved.append((stage_in, stage_out))
        cur = stage_out

    logits_np = cur.to_numpy(ttnn.DataType.FLOAT32)
    ttml.ops.unary.mean(cur).backward(False)

    upstream_grad = saved[-1][0].get_grad()
    for vs in range(len(schedule) - 2, -1, -1):
        stage_in, stage_out = saved[vs]
        stage_out.set_grad(upstream_grad)
        stage_out.backward(False)
        stage_idx, chunk_idx = schedule[vs]
        if not stages[stage_idx].is_first_chunk(chunk_idx):
            upstream_grad = stage_in.get_grad()

    grads: dict[str, np.ndarray] = {}
    for stage in stages:
        for name, param in stage.parameters().items():
            assert param.is_grad_initialized(), f"missing gradient for {name}"
            grads[name] = param.get_grad_tensor().to_numpy(ttnn.DataType.FLOAT32)

    ttml.autograd.AutoContext.get_instance().reset_graph()
    return logits_np, grads


class TestStageValidation:
    def test_explicit_ranges_use_partition_validation(self, four_layer_config, expect_error):
        with expect_error(ValueError, "disjoint"):
            LlamaStage(four_layer_config, [(0, 2), (1, 3)])
        with expect_error(ValueError, "empty chunk"):
            LlamaStage(four_layer_config, [(1, 1)], has_embedding=False, has_lm_head=False)

    def test_precomputed_partition(self, four_layer_config, expect_error):
        partition = StagePartition.for_rank(4, stage_idx=1, num_stages=2, blocks_per_chunk=[4, 0])
        with ttml.lazy_init():
            stage = LlamaStage(four_layer_config, partition)
        assert stage.partition is partition
        assert stage.layer_ranges == ((4, 4),)
        assert not stage.has_embedding and stage.is_last_chunk(0)
        with expect_error(ValueError, "ownership"):
            LlamaStage(four_layer_config, partition, has_embedding=True)
        with expect_error(ValueError, "depth"):
            LlamaStage(replace(four_layer_config, num_hidden_layers=8), partition)

    def test_rejects_cache_arguments(self, four_layer_config, expect_error):
        with ttml.lazy_init():
            stage = LlamaStage(four_layer_config, [(0, 0)], has_embedding=True)
        with expect_error(NotImplementedError, "KV-cache"):
            stage(None, None, kv_cache=object())
        with expect_error(NotImplementedError, "KV-cache"):
            stage(None, None, new_tokens=1)

    def test_rejects_out_of_range_chunk_idx(self, four_layer_config, expect_error):
        with ttml.lazy_init():
            stage = LlamaStage(four_layer_config, [(0, 0)], has_embedding=True)
        with expect_error(IndexError, "chunk_idx"):
            stage(None, None, chunk_idx=1)
        with expect_error(IndexError, "chunk_idx"):
            stage(None, None, chunk_idx=-1)


@pytest.mark.requires_device
class TestLlamaStage:
    @pytest.fixture(autouse=True)
    def _reset_graph(self):
        yield
        ttml.autograd.AutoContext.get_instance().reset_graph()

    def test_same_seed_on_different_ranks_gives_distinct_layers(self, four_layer_config):
        state = ttml.init.get_rng_state()
        try:
            weights = []
            for rank in (1, 2, 1):
                ttml.init.manual_seed(42)
                stage = LlamaStage.from_partition(four_layer_config, stage_idx=rank, num_stages=4)
                projection = stage.blocks[str(rank)].attention.qkv_linear
                weights.append(projection.weight.tensor.to_numpy(ttnn.DataType.FLOAT32))
            assert not np.array_equal(weights[0], weights[1])
            np.testing.assert_array_equal(weights[0], weights[2])
        finally:
            ttml.init.set_rng_state(state)

    def test_lazy_interleaved_init_matches_eager_single_stage(self, four_layer_config):
        expected = LlamaStage(four_layer_config, [(0, 4)], init_seed=17).parameters()
        with ttml.lazy_init():
            stages = [
                LlamaStage.from_partition(four_layer_config, stage_idx=i, num_stages=2, num_chunks=2, init_seed=17)
                for i in range(2)
            ]
        seen = set()
        for stage in reversed(stages):
            ttml.materialize_module(stage)
            for name, param in stage.parameters().items():
                seen.add(name)
                np.testing.assert_array_equal(
                    param.to_numpy(ttnn.DataType.FLOAT32), expected[name].to_numpy(ttnn.DataType.FLOAT32), err_msg=name
                )
        assert seen == set(expected.keys())

    def test_explicit_embedding_and_head_overrides_and_blockless_stages(self, four_layer_config):
        stages = [
            LlamaStage.from_partition(four_layer_config, stage_idx=i, num_stages=4, blocks_per_chunk=[0, 2, 2, 0])
            for i in range(4)
        ]
        emb_only, middle_no_emb, middle_no_head, head_only = stages

        assert len(emb_only.blocks) == 0 and emb_only.is_first_chunk(0) and not emb_only.is_last_chunk(0)
        assert not middle_no_emb.has_embedding and not middle_no_head.has_lm_head
        assert len(head_only.blocks) == 0 and head_only.is_last_chunk(0) and not head_only.is_first_chunk(0)

        full = Llama(four_layer_config)
        _copy_weights_from_full_model(full, stages)

        rng = np.random.default_rng(7)
        seq_len = four_layer_config.max_position_embeddings
        tokens = rng.integers(0, four_layer_config.vocab_size, size=(1, 1, 1, seq_len), dtype=np.uint32)
        mask = _create_causal_mask(seq_len)

        inp = _uint32_tensor(tokens)
        full_logits = full(inp, mask).to_numpy(ttnn.DataType.FLOAT32)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        pp_logits, _ = _run_chained_stages(stages, inp, mask, num_chunks=1)
        np.testing.assert_array_equal(pp_logits, full_logits)

    def test_rejects_cross_stage_weight_tying(self, four_layer_config, expect_error):
        tied_cfg = replace(four_layer_config, weight_tying=WeightTyingType.Enabled)
        with expect_error(ValueError, "weight tying"):
            LlamaStage(tied_cfg, [(0, 2)])
        with expect_error(ValueError, "weight tying"):
            LlamaStage(tied_cfg, [(2, 4)])
        single = LlamaStage(tied_cfg, [(0, 4)])
        assert single.tok_emb.weight is single.fc.weight

    def test_parameter_names_partition_full_llama_exactly(self, four_layer_config):
        full = Llama(four_layer_config)
        stage_ranges = split_layer_ranges(four_layer_config.num_hidden_layers, num_stages=2, num_chunks=2)
        stages = [LlamaStage(four_layer_config, r) for r in stage_ranges]

        per_stage_keys = [set(s.parameters().keys()) for s in stages]
        assert per_stage_keys[0].isdisjoint(per_stage_keys[1])
        assert per_stage_keys[0] | per_stage_keys[1] == set(full.parameters().keys())
        assert stages[0].has_embedding and not stages[0].has_lm_head
        assert not stages[1].has_embedding and stages[1].has_lm_head

    def test_residual_projection_init_uses_full_model_depth(self, four_layer_config):
        stage = LlamaStage(four_layer_config, [(2, 4)], init_seed=0)
        expected_intermediate = compute_swiglu_intermediate_size(four_layer_config.hidden_size)
        num_residual_writes = 2 * four_layer_config.num_hidden_layers
        block = stage.blocks["2"]
        for weight, fan_in in [
            (block.attention.out_linear.weight, four_layer_config.hidden_size),
            (block.mlp.w2.weight, expected_intermediate),
        ]:
            weight_np = weight.tensor.to_numpy(ttnn.DataType.FLOAT32)
            expected_std = 1.0 / np.sqrt(fan_in * num_residual_writes)
            np.testing.assert_allclose(weight_np.std(), expected_std, rtol=0.1)

    @pytest.mark.parametrize("num_chunks", [1, 2], ids=["plain_v1", "interleaved_v2"])
    @pytest.mark.parametrize(
        "runner_type",
        [RunnerType.Default, RunnerType.MemoryEfficient],
        ids=["default", "recompute"],
    )
    def test_chained_stages_match_full_llama_forward_and_backward(self, four_layer_config, num_chunks, runner_type):
        cfg = replace(four_layer_config, runner_type=runner_type, vocab_size=50)
        full_model = Llama(cfg)

        stage_ranges = split_layer_ranges(cfg.num_hidden_layers, num_stages=2, num_chunks=num_chunks)
        stages = [LlamaStage(cfg, r) for r in stage_ranges]
        _copy_weights_from_full_model(full_model, stages)

        rng = np.random.default_rng(123)
        batch_size = 2
        seq_len = cfg.max_position_embeddings
        tokens = rng.integers(0, cfg.vocab_size, size=(batch_size, 1, 1, seq_len), dtype=np.uint32)
        positions = np.tile(np.arange(seq_len, dtype=np.uint32), (batch_size, 1))
        mask = _create_causal_mask(seq_len)

        inp = _uint32_tensor(tokens)
        pos = _uint32_tensor(positions)
        full_logits = full_model(inp, mask, unpadded_token_positions=pos)
        full_logits_np = full_logits.to_numpy(ttnn.DataType.FLOAT32)
        ttml.ops.unary.mean(full_logits).backward(False)
        full_grads = {
            name: param.get_grad_tensor().to_numpy(ttnn.DataType.FLOAT32)
            for name, param in full_model.parameters().items()
        }
        ttml.autograd.AutoContext.get_instance().reset_graph()

        pp_logits_np, pp_grads = _run_chained_stages(
            stages, inp, mask, num_chunks=num_chunks, unpadded_token_positions=pos
        )

        assert pp_logits_np.shape == (batch_size, 1, seq_len, cfg.vocab_size)
        np.testing.assert_array_equal(pp_logits_np, full_logits_np)
        assert pp_grads.keys() == full_grads.keys()
        for name, expected_grad in full_grads.items():
            np.testing.assert_array_equal(pp_grads[name], expected_grad, err_msg=name)
