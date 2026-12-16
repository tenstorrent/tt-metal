# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Multi-device EP > 1 + TP > 1 coverage for DeepSeek HF load, live export, and offline export.

Its own module because ``tp_mesh`` is a module-scoped ``[1, 2]`` mesh fixture.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttml
import ttnn
import ttml.distributed_checkpointing as dcp
from bf16_ulp import assert_within_bf16_ulp
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.formats import hf
from ttml.models.deepseek import DeepSeek, load_from_safetensors

from hf_io_test_helpers import (
    DEEPSEEK_DIM as DIM,
    DEEPSEEK_LOGITS_MAX_ULP as LOGITS_MAX_ULP,
    DEEPSEEK_LOGITS_P99_ULP as LOGITS_P99_ULP,
    DEEPSEEK_SEQ as SEQ,
    DEEPSEEK_VOCAB as VOCAB,
    hf_deepseek,
    ttml_deepseek_config,
)

pytestmark = pytest.mark.requires_device


def test_deepseek_ep2_tp2_load_export_and_offline_export(tp_mesh, tmp_path):
    """Under ``use_tp=True`` on a ``[1, 2]`` mesh, ``SparseMoEEP`` partitions 4 experts across EP=2 into
    ``w_gate_{0,1}`` of canonical shape ``(2, 1, moe_inter_dim, dim)``. Load from HF matches HF forward logits,
    and live export / offline export from DCP reproduce the HF checkpoint bit-for-bit."""
    source = tmp_path / "source"
    ids, expected = hf_deepseek(source, q_lora_rank=32)
    cfg = ttml_deepseek_config(moe_type="sparse_ep", q_lora_rank=32, use_tp=True)
    model = DeepSeek(cfg)

    result = load_from_safetensors(model, source)
    assert result.left_at_init == ()
    assert result.unused == ()
    assert "DeepSeek/blocks/1/ffn/w_gate_0" in result.loaded
    assert "DeepSeek/blocks/1/ffn/w_gate_1" in result.loaded
    assert "DeepSeek/blocks/1/ffn/_expert_bias" in result.loaded

    # Verify both devices' replicated _expert_bias shards received HF's e_score_correction_bias bit-for-bit.
    device = ttml.autograd.AutoContext.get_instance().get_device()
    rep_composer = ttnn.create_mesh_composer(device, ttnn.MeshComposerConfig([0, 1]))
    bias_replicas = model.blocks[1].ffn._expert_bias.tensor.to_numpy(ttnn.DataType.FLOAT32, composer=rep_composer)
    expected_bias = read_safetensors_dir(source)["model.layers.1.mlp.gate.e_score_correction_bias"].astype(np.float32)
    np.testing.assert_array_equal(bias_replicas[0, 0].reshape(-1), expected_bias)
    np.testing.assert_array_equal(bias_replicas[0, 1].reshape(-1), expected_bias)

    # Verify tile-padding rows beyond vocab_size are zeros on both tok_emb (replicated) and head (TP-sharded).
    tok_replicas = model.parameters()["DeepSeek/tok_emb/weight"].to_numpy(ttnn.DataType.FLOAT32, composer=rep_composer)
    for rank_idx in range(2):
        tok_arr = tok_replicas[0, rank_idx].reshape(-1, DIM)
        assert tok_arr.shape[0] == 128
        assert not tok_arr[VOCAB:].any(), f"tok_emb padding rows on rank {rank_idx} must be zeros"
    head_composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 2)
    head_arr = model.parameters()["DeepSeek/head/weight"].to_numpy(ttnn.DataType.FLOAT32, composer=head_composer)
    head_arr = head_arr.reshape(-1, DIM)
    assert head_arr.shape[0] == 128
    assert not head_arr[VOCAB:].any(), "head padding rows across TP shards must be zeros"

    # Independent reference check: forward logits under EP=2 + TP=2 must match transformers.DeepseekV3ForCausalLM.
    tokens = ttml.autograd.Tensor.from_numpy(
        ids.astype(np.uint32).reshape(1, 1, 1, SEQ),
        ttnn.Layout.ROW_MAJOR,
        ttnn.DataType.UINT32,
    )
    logits = model(tokens, None)
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 3)
    actual = logits.to_numpy(ttnn.DataType.FLOAT32, composer=composer).reshape(SEQ, -1)[:, :VOCAB]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    assert_within_bf16_ulp(
        actual,
        expected,
        "logits vs HF (EP=2, TP=2)",
        LOGITS_MAX_ULP,
        LOGITS_P99_ULP,
        p99_floor_binades=0,
    )

    live_dir = tmp_path / "live_export"
    hf.export(model, live_dir, hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(live_dir), read_safetensors_dir(source))
    assert (live_dir / "config.json").read_bytes() == (source / "config.json").read_bytes()

    ckpt_dir = tmp_path / "dcp_ckpt"
    dcp.save(str(ckpt_dir), model=model)
    offline_dir = tmp_path / "offline_export"
    hf.export_from_checkpoint(ckpt_dir, (DeepSeek, cfg), offline_dir, hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(offline_dir), read_safetensors_dir(source))
    assert (offline_dir / "config.json").read_bytes() == (source / "config.json").read_bytes()
