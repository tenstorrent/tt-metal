# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""``TTTRolloutSampler.update_weights`` on a [1, N] tensor-parallel mesh.

A sampler boots with dummy weights, gets the HF weights as TP shards, and samples a completion. Its log-probs must
match the HF model's on the same tokens about as well as a sampler booted from the HF checkpoint does.
"""

from __future__ import annotations

import gc

import pytest
import torch
import ttnn
from transformers import AutoModelForCausalLM, AutoTokenizer

from _ttt_sampler_utils import MODEL_ID, _TRACE_REGION_SIZE, build_sampler
from ttml.common.utils import unpermute_proj_rows
from ttml.trainers.grpo_trainer.remote_rollout.ttt_rollout_sampler import _TP_SHARD_DIM

pytestmark = pytest.mark.requires_device

PROMPT = "The capital of France is"
MAX_NEW_TOKENS = 32


def _export_state(hf_model) -> dict:
    """The HF weights with the Q and K rows in the RoPE order of the export, and an untied ``lm_head.weight``."""
    cfg = hf_model.config
    state = dict(hf_model.state_dict())
    state.setdefault("lm_head.weight", state["model.embed_tokens.weight"])
    for key, value in state.items():
        if key.endswith(("q_proj.weight", "k_proj.weight")):
            heads = cfg.num_attention_heads if "q_proj" in key else cfg.num_key_value_heads
            state[key] = torch.from_numpy(unpermute_proj_rows(value.numpy(), heads))
    return state


def _tp_hf_dict(state: dict, mesh) -> dict:
    """The HF weights in the TP export format: [1, 1, rows, cols] bf16 tensors, each sharded as tt-transformers TP expects."""
    out = {}
    for key, value in state.items():
        dim = _TP_SHARD_DIM.get(key.rsplit(".", 2)[-2])
        mapper = (
            ttnn.ReplicateTensorToMesh(mesh)
            if dim is None
            else ttnn.ShardTensor2dMesh(mesh, dims=(None, dim), mesh_shape=mesh.shape)
        )
        out[key] = ttnn.from_torch(
            value.reshape(1, 1, -1, value.shape[-1]).to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )
    return out


def _sample(mesh, tp: int, prompt_ids: list, *, state: dict | None) -> tuple:
    """Sample one completion; with ``state``, boot with dummy weights and push ``state`` first."""
    sampler = build_sampler(mesh, dummy_weights=state is not None, tensor_parallel=tp, temperature=1.0)
    try:
        if state is not None:
            sampler.update_weights([_tp_hf_dict(state, mesh)], version=1)
        completions, logprobs = sampler.generate_and_get_log_probs([prompt_ids], max_new_tokens=MAX_NEW_TOKENS)
        return completions[0], logprobs[0]
    finally:
        sampler.close()
        sampler = None
        gc.collect()


def _mean_gap(hf_model, prompt_ids: list, completion: list, logprobs: list) -> float:
    """Mean absolute gap between the sampler's log-probs and the HF model's, teacher-forced on the same tokens."""
    ids = torch.tensor([prompt_ids + completion])
    with torch.no_grad():
        log_softmax = torch.log_softmax(hf_model(ids).logits[0].float(), dim=-1)
    positions = torch.arange(len(prompt_ids) - 1, ids.shape[1] - 1)
    expected = log_softmax[positions, ids[0, positions + 1]]
    return (expected - torch.tensor(logprobs)).abs().mean().item()


@pytest.mark.timeout(0)
def test_update_weights_with_tp_shards_gives_the_hf_log_probs():
    tp = ttnn.get_num_devices()
    if tp < 2:
        pytest.skip("needs a mesh of two or more devices")
    prompt_ids = AutoTokenizer.from_pretrained(MODEL_ID).encode(PROMPT)
    hf_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    state = _export_state(hf_model)

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, tp), trace_region_size=_TRACE_REGION_SIZE)
    try:
        boot_gap = _mean_gap(hf_model, prompt_ids, *_sample(mesh, tp, prompt_ids, state=None))
        update_gap = _mean_gap(hf_model, prompt_ids, *_sample(mesh, tp, prompt_ids, state=state))
    finally:
        gc.collect()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    print(f"mean log-prob gap to HF: HF boot {boot_gap:.4f}, TP update {update_gap:.4f}")
    assert update_gap < max(2 * boot_gap, 0.05)
