# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check Mistral Large 4's final logit soft cap against the vLLM trace ``vllm-97854ebb-8193tok`` (bf16, H200).

ML4 prefill ends at the KV cache, so this standalone test applies the cap to the device LM head's output.
The cap is monotonic and preserves top-1. The trace's top-100 log-probabilities distinguish the capped logits
from the uncapped control.
"""

from __future__ import annotations

from functools import cache

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tests.ml4_trace import (
    CHECKPOINT_DIR,
    MOCK,
    NUM_LINKS,
    needs_checkpoint,
    needs_trace,
    trace_reader,
)
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_large_4 import ML4_STAGE_4X4
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology

CONFIG = mistral_large_4_hf_config()
# Two 4x4 runs at b17fed0a59a, 32 steps each. Mean absolute log-probability error on the trace's top 100
# was 0.11372 with the cap and 29.89473 without. Top-1 agreement was 1.0 in both cases.
LOGPROB_MEAN_ERROR_GATE = 0.15
TOP1_AGREEMENT_GATE = 0.9
# ttnn.softcap vs torch on the same BF16 logits had max error 0.0844. Two BF16 ulps in [16, 32) give 0.25.
SOFTCAP_OP_MAX_ERROR = 0.25


def _topk_hidden_rows(reader, steps: int) -> list[int]:
    """Hidden-state row whose logits the trace's top-k row ``s`` records: the last row of engine step ``s``."""
    return [reader.step_rows(s)[1] - 1 for s in range(steps)]


def _final_norm(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.rms_norm(hidden.float(), (CONFIG.hidden_size,), weight.float(), CONFIG.rms_norm_eps)


def _logprob_error(logits: torch.Tensor, reader, steps: int) -> tuple[float, float, float]:
    """(mean, max) |log p - log p_trace| at the trace's top-k tokens, and top-1 agreement, over ``steps`` rows."""
    indices = reader.get_topk_indices(rows=slice(0, steps)).long()
    expected = reader.get_topk_logprobs(rows=slice(0, steps)).float()
    logprobs = torch.log_softmax(logits.float(), dim=-1).gather(1, indices)
    error = (logprobs - expected).abs()
    top1 = (logits.argmax(-1) == indices[:, 0]).float().mean().item()
    return error.mean().item(), error.max().item(), top1


@cache
def _checkpoint():
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint

    return ML4Checkpoint(CHECKPOINT_DIR)


# ---------------------------------------------------------------------------------------------------------------
# Soft cap on the device LM head
# ---------------------------------------------------------------------------------------------------------------


@ML4_STAGE_4X4
@needs_checkpoint
@needs_trace
@pytest.mark.timeout(900)
def test_ml4_lm_head_softcap_vs_trace(mesh_device, device_params):
    """Project one tile of final hidden states with the checkpoint's column-parallel head on a 4x4 mesh.
    Only the capped logits should meet the trace's log-probability gate."""
    from models.demos.deepseek_v3_d_p.tt.tt_lm_head import TtLMHead

    if MOCK:
        pytest.skip("device test")
    reader, ckpt = trace_reader(), _checkpoint()
    steps = ttnn.TILE_SIZE
    rows = _topk_hidden_rows(reader, steps)
    hidden = torch.cat([reader.get_decoder_output(CONFIG.num_hidden_layers - 1, rows=r).reshape(1, -1) for r in rows])
    normed = _final_norm(hidden, ckpt.final_norm()).to(torch.bfloat16)

    head = TtLMHead(
        mesh_device=mesh_device,
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        emb_dim=CONFIG.hidden_size,
        vocab_size=CONFIG.vocab_size,
        torch_weight=ckpt.lm_head(),
        num_links=NUM_LINKS,
        topology=per_axis_topology(device_params["fabric_config"])[TP_AXIS],
        is_column_parallel=True,
    )
    tt_x = ttnn.from_torch(
        normed[None, None],
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(None, -1)),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        dtype=ttnn.bfloat16,
    )

    def read_logits(out: ttnn.Tensor) -> torch.Tensor:
        logits = head.logit_to_host(out, device_id=0).reshape(steps, CONFIG.vocab_size).float()
        ttnn.deallocate(out)
        return logits

    cap = CONFIG.final_logit_softcapping
    assert cap == 30.0
    tt_logits, _ = head(tt_x, None)
    capped_logits = read_logits(ttnn.softcap(tt_logits, cap))
    uncapped_logits = read_logits(tt_logits)
    capped, uncapped = (_logprob_error(x, reader, steps) for x in (capped_logits, uncapped_logits))
    # The cap op alone: the device's capped logits against the host cap of the device's own uncapped logits.
    exact_cap = torch.tanh(uncapped_logits / cap) * cap
    cap_op_error = (capped_logits - exact_cap).abs().max().item()
    # The device matmul with an exact cap: capped minus this is the cap op's share of the error against the trace.
    matmul_floor = _logprob_error(exact_cap, reader, steps)
    logger.info(
        f"device LM head: capped mean/max |dlogp| top1 {capped}; uncapped {uncapped}; "
        f"device matmul + exact cap {matmul_floor}; softcap op max |error| {cap_op_error:.4f}"
    )
    assert capped[0] <= LOGPROB_MEAN_ERROR_GATE and capped[2] >= TOP1_AGREEMENT_GATE, capped
    assert uncapped[0] > LOGPROB_MEAN_ERROR_GATE, f"the uncapped control passed the gate: {uncapped}"
    assert cap_op_error <= SOFTCAP_OP_MAX_ERROR, cap_op_error
