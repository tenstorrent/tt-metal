# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4's LM head final logit soft cap (30), against the vLLM golden trace ``vllm-97854ebb-8193tok`` (bf16,
H200): ``topk_indices`` / ``topk_logprobs`` (after the soft cap). Layer 0's accuracy, dense FFN included, is
test_mistral_large_4_trace.py's.

Soft cap: the host tail (``execute_tail_host``) on hand values and on the trace; the device LM head (TtLMHead, the
model's vocab 204800 column-parallel on the 4x4 ring, the checkpoint's weight) on the trace's last-layer hidden
states. Top-1 does not depend on the cap (tanh is monotonic), so the gate is the error of the log-probabilities at the
trace's top-100 tokens. The mutation (no cap) must fail it: 16-30 nats mean error, against 0.016-0.05 on the host and 0.11 on the device.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from functools import cache
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import INDEX_FILE
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
from models.demos.deepseek_v3_d_p.tests.test_mla import _ML4_FABRIC_PAYLOAD
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.transformer_helpers import execute_tail_host

CONFIG = mistral_large_4_hf_config()
ADAPTER = MistralLarge4Adapter()
CHECKPOINT_DIR = Path(ADAPTER.hf_model_path)
# The adapter's golden trace (PREFILL_TRACE_DIR overrides); its reader, debug_trace_io.py, sits one level up.
TRACE_DIR = Path(os.environ.get("PREFILL_TRACE_DIR") or ADAPTER.test_prefill_trace_default)
TRACE_ROOT = TRACE_DIR.parent
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))

MESH_SHAPE, SP_AXIS, TP_AXIS = (4, 4), 0, 1
NUM_LINKS = 1  # the prefill runtime's default

needs_checkpoint = pytest.mark.skipif(
    not (CHECKPOINT_DIR / INDEX_FILE).is_file(),
    reason=f"no Mistral Large 4 checkpoint at {CHECKPOINT_DIR}",
)
needs_trace = pytest.mark.skipif(not (TRACE_DIR / "index.json").is_file(), reason=f"no golden trace at {TRACE_DIR}")

_ML4_STAGE_4X4 = pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            MESH_SHAPE,
            torus_x_device_params(
                fabric_payload_size=_ML4_FABRIC_PAYLOAD, l1_small_size=MistralLarge4Config.L1_SMALL_SIZE
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=MESH_SHAPE, topology="mesh-4x4"),
            id="torus-x-4x4-sp0",
        ),
    ],
    indirect=True,
)

# Gates (proposed by the implementer from the measurements in the work notes; the owner decides).
# Mean |log p - log p_trace| over the trace's top-100 tokens: device 0.114 on 32 steps (host 0.054 on the same steps,
# 0.016-0.050 on 8), no cap 16.1 (host, 8 steps) and 29.9 (device, 32 steps).
LOGPROB_MEAN_ERROR_GATE = 0.15
# Top-1 agreement with the trace over the checked rows (the cap does not move it).
TOP1_AGREEMENT_GATE = 0.9
# ttnn.softcap against torch on the same bf16 logits: bf16's spacing in [16, 32) is 0.125, so two ulps.
SOFTCAP_OP_MAX_ERROR = 0.25


# ---------------------------------------------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------------------------------------------


@cache
def _trace():
    """The trace's own reader (debug_trace_io.py next to the traces), loaded without touching sys.path."""
    spec = importlib.util.spec_from_file_location("ml4_debug_trace_io", TRACE_ROOT / "debug_trace_io.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up there
    spec.loader.exec_module(module)
    return module.ChunkedTraceReader(TRACE_DIR)


def _topk_hidden_rows(reader, steps: int) -> list[int]:
    """Hidden-state row whose logits the trace's top-k row ``s`` records: the last row of engine step ``s``."""
    return [reader.step_rows(s)[1] - 1 for s in range(steps)]


def _final_norm(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The model's final norm in fp32, by the oracle."""
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4.attention import rms_norm

    return rms_norm(hidden.float(), weight.float(), CONFIG.rms_norm_eps)


def _logprob_error(logits: torch.Tensor, reader, steps: int) -> tuple[float, float, float]:
    """(mean, max) |log p - log p_trace| at the trace's top-k tokens, and top-1 agreement, over ``steps`` rows."""
    indices = reader.get_topk_indices(rows=slice(0, steps)).long()
    expected = reader.get_topk_logprobs(rows=slice(0, steps)).float()
    logprobs = torch.log_softmax(logits.float(), dim=-1).gather(1, indices)
    error = (logprobs - expected).abs()
    top1 = (logits.argmax(-1) == indices[:, 0]).float().mean().item()
    return error.mean().item(), error.max().item(), top1


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1].item()


@cache
def _checkpoint():
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint

    return ML4Checkpoint(CHECKPOINT_DIR)


# ---------------------------------------------------------------------------------------------------------------
# Soft cap on the host tail
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_execute_tail_host_softcap_hand_values(dtype):
    """A unit hidden row (RMS 1, unit norm gain) makes the logits the LM head's row sums: 0, 15, 60, -300. Capped at
    30: 0, 30 tanh(0.5) = 13.8635, 30 tanh(2) = 28.9208, -30 tanh(10) = -30.0000. Uncapped they are unchanged."""
    hidden = torch.ones(1, 2)
    norm = torch.ones(2)
    head = torch.tensor([[0.0, 0.0], [7.5, 7.5], [30.0, 30.0], [-150.0, -150.0]])
    args = (1, "right", norm, head, 0.0, dtype)
    capped = execute_tail_host(hidden, *args, final_logit_softcapping=30.0).float()
    tol = 1e-4 if dtype == torch.float32 else 0.25  # bf16 spacing at 16..32 is 0.125
    assert torch.allclose(capped, torch.tensor([0.0, 13.8635, 28.9208, -30.0]), atol=tol), capped
    assert torch.equal(execute_tail_host(hidden, *args).float(), torch.tensor([0.0, 15.0, 60.0, -300.0]))


@needs_checkpoint
@needs_trace
def test_execute_tail_host_softcap_matches_the_trace():
    """The host tail with the config's cap reproduces the trace's top-100 log-probabilities on its first steps (bf16,
    as the trace ran); without the cap it fails the same gate."""
    reader, ckpt = _trace(), _checkpoint()
    norm, head = ckpt.final_norm(), ckpt.lm_head()
    steps = 8
    rows = _topk_hidden_rows(reader, steps)
    hidden = torch.cat([reader.get_decoder_output(CONFIG.num_hidden_layers - 1, rows=r).reshape(1, -1) for r in rows])
    results = {}
    for cap in (CONFIG.final_logit_softcapping, None):
        logits = torch.stack(
            [
                execute_tail_host(
                    h[None], 1, "right", norm, head, CONFIG.rms_norm_eps, torch.bfloat16, final_logit_softcapping=cap
                )
                for h in hidden
            ]
        )
        results[cap] = _logprob_error(logits, reader, steps)
        logger.info(
            f"host tail, cap {cap}: mean/max |dlogp| {results[cap][0]:.4f}/{results[cap][1]:.4f} top1 {results[cap][2]}"
        )
    mean, _, top1 = results[CONFIG.final_logit_softcapping]
    assert mean <= LOGPROB_MEAN_ERROR_GATE and top1 >= TOP1_AGREEMENT_GATE, results
    assert results[None][0] > LOGPROB_MEAN_ERROR_GATE, f"the uncapped mutation passed the gate: {results}"


# ---------------------------------------------------------------------------------------------------------------
# Soft cap on the device LM head
# ---------------------------------------------------------------------------------------------------------------


@_ML4_STAGE_4X4
@needs_checkpoint
@needs_trace
@pytest.mark.timeout(900)
def test_ml4_lm_head_softcap_vs_trace(mesh_device, device_params):
    """TtLMHead at the model's vocab (204800, column-parallel on the TP ring, as TtPrefillTransformer builds it) with
    the checkpoint's weight and the config's cap, on one tile of the trace's last-layer hidden states (32 steps, the
    host final norm): its log-probabilities meet the trace's top-100 gate. The same head without the cap (the code path
    of a model without one) must fail it."""
    from models.demos.deepseek_v3_d_p.tt.tt_lm_head import TtLMHead

    if MOCK:
        pytest.skip("device test")
    reader, ckpt = _trace(), _checkpoint()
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
        final_logit_softcapping=CONFIG.final_logit_softcapping,
    )
    assert head.final_logit_softcapping == 30.0
    tt_x = ttnn.from_torch(
        normed[None, None],
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(None, -1)),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        dtype=ttnn.bfloat16,
    )

    def run() -> torch.Tensor:
        out, _ = head(tt_x, None)
        logits = head.logit_to_host(out, device_id=0).reshape(steps, CONFIG.vocab_size).float()
        ttnn.deallocate(out)
        return logits

    capped_logits = run()
    head.final_logit_softcapping = None  # the mutation: the uncapped path every other model takes
    uncapped_logits = run()
    capped, uncapped = (_logprob_error(x, reader, steps) for x in (capped_logits, uncapped_logits))
    # The cap op alone: the device's capped logits against the host cap of the device's own uncapped logits.
    cap = CONFIG.final_logit_softcapping
    exact_cap = torch.tanh(uncapped_logits / cap) * cap
    cap_op_error = (capped_logits - exact_cap).abs().max().item()
    # The device matmul with an exact cap: capped minus this is the cap op's share of the error against the trace.
    matmul_floor = _logprob_error(exact_cap, reader, steps)
    logger.info(
        f"device LM head: capped mean/max |dlogp| top1 {capped}; uncapped {uncapped}; "
        f"device matmul + exact cap {matmul_floor}; softcap op max |error| {cap_op_error:.4f}"
    )
    assert capped[0] <= LOGPROB_MEAN_ERROR_GATE and capped[2] >= TOP1_AGREEMENT_GATE, capped
    assert uncapped[0] > LOGPROB_MEAN_ERROR_GATE, f"the uncapped mutation passed the gate: {uncapped}"
    assert cap_op_error <= SOFTCAP_OP_MAX_ERROR, cap_op_error
