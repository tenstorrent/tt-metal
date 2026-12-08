# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4's dense layer 0 (SwiGLU FFN 6144 -> 24576) and the LM head's final logit soft cap (30).

References: the CPU oracle (reference/mistral_large_4: ``ml4_dense_ffn``, ``ml4_attention``) on the real checkpoint,
and the vLLM golden trace ``vllm-97854ebb-8193tok`` (bf16, H200): ``decoder_input_layer_0`` ->
``decoder_output_layer_0`` for layer 0, and ``topk_indices`` / ``topk_logprobs`` (after the soft cap) for the head.

Dense FFN (TtFfn, as TtPrefillBlock builds it for ML4: fused TP collectives, bfloat8_b weights):
  * synthetic weights at the model's shape, one chunk's rows and four chunks' (a packed forward), vs ``ml4_dense_ffn``;
  * real layer-0 weights from the .2.4 TTNN cache, teacher-forced: the trace's layer-0 input, the oracle's attention
    half (the full layer-0 block cannot start yet, .2.21), then the device FFN half vs the oracle's FFN and, with the
    oracle's residual, vs the trace's layer-0 output. The oracle half is recomputed on the host by every test that
    needs it (about 5 s), so it always reflects the current oracle and checkpoint.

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
CHUNK_ROWS_PER_CHIP = 2560 // MESH_SHAPE[SP_AXIS]  # the 4x4 manifest's PREFILL_CHUNK_SIZE over SP
LAYER0_TOKENS = 2560  # one 4x4 chunk of the trace's tokens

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
FFN_SYNTHETIC_PCC_GATE = 0.99
FFN_REAL_PCC_GATE = 0.99
LAYER0_OUTPUT_PCC_GATE = 0.99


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


# ---------------------------------------------------------------------------------------------------------------
# Dense FFN (layer 0)
# ---------------------------------------------------------------------------------------------------------------


def _tt_ffn(mesh_device, device_params, **weights_source):
    """TtFfn as TtPrefillBlock builds ML4's layer 0."""
    from models.demos.deepseek_v3_d_p.tt.tt_ffn import TtFfn

    ffn = TtFfn(
        mesh_device=mesh_device,
        emb_dim=CONFIG.hidden_size,
        hidden_dim=CONFIG.intermediate_size,
        num_links=NUM_LINKS,
        topology=per_axis_topology(device_params["fabric_config"])[TP_AXIS],
        tp_axis=TP_AXIS,
        fuse_tp_collectives=MistralLarge4Config.FUSE_DENSE_FFN_TP_COLLECTIVES,
        **weights_source,
    )
    assert ffn.fuses_tp_collectives, "ML4's dense FFN runs with fused TP collectives; this mesh did not take them"
    return ffn


def _run_ffn(mesh_device, ffn, x: torch.Tensor) -> torch.Tensor:
    """``x`` [rows, hidden], rows split over SP, hidden over TP (the block's layout); returns [rows, hidden]."""
    dims = (-2, -1) if SP_AXIS == 0 else (-1, -2)
    tt_x = ttnn.from_torch(
        x.to(torch.bfloat16)[None, None],
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=dims),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        dtype=ttnn.bfloat16,
    )
    out = ffn(tt_x)
    result = ttnn.to_torch(
        out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=mesh_device.shape, dims=dims)
    )
    ttnn.deallocate(out)
    ttnn.deallocate(tt_x)
    return result.reshape(x.shape).float()


@_ML4_STAGE_4X4
@pytest.mark.parametrize("chunks", [1, 4], ids=["chunk", "packed4"])
def test_ml4_dense_ffn_synthetic(mesh_device, device_params, chunks):
    """Synthetic weights at the model's shape (6144 -> 24576 -> 6144), ``chunks`` chunks' rows per SP chip."""
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4.ffn import ml4_dense_ffn

    if MOCK:
        pytest.skip("device test")
    g = torch.Generator().manual_seed(0)
    hidden, inter = CONFIG.hidden_size, CONFIG.intermediate_size
    weights = {
        "gate_proj": torch.randn(inter, hidden, generator=g) * hidden**-0.5,
        "up_proj": torch.randn(inter, hidden, generator=g) * hidden**-0.5,
        "down_proj": torch.randn(hidden, inter, generator=g) * inter**-0.5,
    }
    rows = chunks * CHUNK_ROWS_PER_CHIP * MESH_SHAPE[SP_AXIS]
    x = torch.randn(rows, hidden, generator=g).to(torch.bfloat16)
    expected = ml4_dense_ffn(weights, x.float())
    ffn = _tt_ffn(mesh_device, device_params, torch_weights=weights)
    pcc = _pcc(_run_ffn(mesh_device, ffn, x), expected)
    logger.info(f"dense FFN synthetic, {chunks} chunk(s): PCC {pcc:.6f}")
    assert pcc >= FFN_SYNTHETIC_PCC_GATE, pcc


def _layer0_reference() -> dict[str, torch.Tensor]:
    """The trace's first LAYER0_TOKENS layer-0 inputs through the oracle's attention half (real layer-0 weights,
    fp32): ``h_mid`` (input + attention), ``ffn_in`` (post-attention norm), ``ffn_out`` (the oracle's dense FFN) and
    the trace's ``layer_out``, each [tokens, hidden]. Not cached: a cache keyed by less than the oracle's code and
    the checkpoint could serve a stale reference, and the recompute takes about 5 s."""
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4 import ML4Dims, ml4_attention, ml4_dense_ffn
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4.attention import rms_norm

    logger.info(f"computing the layer-0 reference over {LAYER0_TOKENS} tokens (CPU, fp32)")
    reader, ckpt = _trace(), _checkpoint()
    dims = ML4Dims.from_hf_attr_config(CONFIG)
    weights = ckpt.layer(0)
    x = reader.get_decoder_input(0, rows=slice(0, LAYER0_TOKENS)).float()[None]
    attention = ml4_attention(
        dims,
        0,
        weights["attention"],
        rms_norm(x, weights["input_layernorm"].float(), dims.rms_norm_eps),
        lerope_alpha=ckpt.lerope_alpha(),
    )
    h_mid = x + attention.output
    ffn_in = rms_norm(h_mid, weights["post_attention_layernorm"].float(), dims.rms_norm_eps)
    return {
        "h_mid": h_mid[0],
        "ffn_in": ffn_in[0],
        "ffn_out": ml4_dense_ffn(weights["ffn"], ffn_in)[0],
        "layer_out": reader.get_decoder_output(0, rows=slice(0, LAYER0_TOKENS)).float(),
    }


@needs_checkpoint
@needs_trace
def test_layer0_reference_reproduces_the_trace():
    """Host-only: the oracle's layer 0 on the trace's input
    reproduces the trace's layer-0 output, so the reconstructed FFN input is the trace's."""
    ref = _layer0_reference()
    pcc = _pcc(ref["h_mid"] + ref["ffn_out"], ref["layer_out"])
    logger.info(f"oracle layer 0 vs trace: PCC {pcc:.6f}")
    assert pcc >= LAYER0_OUTPUT_PCC_GATE, pcc


@_ML4_STAGE_4X4
@needs_checkpoint
@needs_trace
@pytest.mark.timeout(900)
def test_ml4_dense_ffn_layer0_vs_trace(monkeypatch, mesh_device, device_params):
    """Real layer-0 FFN from the TTNN weight cache (.2.4) on the oracle's post-attention norm of the trace's first 2560
    tokens (the FFN half of layer 0, teacher-forced): vs the oracle's FFN, and with the oracle's residual vs the
    trace's layer-0 output."""
    from models.demos.deepseek_v3_d_p.tt.runners import mistral_large_4_weights as W

    if MOCK:
        pytest.skip("device test")
    root = os.environ.get(ADAPTER.ttnn_cache_env)
    if not root:
        pytest.skip(f"set {ADAPTER.ttnn_cache_env} to the root of a prepared Mistral Large 4 cache")
    monkeypatch.setenv("PREFILL_TTNN_CACHE", root)
    cache = ADAPTER.weight_cache_path(MESH_SHAPE, SP_AXIS)
    assert W.layer_cache_complete(cache, 0, mesh_device, CONFIG), f"build layer 0's cache in {cache} first"
    ref = _layer0_reference()
    ffn = _tt_ffn(mesh_device, device_params, weight_cache_path=cache, cache_name_prefix="layer_0.ffn")
    out = _run_ffn(mesh_device, ffn, ref["ffn_in"])
    ffn_pcc = _pcc(out, ref["ffn_out"])
    layer_pcc = _pcc(ref["h_mid"] + out, ref["layer_out"])
    logger.info(f"layer-0 FFN: PCC vs oracle {ffn_pcc:.6f}; h_mid + FFN vs trace layer-0 output {layer_pcc:.6f}")
    assert ffn_pcc >= FFN_REAL_PCC_GATE, ffn_pcc
    assert layer_pcc >= LAYER0_OUTPUT_PCC_GATE, layer_pcc
