# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The oracle's real layers against the golden vLLM trace of the released model, teacher-forced.

Each layer gets the trace's own input for the first ``TOKENS`` positions of the coherent prompt, and
its output, latent KV and indexer selection are compared with what vLLM recorded. This is a check
independent of HF transformers: vLLM is a second implementation, run on GPUs from the same
checkpoint. It is not an exact reference for the oracle: vLLM computes in bf16 with fp8 weights,
dynamic fp8 activations and an fp8 KV cache, and the trace is stored in bf16, so agreement is to
about 1-6% of a layer's update, and to about 99% of the selected keys, not to rounding.

What this comparison can see was measured on layer 1 (the negative control below): a wrong indexer
SSMax or LeRoPE alpha drops the selection overlap from 0.99 to 0.87. It cannot see a missing
attention SSMax there (update PCC 0.99986 against 0.99989); that is the HF comparison's job.

Skips when the trace (``ML4_TRACE_DIR``, by default the Weka path) or the checkpoint is absent.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.mistral_large_4 import (
    ml4_attention,
    ml4_decoder_layer,
    ml4_decoder_layer_state,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.attention import rms_norm
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.tests.real_checkpoint import REAL_LAYERS, open_checkpoint

TRACE_ROOT = Path(os.environ.get("ML4_TRACE_DIR", "/mnt/weka/model-weights/llm/ref-data/debug_traces/mistral_large_4"))
TRACE = "vllm-97854ebb-8193tok"
TOKENS = 4096  # twice index_topk, so the later half of the queries drop keys
ROWS = slice(0, TOKENS)
# Bounds sit below the values measured at 4096 tokens (printed by the test): update PCC 0.99839 to
# 0.99999, selection overlap 0.98987 to 0.99800, latent and rotated-key PCC 0.999996 or more.
MIN_UPDATE_PCC = 0.995
MIN_LATENT_PCC = 0.9999
MIN_SELECTION_OVERLAP = 0.97
DETECTED_SELECTION_OVERLAP = 0.92


@pytest.fixture(scope="module")
def trace():
    reader_file = TRACE_ROOT / "debug_trace_io.py"
    if not reader_file.is_file():
        pytest.skip(f"golden trace not available at {TRACE_ROOT}")
    spec = importlib.util.spec_from_file_location("ml4_debug_trace_io", reader_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module.ChunkedTraceReader(str(TRACE_ROOT / TRACE))


@pytest.fixture(scope="module")
def checkpoint():
    return open_checkpoint()


def _pcc(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return torch.corrcoef(torch.stack([actual.flatten().double(), expected.flatten().double()]))[0, 1].item()


def _selection_overlap(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Fraction of the trace's selected (query, key) pairs that ``actual`` ``[tokens, k]`` also selected."""
    tokens = actual.shape[0]
    selected = torch.zeros(2, tokens, tokens + 1, dtype=torch.bool)
    for side, topk in enumerate((actual, expected)):
        selected[side].scatter_(1, torch.where(topk >= 0, topk, tokens), True)
    selected = selected[:, :, :tokens]
    return ((selected[0] & selected[1]).sum() / selected[1].sum()).item()


def _trace_selection(checkpoint, trace, layer: int) -> torch.Tensor:
    """The trace's selection ``[tokens, index_topk]`` in force on ``layer``: the nearest indexer layer's."""
    dims = checkpoint.dims
    indexer_layer = max(i for i in range(layer + 1) if dims.runs_indexer[i])
    return trace.get_dsa_topk_indices(indexer_layer, rows=ROWS).long()


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("layer", REAL_LAYERS)
def test_real_layer_matches_the_vllm_trace(checkpoint, trace, layer):
    dims, alpha = checkpoint.dims, checkpoint.lerope_alpha()
    layer_input = trace.get_decoder_input(layer, rows=ROWS).float()[None]
    arguments = {}
    if dims.shares_kv(layer):
        source = dims.kv_source_layers[layer]
        source_input = trace.get_decoder_input(source, rows=ROWS).float()[None]
        arguments["shared_kv"] = ml4_decoder_layer_state(
            dims, source, checkpoint.layer(source), source_input, lerope_alpha=alpha
        ).kv
    if not dims.runs_indexer[layer]:
        arguments["prev_topk"] = _trace_selection(checkpoint, trace, layer)[None]
    with torch.no_grad():
        result = ml4_decoder_layer(dims, layer, checkpoint.layer(layer), layer_input, lerope_alpha=alpha, **arguments)
    expected = trace.get_decoder_output(layer, rows=ROWS).float()
    # The residual stream dominates a layer's output, so compare what the layer added.
    update_pcc = _pcc(result.output[0] - layer_input[0], expected - layer_input[0])
    message = f"layer {layer}: update PCC {update_pcc:.6f}"
    assert update_pcc > MIN_UPDATE_PCC, message
    if dims.runs_indexer[layer]:
        overlap = _selection_overlap(result.topk[0], _trace_selection(checkpoint, trace, layer))
        message += f", selection overlap {overlap:.6f}"
        assert overlap > MIN_SELECTION_OVERLAP, message
    if result.state.kv is not None:
        recorded = trace.get_kv(layer, rows=ROWS).float()
        latent_pcc = _pcc(result.state.kv.k_pass, recorded[:, : dims.kv_lora_rank])
        message += f", latent PCC {latent_pcc:.6f}"
        assert latent_pcc > MIN_LATENT_PCC, message
        if dims.rope_dim(layer):
            # The trace's rotated key part is in the oracle's (HF's) channel order.
            rotated_pcc = _pcc(result.state.kv.k_rot, recorded[:, dims.kv_lora_rank :])
            message += f", rotated key PCC {rotated_pcc:.6f}"
            assert rotated_pcc > MIN_LATENT_PCC, message
    print(message)


@pytest.mark.timeout(900)
def test_trace_selection_detects_a_wrong_indexer_scale_or_alpha(checkpoint, trace):
    """Negative control on layer 1's attention: without the indexer SSMax, or with LeRoPE alpha 0,
    the oracle's selection no longer overlaps the trace's."""
    dims, alpha = checkpoint.dims, checkpoint.lerope_alpha()
    weights = checkpoint.layer(1)
    attention = weights["attention"]
    layer_input = trace.get_decoder_input(1, rows=ROWS).float()[None]
    normed = rms_norm(layer_input, weights["input_layernorm"], dims.rms_norm_eps)
    recorded = _trace_selection(checkpoint, trace, 1)

    def overlap(changed: dict, lerope_alpha=alpha) -> float:
        with torch.no_grad():
            result = ml4_attention(dims, 1, {**attention, **changed}, normed, lerope_alpha=lerope_alpha)
        return _selection_overlap(result.topk[0], recorded)

    scale, bias = attention["indexer.softmax_scaling.scale"], attention["indexer.softmax_scaling.bias"]
    no_ssmax = overlap(
        {
            "indexer.softmax_scaling.scale": torch.zeros_like(scale),
            "indexer.softmax_scaling.bias": torch.ones_like(bias),
        }
    )
    no_alpha = overlap({}, lerope_alpha=torch.zeros_like(alpha))
    print(f"layer 1 selection overlap: without indexer SSMax {no_ssmax:.6f}, with alpha 0 {no_alpha:.6f}")
    assert overlap({}) > MIN_SELECTION_OVERLAP
    assert no_ssmax < DETECTED_SELECTION_OVERLAP and no_alpha < DETECTED_SELECTION_OVERLAP
