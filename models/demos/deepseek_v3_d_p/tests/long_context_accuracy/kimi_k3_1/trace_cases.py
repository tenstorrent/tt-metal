# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 deep layers teacher-fed from the 1M vLLM trace (``TRACE_1M``), every row scored against the GPU: DSA layer
92 (``DSA_TRACE_CASE``) and MoE layers 12, 48, 84, 92 (``MOE_TRACE_CASES``), run by ``test_trace_feed.py``.

The FP64 chain (``cases.py``) covers layers 0-3 only; deeper layers have no FP64 golden. The 1M trace records their
inputs (``layer_input/``), so each layer runs alone on its exact GPU input, and its device error versus context
position is that layer's own. The reference is the GPU's result, not exact arithmetic (``vllm_trace.VllmTrace``), and
inputs and references come from this one trace only (another run of the prompt diverges from row 2,048 on).

The inputs are what the layer's module reads, after its RMSNorm (vLLM fuses ``input_layernorm`` and
``post_attention_layernorm`` into the AttnRes kernel, so the tracer records their output): ``attn_input_layer_92`` the
DSA input, ``post_attn_norm_layer_L`` the MoE input (the gate's). Each chunk's input is checked before the device runs
it (``block_input``, fail closed, one ``LC_INPUT_CHECK`` line per chunk) against what the trace recorded downstream of it,
recomputed on ``CHECK_ROWS`` rows spread over the chunk:

* DSA: the KV latent, its rope part and the index key, from the input and the layer's checkpoint weights in FP64
  (``golden_producer.layer_keys``), PCC >= ``DSA_INPUT_PCC`` against ``kv_post_transform_layer_92`` /
  ``indexer_k_layer_92`` (measured >= 0.999997 at rows 0, 500K and 1044K);
* MoE: the FP64 router (``golden_producer.route64``) recalls the trace's top-16 (``expert_ids_layer_L``, the tracer's
  gate recompute) on average >= ``MOE_INPUT_RECALL`` (measured: identical sets on 191 of 192 rows).

Scored by ``DsaTraceScorer`` (attention output against ``attn_output_layer_92``, selection against the trace's
``dsa_topk_*``, caches against its keys) and ``MoeScorer`` (MoE output against ``decoder_output_layer_L``, the FFN output
alone; routing against ``expert_ids`` / ``expert_weights``, whose ids are best first by choice score), per 16K window.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from loguru import logger

from models.demos.common.prefill.long_context_accuracy.acceptance_bars import AcceptanceBar, GrowthBar
from models.demos.common.prefill.long_context_accuracy.block import (
    ContextBars,
    GoldenIdentity,
    LongContextCase,
    PreparedCase,
)
from models.demos.common.prefill.long_context_accuracy.dsa.scorer import WINDOW
from models.demos.common.prefill.long_context_accuracy.dsa.trace_scorer import DsaTraceScorer, TraceNames
from models.demos.common.prefill.long_context_accuracy.fp64_golden import Fp64Golden
from models.demos.common.prefill.long_context_accuracy.moe.scorer import MoeScorer
from models.demos.common.prefill.long_context_accuracy.topk_selection import topk_hits, topk_recall
from models.demos.common.prefill.long_context_accuracy.vllm_trace import VllmTrace
from models.demos.common.prefill.long_context_accuracy.windowed_errors import pcc, row_sums
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.blocks import KimiK31DsaBlock, KimiK31MoeBlock
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.cases import (
    K31_CHUNK,
    K31_PLACEMENT,
    MOE_BARS,
    MOE_WINDOW,
    k31_checkpoint,
)
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.golden_producer import (
    Dims,
    checkpoint_tensors,
    layer_keys,
    route64,
)

# War and Peace + Les Misérables, 1,044,480 prompt tokens, captured with the layer inputs (bit_sculpt release
# moonshotai/kimi-k31-pro-1m-v2); under ``vllm_trace.trace_root()``.
TRACE_1M = "kimi_k31_pro_1m_v2/vllm-b2eba995-1048576tok"
MODEL_ID = "Kimi-K3.1-Pro"  # (the checkpoint directory the tracer loaded)
DSA_LAYER = 92
MOE_LAYERS = (12, 48, 84, 92)
# Context lengths in rows: a 20K rung (8 chunks) and the whole prompt (408 chunks).
CONTEXT_LENGTHS = (20480, 1044480)

CHECK_ROWS = 64  # input-check rows per chunk, evenly spread
DSA_INPUT_PCC = 0.9999
# Not 1: the trace's routing is the tracer's own gate recompute, whose numerics differ slightly from the FP64 router
# (on the 128K v2 trace's rebuilt inputs: >= 0.988 every segment, means 0.993-0.996).
MOE_INPUT_RECALL = 0.98
# The layer's checkpoint tensors the input checks read, under ``self_attn.`` / ``block_sparse_moe.``.
DSA_KEYS = (
    "kv_a_proj_with_mqa.weight",
    "kv_a_layernorm.weight",
    "indexer.wk.weight",
    "indexer.k_norm.weight",
    "indexer.k_norm.bias",
)
MOE_GATE = ("gate.weight", "gate.e_score_correction_bias")


def check_rows(n: int) -> torch.Tensor:
    """``CHECK_ROWS`` rows (fewer if ``n`` is smaller) evenly spread over ``[0, n)``, both ends included."""
    return torch.linspace(0, n - 1, min(CHECK_ROWS, n)).round().long().unique()


def dsa_input_check(x: torch.Tensor, keys: torch.Tensor, index_key: torch.Tensor, w: Mapping, dims: Dims) -> dict:
    """PCC of the KV latent, its rope part and the index key recomputed in FP64 from the normed input rows ``x``
    against the trace's ``keys`` (latent then rope) and ``index_key`` of the same rows."""
    got = layer_keys(x, w, dims)
    return {
        "latent_pcc": pcc(row_sums(keys[:, : dims.lora], got["latent"])),
        "kpe_pcc": pcc(row_sums(keys[:, dims.lora :], got["kpe"])),
        "index_key_pcc": pcc(row_sums(index_key, got["index_key"])),
    }


def moe_input_check(x: torch.Tensor, expert_ids: torch.Tensor, gate: torch.Tensor, bias: torch.Tensor) -> dict:
    """Mean recall of the trace's top-k ``expert_ids`` by the FP64 router on the gate input rows ``x``, and the
    fraction of rows whose set is identical."""
    want = expert_ids.long()
    ids, _, _ = route64(x.double(), gate, bias, want.shape[1])
    recall = topk_recall(topk_hits(ids, want), want)
    return {"router_recall": float(recall.mean()), "router_set_equal": float((recall == 1).float().mean())}


def checked(tag: str, lo: int, hi: int, values: dict, bars: Mapping[str, float]) -> None:
    """Log one chunk's input check and raise when a value is below its bar (NaN fails)."""
    logger.info(f"LC_INPUT_CHECK {tag} rows [{lo}, {hi}) " + " ".join(f"{k}={v:.7f}" for k, v in values.items()))
    failed = {k: values[k] for k, bar in bars.items() if not values[k] >= bar}
    if failed:
        raise ValueError(f"{tag}: the trace input of rows [{lo}, {hi}) fails its check {failed} (bars {dict(bars)})")


# --- DSA layer 92 ----------------------------------------------------------------------------------------------------

DSA_NAMES = TraceNames(
    output=f"attn_output_layer_{DSA_LAYER}",
    keys=f"kv_post_transform_layer_{DSA_LAYER}",
    index_key=f"indexer_k_layer_{DSA_LAYER}",
    selection=f"dsa_topk_indices_layer_{DSA_LAYER}",
    selection_scores=f"dsa_topk_scores_layer_{DSA_LAYER}",
)
DSA_INPUT = f"attn_input_layer_{DSA_LAYER}"
# Bars against the GPU, per window: PROPOSED (owner decision pending; #66744's, measured at 10K and 128K on the v2
# traces' rebuilt layer-92 input): per-row attention NRMSE median <= 0.06 (measured 0.044-0.048 per 8K window, device
# 0.046 / GPU 0.032 against an fp32 recompute on 48 rows) and its worst window <= 1.15x the first; the caches' PCC
# latent / rope / index key >= 0.999 / 0.9999 / 0.999 (measured 0.99958 / 0.99999 / 0.99994); recall of the trace's
# top-2048 past row 2048 >= 0.85 and 1 below it; <= 1% of missed keys in the top half of the trace's selection.
DSA_TRACE_BARS = (
    AcceptanceBar("attn_nrmse_median", "max", 0.06),
    GrowthBar("attn_nrmse_median", 1.15),
    AcceptanceBar("kv_latent_pcc", "min", 0.999),
    AcceptanceBar("kv_rope_pcc", "min", 0.9999),
    AcceptanceBar("index_key_pcc", "min", 0.999),
    AcceptanceBar("recall_mean", "min", 0.85),
    AcceptanceBar("recall_min_below_topk", "min", 1.0),
    AcceptanceBar("miss_top_half_fraction", "max", 0.01),
)


def _prepare_dsa(trace: Fp64Golden, checkpoint: Path, context_len: int) -> PreparedCase:
    dims = Dims()
    loaded = checkpoint_tensors(checkpoint, DSA_LAYER, [f"self_attn.{n}" for n in DSA_KEYS])
    w = {n: loaded[f"self_attn.{n}"].double() for n in DSA_KEYS}
    tag = f"k31-l{DSA_LAYER}-dsa-trace"

    def block_input(lo: int, hi: int, rows: Mapping[str, torch.Tensor]) -> torch.Tensor:
        x = rows[DSA_INPUT]
        r = check_rows(hi - lo)
        values = dsa_input_check(x[r], rows[DSA_NAMES.keys][r], rows[DSA_NAMES.index_key][r], w, dims)
        checked(tag, lo, hi, values, {k: DSA_INPUT_PCC for k in values})
        return x

    return PreparedCase(
        identity=GoldenIdentity({"model": MODEL_ID}),
        scorer=DsaTraceScorer(DSA_NAMES, rows=context_len, lora=dims.lora, topk=dims.topk, window=WINDOW),
        input_tensors=(DSA_INPUT,),
        block_input=block_input,
        device_block=KimiK31DsaBlock(DSA_LAYER),
    )


DSA_TRACE_CASE = LongContextCase(
    id=f"k31-l{DSA_LAYER}-dsa-trace",
    golden_id=TRACE_1M,
    golden_reader=VllmTrace,
    placement=K31_PLACEMENT,
    chunk=K31_CHUNK,
    bars={n: ContextBars(run=DSA_TRACE_BARS) for n in CONTEXT_LENGTHS},
    checkpoint=k31_checkpoint,
    prepare=_prepare_dsa,
)


# --- MoE layers -----------------------------------------------------------------------------------------------------

# Bars: the FP64 chain's MoE bars (``cases.MOE_BARS``), which were proposed against the vLLM trace (#66749, 9 layers
# at 128K: per-row NRMSE window medians 0.068-0.185, recall >= 0.991, dropped weight 0.002-0.006). No growth bar: the
# MoE carries no state across chunks (a reverse-order run is bit-identical), so a trend over position is its inputs'.


def _prepare_moe(layer: int, trace: Fp64Golden, checkpoint: Path, context_len: int) -> PreparedCase:
    loaded = checkpoint_tensors(checkpoint, layer, [f"block_sparse_moe.{n}" for n in MOE_GATE])
    gate, bias = (loaded[f"block_sparse_moe.{n}"].double() for n in MOE_GATE)
    moe_input, expert_ids = f"post_attn_norm_layer_{layer}", f"expert_ids_layer_{layer}"
    tag = f"k31-l{layer}-moe-trace"

    def block_input(lo: int, hi: int, rows: Mapping[str, torch.Tensor]) -> torch.Tensor:
        x = rows[moe_input]
        r = check_rows(hi - lo)
        checked(
            tag, lo, hi, moe_input_check(x[r], rows[expert_ids][r], gate, bias), {"router_recall": MOE_INPUT_RECALL}
        )
        return x

    return PreparedCase(
        identity=GoldenIdentity({"model": MODEL_ID}),
        scorer=MoeScorer(
            output=f"decoder_output_layer_{layer}",
            expert_ids=expert_ids,
            expert_weights=f"expert_weights_layer_{layer}",
            window=MOE_WINDOW,
        ),
        input_tensors=(moe_input,),
        block_input=block_input,
        device_block=KimiK31MoeBlock(layer),
    )


def moe_trace_case(layer: int) -> LongContextCase:
    return LongContextCase(
        id=f"k31-l{layer}-moe-trace",
        golden_id=TRACE_1M,
        golden_reader=VllmTrace,
        placement=K31_PLACEMENT,
        chunk=K31_CHUNK,
        bars={n: ContextBars(run=MOE_BARS) for n in CONTEXT_LENGTHS},
        checkpoint=k31_checkpoint,
        prepare=lambda trace, checkpoint, context_len: _prepare_moe(layer, trace, checkpoint, context_len),
    )


MOE_TRACE_CASES: tuple[LongContextCase, ...] = tuple(moe_trace_case(layer) for layer in MOE_LAYERS)
TRACE_CASES: tuple[LongContextCase, ...] = (DSA_TRACE_CASE, *MOE_TRACE_CASES)
