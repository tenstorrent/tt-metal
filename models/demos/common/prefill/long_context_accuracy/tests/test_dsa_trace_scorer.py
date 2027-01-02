# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``dsa/trace_scorer.DsaTraceScorer`` on a hand case scored in two chunks: the attention's absolute and relative error,
recall past and below top-k, misses and their best reference rank in the window of their absolute row, the caches
against the reference's keys, the metric tiers (one tier per metric name), and the per-chunk causality contract. CPU
only, tiny dimensions."""

from __future__ import annotations

import math

import pytest
import torch

from models.demos.common.prefill.long_context_accuracy.block import METRIC_TIERS, BlockOutputs
from models.demos.common.prefill.long_context_accuracy.dsa.trace_scorer import DsaTraceScorer, TraceNames

NAMES = TraceNames(output="out", keys="keys", index_key="ik", selection="sel", selection_scores="scores")
TOPK, LORA = 2, 1

# 4 rows, hidden 2, keys = (latent, rope), top-2. Rows 0, 1 lie below top-k (every causal key on both sides).
REF_OUT = [[3.0, 4.0], [0.0, 2.0], [6.0, 8.0], [1.0, 0.0]]
DEV_OUT = [[3.0, 4.0], [0.0, 1.0], [6.0, 8.0], [1.0, 0.0]]  # (row 1 off by 1 in one element)
# Reference selection and scores; row 2 misses key 0 (reference rank 1 of 2), row 3 misses key 3 (rank 0 of 2).
REF_SEL = [[0, -1], [1, 0], [2, 0], [1, 3]]
REF_SCORES = [[1.0, -math.inf], [0.7, 0.3], [0.9, 0.5], [0.2, 0.8]]
DEV_SEL = [[0, -1], [0, 1], [2, 1], [1, 2]]
KEYS = [[1.0, 4.0], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0]]
INDEX_KEY = [[1.0], [0.0], [1.0], [0.0]]


def _chunk(lo: int, hi: int, dev_sel=DEV_SEL) -> tuple[BlockOutputs, dict[str, torch.Tensor]]:
    outputs = BlockOutputs(torch.tensor(DEV_OUT[lo:hi]), {"topk": torch.tensor(dev_sel[lo:hi])})
    rows = {
        "out": torch.tensor(REF_OUT[lo:hi], dtype=torch.bfloat16),
        "keys": torch.tensor(KEYS[lo:hi], dtype=torch.bfloat16),
        "ik": torch.tensor(INDEX_KEY[lo:hi], dtype=torch.bfloat16),
        "sel": torch.tensor(REF_SEL[lo:hi], dtype=torch.int32),
        "scores": torch.tensor(REF_SCORES[lo:hi]),
    }
    return outputs, rows


def test_a_run_reports_the_hand_case_per_window_and_tier() -> None:
    scorer = DsaTraceScorer(NAMES, rows=4, lora=LORA, topk=TOPK, window=2)
    for lo, hi in ((0, 2), (2, 4)):
        assert not scorer.score_chunk(lo, *_chunk(lo, hi)).violations
    kv = torch.tensor(KEYS)
    kv[3, 0] = 5.0  # (the device's latent of row 3 off by 1)
    tiers = scorer.score_run({"kv_cache": kv, "index_cache": torch.tensor(INDEX_KEY)})

    assert sorted(tiers) == list(METRIC_TIERS)
    names = [set().union(*(set(m) - {"start", "end", "rows"} for m in tiers[t])) for t in METRIC_TIERS]
    assert not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2]), "a metric name in two tiers"
    # tier 0: one error of 1 against Σy² = 25 + 4 + 100 + 1; recall over rows 2, 3 (past top-k)
    assert tiers[0] == [
        {"start": 0, "end": 4, "rows": 4, "run_attn_nrmse": pytest.approx(math.sqrt(1 / 130)), "run_recall_mean": 0.5}
    ]
    run, first, second = tiers[1]
    assert run["run_misses"] == 2 and run["run_miss_rank_min"] == 0 and run["run_miss_top_half_fraction"] == 0.5
    # rows [0, 2): below top-k, every causal key selected; row 1's error 1 against its norm 2
    assert (first["start"], first["end"]) == (0, 2)
    assert "recall_mean" not in first and first["recall_min_below_topk"] == 1.0
    assert first["misses"] == 0 and first["miss_top_half_fraction"] == 0.0 and "miss_rank_min" not in first
    assert first["attn_nrmse"] == pytest.approx(math.sqrt(1 / 29))
    assert first["attn_rms_err"] == pytest.approx(math.sqrt(1 / 4)) and first["attn_rms_ref"] == pytest.approx(
        math.sqrt(29 / 4)
    )
    assert first["attn_nrmse_max"] == pytest.approx(0.5)
    assert first["kv_latent_rms_err"] == 0.0 and first["kv_rope_rms_err"] == 0.0
    # rows [2, 4): exact output; recall 1/2 on both rows; key 0 missed at rank 1, key 3 at rank 0 (top half)
    assert "recall_min_below_topk" not in second and second["recall_mean"] == 0.5
    assert second["misses"] == 2 and second["miss_rank_min"] == 0 and second["miss_top_half_fraction"] == 0.5
    assert second["attn_nrmse"] == 0.0 and second["attn_nrmse_max"] == 0.0
    assert second["kv_latent_rms_err"] == pytest.approx(math.sqrt(1 / 2)) and second["kv_rope_rms_err"] == 0.0
    assert second["index_key_rms_err"] == 0.0
    trend = tiers[2][0]["attn_rms_err_trend"]
    assert trend["first"] == pytest.approx(0.5) and trend["worst_start"] == 0


def test_a_selected_key_after_its_row_breaks_the_chunk() -> None:
    scorer = DsaTraceScorer(NAMES, rows=4, lora=LORA, topk=TOPK, window=2)
    future = [list(r) for r in DEV_SEL]
    future[1] = [0, 3]  # (row 1 selects key 3)
    assert scorer.score_chunk(0, *_chunk(0, 2, future)).violations == [
        "1 selected keys lie after their row (first on row 1)"
    ]
