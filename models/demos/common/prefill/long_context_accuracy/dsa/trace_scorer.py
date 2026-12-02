# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``DsaTraceScorer``: a DSA Block (indexer top-k + sparse MLA) against a reference that records every row's attention
output, selection and keys, such as a vLLM trace (``vllm_trace.VllmTrace``), every row scored (``block.BlockScorer``).

``DsaScorer`` scores against an FP64 golden, which holds the attention output on sampled rows only, by an FP64
recompute on the rows it scores. A trace holds the serving stack's own output on every row, so this scorer compares the
device output with it directly, on every row, with no recompute; its distance includes the reference's own error.

Reference products (``TraceNames``): per row the attention ``output``, the ``keys`` (KV latent then rope part, as the
kvpe cache holds them), the ``index_key``, and the ``selection`` (key ids, -1 past the causal keys) with its
``selection_scores``. Device outputs (``block.BlockOutputs``): ``output`` ``[n, hidden]``, ``extras["topk"]`` ``[n,
topk]`` (int64, -1 for no key); after the run ``carried_state`` ``kv_cache`` ``[rows, lora + rope]`` and
``index_cache`` ``[rows, index_dim]``.

Metric tiers (a whole-run metric whose name a window also uses is ``run_<name>``; windows of ``scorer.WINDOW`` rows
aligned to row 0):

* 0 headline: ``run_attn_nrmse`` (the device attention output's pooled NRMSE) and ``run_recall_mean``;
* 1 tails, the run's other measures and per window (``measure``): the attention's absolute and relative error
  (``attn_nrmse``, ``attn_rms_err``, ``attn_rms_ref``, ``attn_pcc``), its per-row NRMSE median / p99 / max
  (``attn_nrmse_median`` ...), the recall of the reference's selection (``recall_mean`` over rows at or past top-k;
  ``recall_min_below_topk`` where rows below top-k must select every causal key), the misses, the fraction of them in
  the top half of the reference's selection and the best reference rank of a missed key (``miss_rank_min``), the
  keys the device selects after their row (``future_keys``), and the caches against the reference's keys
  (``kv_latent_*``, ``kv_rope_*``, ``index_key_*``);
* 2 diagnostics: the attention's least-squares gain, the per-row NRMSE floor and the windows' trends (``windowed_errors.trend``) of the attention's absolute error, the
  reference's RMS, the NRMSE, the per-row median NRMSE and the recall.

Per chunk (``score_chunk``): the Block's contracts only (finite output, no selected key after its row); the bars are
per window.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from models.demos.common.prefill.long_context_accuracy.block import BlockOutputs, ChunkScore, MetricTiers
from models.demos.common.prefill.long_context_accuracy.dsa.scorer import WINDOW, future_keys
from models.demos.common.prefill.long_context_accuracy.topk_selection import missed_keys, topk_hits, topk_recall
from models.demos.common.prefill.long_context_accuracy.windowed_errors import (
    SUM_YY,
    Window,
    WindowedErrors,
    errors,
    gain,
    golden_floor,
    quantile,
    row_nrmse,
    row_sums,
    trend,
)

HEADLINE = ("attn_nrmse", "recall_mean")  # (as run_<name> in metric tier 0)
TRENDS = (
    ("attn_rms_err", "max"),
    ("attn_rms_ref", "max"),
    ("attn_nrmse", "max"),
    ("attn_nrmse_median", "max"),
    ("recall_mean", "min"),
)
CACHE_NAMES = ("kv_latent", "kv_rope", "index_key")


@dataclass(frozen=True)
class TraceNames:
    """The reference's per-row products of the layer (module docstring)."""

    output: str
    keys: str
    index_key: str
    selection: str
    selection_scores: str


def measure(w: Window, floor: float, topk: int) -> dict:
    """One window's measures of the row columns ``sums`` (attention ``row_sums``), ``recall``, the cache columns and
    the ``misses`` events (module docstring); a quantity the window does not define is ``None`` (left out)."""
    sums, rank = w["sums"], w["misses"]["rank"]
    nr = row_nrmse(sums, floor)
    past = slice(max(w.start, topk) - w.start, None)  # (rows below top-k select every causal key on both sides)
    below = w["recall"][: max(0, min(w.end, topk) - w.start)]
    return {
        **errors(sums, "attn_"),
        "attn_nrmse_median": float(nr.median()),
        "attn_nrmse_p99": quantile(nr, 0.99),
        "attn_nrmse_max": float(nr.max()),
        "recall_mean": float(w["recall"][past].mean()) if w.end > topk else None,
        "recall_min_below_topk": float(below.min()) if below.numel() else None,
        "misses": int(rank.numel()),
        # (no miss: none in the top half, not undefined; the best rank of no miss is undefined)
        "miss_top_half_fraction": float((2 * rank < w["misses"]["selected"]).float().mean()) if rank.numel() else 0.0,
        "miss_rank_min": int(rank.min()) if rank.numel() else None,
        "future_keys": int(w["future"].sum()),
        **{k: v for name in CACHE_NAMES for k, v in errors(w[name], f"{name}_").items()},
    }


class DsaTraceScorer:
    """One device run of rows ``[0, rows)`` of a DSA Block against a reference with the products ``names``; ``lora``
    splits the keys into latent and rope part; ``topk`` the selection size. Holds the reference's keys per row (in
    their stored dtype) until the run's caches are read."""

    def __init__(self, names: TraceNames, *, rows: int, lora: int, topk: int, window: int = WINDOW) -> None:
        self.names, self.rows, self.lora, self.topk, self.window = names, rows, lora, topk, window
        self.golden_tensors = (names.output, names.keys, names.index_key, names.selection, names.selection_scores)
        self.keys: list[torch.Tensor] = []
        self.index_key: list[torch.Tensor] = []
        # per chunk: row columns (sums, recall, future) and miss events, joined with the caches' columns in score_run
        self.columns: dict[str, list[torch.Tensor]] = {"sums": [], "recall": [], "future": []}
        self.misses: list[dict[str, torch.Tensor]] = []
        self.end = 0

    def score_chunk(self, lo: int, outputs: BlockOutputs, rows: Mapping[str, torch.Tensor]) -> ChunkScore:
        names, out, got = self.names, outputs.output, outputs.extras["topk"]
        want = rows[names.selection].long()
        n = want.shape[0]
        if lo != self.end:
            raise ValueError(f"chunk at row {lo} does not continue the scored rows, which end at row {self.end}")
        if out.shape[0] != n or got.shape[0] != n:
            raise ValueError(f"device rows {out.shape[0]} / {got.shape[0]} differ from the reference's {n} at row {lo}")
        self.keys.append(rows[names.keys])
        self.index_key.append(rows[names.index_key])
        hits = topk_hits(got, want)
        miss = missed_keys(hits, want, rows[names.selection_scores].float())
        future = future_keys(got, lo)
        for name, column in (("sums", row_sums(rows[names.output], out)), ("recall", topk_recall(hits, want))):
            self.columns[name].append(column)
        self.columns["future"].append(future)
        self.misses.append({**miss, "row": miss["row"] + lo})
        self.end = lo + n
        violations = []
        if not torch.isfinite(out).all():
            violations.append("non-finite device attention output")
        if future.any():
            first = lo + int(future.nonzero()[0])
            violations.append(f"{int(future.sum())} selected keys lie after their row (first on row {first})")
        return ChunkScore(violations=violations)

    def _cache_sums(self, carried_state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Per row ``row_sums`` of the caches against the reference's keys, computed per window (bounded memory)."""
        keys, index_key = torch.cat(self.keys), torch.cat(self.index_key)
        kv, index = carried_state["kv_cache"], carried_state["index_cache"]
        if kv.shape[0] < self.rows or index.shape[0] < self.rows:
            raise ValueError(f"caches hold {kv.shape[0]} / {index.shape[0]} rows, fewer than the run's {self.rows}")
        parts: dict[str, list[torch.Tensor]] = {name: [] for name in CACHE_NAMES}
        for lo in range(0, self.rows, self.window):
            hi = min(lo + self.window, self.rows)
            parts["kv_latent"].append(row_sums(keys[lo:hi, : self.lora], kv[lo:hi, : self.lora]))
            parts["kv_rope"].append(row_sums(keys[lo:hi, self.lora :], kv[lo:hi, self.lora :]))
            parts["index_key"].append(row_sums(index_key[lo:hi], index[lo:hi]))
        return {name: torch.cat(p) for name, p in parts.items()}

    def score_run(self, carried_state: Mapping[str, torch.Tensor]) -> MetricTiers:
        """The tiers (module docstring); raises when the series does not cover every row."""
        if self.end != self.rows:
            raise ValueError(f"scored rows [0, {self.end}) of {self.rows}")
        series = WindowedErrors()  # (built after the last chunk: the cache columns exist only then)
        series.append(
            0, **{name: torch.cat(parts) for name, parts in self.columns.items()}, **self._cache_sums(carried_state)
        )
        series.add_events("misses", **{k: torch.cat([m[k] for m in self.misses]) for k in self.misses[0]})
        sums = series.column("sums")
        floor = golden_floor(sums[:, SUM_YY].sqrt())
        of = lambda w: measure(w, floor, self.topk)
        windows = series.windows(self.window, of)
        whole = series.whole(of)
        span = {k: whole.pop(k) for k in ("start", "end", "rows")}
        run = {f"run_{k}": v for k, v in whole.items()}
        headline = {f"run_{k}": run.pop(f"run_{k}") for k in HEADLINE}
        diagnostics = {
            "run_attn_gain": gain(sums),
            "run_nrmse_floor": floor,
            **{f"{metric}_trend": trend(windows, metric, worse) for metric, worse in TRENDS},
        }
        return {0: [{**span, **headline}], 1: [{**span, **run}, *windows], 2: [{**span, **diagnostics}]}
