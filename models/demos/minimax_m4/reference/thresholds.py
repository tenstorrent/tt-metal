# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gates per (check, weights mode). Synthetic values are the ones the tests passed with on silicon (2026-12-10 ..
12-13, reports/0[2367]). Real values start EQUAL to synthetic so real-weights runs still gate.

TODO(release-day): recalibrate every `real` entry on the first real-weights silicon run, and write the measured value
next to it. Real weights are expected to score HIGHER on selection overlap (synthetic index scores are near-flat, so
a 2-3% index_k error swaps ~40% of blocks by 12K, G2 2026-12-13) and on the MoE bf4 gate (synthetic bf16-randn
experts lose 11.8% rel-L2 in a bf4 round trip; real FP4 experts lose none). Today's measured synthetic numbers are
in the comments ("meas").
"""

from __future__ import annotations

from models.demos.minimax_m4.reference.weights_source import REAL, SYNTHETIC, weights_mode

_T = {
    # ---- layer (test_m4_layer_vs_ref, test_m4_chunked_layer), PCC unless noted ----
    # meas L0/L4 T2048-8192: keys 0.99994, latent 0.99941 (E4M3 rows), pre-FFN 0.99995
    "layer.index_keys": {SYNTHETIC: 0.99, REAL: 0.99},
    "layer.latent": {SYNTHETIC: 0.99, REAL: 0.99},
    "layer.pre_ffn": {SYNTHETIC: 0.99, REAL: 0.99},
    # meas dense 0.99942; MoE vs bf4-expert ref 0.99338-0.99443; vs bf16 ref 0.9858 (reported only)
    "layer.out": {SYNTHETIC: 0.99, REAL: 0.99},
    # mean top-k set overlap; meas 0.993 (T4096), 0.9834-0.9838 (chunked T8192)
    "layer.selection_overlap": {SYNTHETIC: 0.98, REAL: 0.98},
    # ---- modules ----
    # MoE FFN kernel (device vs quantized-expert ref); meas bf4 0.99755-0.99781, bf8 0.99761
    "moe.kernel": {SYNTHETIC: 0.99, REAL: 0.99},
    # dense FFN alone (new, never on silicon; L0 layer-out 0.99942 bounds it)
    "dense_ffn.out": {SYNTHETIC: 0.99, REAL: 0.99},
    # attention module alone with golden block ids (new; layer pre-FFN 0.99995 / latent 0.99941 bound it)
    "attention.pre_ffn": {SYNTHETIC: 0.99, REAL: 0.99},
    "attention.latent": {SYNTHETIC: 0.99, REAL: 0.99},
    # indexer module alone (new; layer keys 0.99994 / overlap 0.993 bound it)
    "indexer.keys": {SYNTHETIC: 0.99, REAL: 0.99},
    "indexer.selection_overlap": {SYNTHETIC: 0.98, REAL: 0.98},
    # head-max top-k recall vs fp32 (test_m4_idx_headmax); meas >= 0.97 at 8K/32K/128K
    "idx_headmax.recall": {SYNTHETIC: 0.97, REAL: 0.97},
    # ---- stack (test_m4_runtime, teacher-forced per layer); meas min 0.99391 (L0 out) ----
    "runtime.teacher_forced": {SYNTHETIC: 0.99, REAL: 0.99},
    # ---- KV through the chunk table vs logical read-back (fp8/bfp8 rounding only) ----
    "kv_table.host_data": {SYNTHETIC: 0.999, REAL: 0.999},
    # ---- full-model KV vs golden (galaxy harness, per layer). meas G2 ISL 12288 (2026-12-13) prefill vs bf4 golden:
    # latent L0 .9994 .. L4 .9796, index_k L0 .9999 .. L4 .9451 (synthetic MoE stacks compound; reported per layer).
    "model.kv_latent": {SYNTHETIC: 0.97, REAL: 0.97},
    "model.kv_index_k": {SYNTHETIC: 0.94, REAL: 0.94},
    # ---- host-only reference checks (CPU) ----
    "ref.decode_row": {SYNTHETIC: 0.9999, REAL: 0.9999},
}


def threshold(check: str, mode: str | None = None) -> float:
    try:
        row = _T[check]
    except KeyError as e:
        raise KeyError(f"no threshold for {check!r}; add it to reference/thresholds.py") from e
    return row[mode or weights_mode()]


def checks() -> list[str]:
    return sorted(_T)


# Full-model KV gate depth (galaxy harness): layers [0, depth) are gated at model.kv_*, deeper ones reported. Random
# synthetic stacks amplify any per-layer perturbation (~0.03 latent PCC per MoE layer from L5: L10 .81 / .60, L19
# .63 / .41 vs the bf4 golden, reports/07 §2; the bf8-emulated golden is no closer), so synthetic gates the dense
# layers and the first MoE input (L0-4). Real weights should not decorrelate: gate every layer.
# TODO(release-day): confirm on the first real-weights run; per-layer bands if real stacks still drift.
_KV_GATE_DEPTH = {SYNTHETIC: 5, REAL: None}


def kv_gate_layers(num_layers: int, mode: str | None = None) -> int:
    depth = _KV_GATE_DEPTH[mode or weights_mode()]
    return num_layers if depth is None else min(depth, num_layers)
