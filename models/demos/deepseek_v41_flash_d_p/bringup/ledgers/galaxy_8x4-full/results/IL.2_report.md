# IL.2: exact LoFi (IL.1's qk_transposed + qk_lofi) for the candidate source (L20) and the re-index layers 24-36

Switch: `INDEXER_QK_LOFI_ALL` (call-time; on = default). on: transposed exact-LoFi ring score and q chunk 128 at 256
rows a chip for TtCandidateIndexer / TtReindexer; off: their HiFi2 score at the old q chunk (32 dynamic glued, 64 single).
Bytes: meant to be identical, and they are (below). No fork kernel change: the writer epilogues (8-key fp32 block max
with the own-block pin; block bias) read the untilized strip of the transposed-back bf16 tiles.

## Where it runs (DS41-556)
Under DECODER_SKIP=decode (serving; every packed ladder cell, skip positions, the isolation units) these indexers
never run in prefill (tt/runners/adapter.py sets last=False every chunk; run_layers holds 0-20). Serving walls are
unchanged by construction (PL.11 = the on side there). The change reaches DECODER_SKIP off / exact runs.

## Op (tests/perf/test_il2_qk_probe.py; held L20 indexer, dynamic glued call, keys_gathered; sync wall a call, median)
0 bytes differ (scores; L20's block maxes) on every chip, every real row, single / 4x2k / mid, q 32 / 64 / 128; on
deterministic.

| kind | pos | case | off (HiFi2 q32) | on q32 | on q64 | on q128 |
|---|---|---|---|---|---|---|
| cand | 131072 | single | 3.627 | 3.687 | 3.345 | 3.374 |
| cand | 131072 | 4x2k | 3.820 | 3.855 | 3.573 | 3.488 |
| cand | 1024000 | single | 23.015 | 22.965 | 22.868 | 19.806 |
| cand | 1024000 | 4x2k | 23.479 | 23.331 | 23.047 | 19.868 |
| reidx | 131072 | single | 2.826 | 2.366 | 2.370 | 2.348 |
| reidx | 131072 | 4x2k | 2.935 | 2.496 | 2.516 | 2.473 |
| reidx | 1024000 | single | 22.134 | 17.956 | 17.757 | 17.519 |
| reidx | 1024000 | 4x2k | 22.325 | 17.992 | 18.009 | 17.561 |

Separating the q chunk (second run, single, ms): cand 1M HiFi2 q32 / q64 / q128 24.11 / 24.56 / 25.60 vs LoFi q128
20.71; reidx 1M 23.27 / 23.03 / 24.48 vs 18.63; cand 131k 3.68 / 3.41 / 3.34 vs 3.32. At 1M q 128 pays only on the
transposed LoFi path (DS41-557).

## Model (tests/perf/test_il2_model_probe.py; DECODER_SKIP=off, call-time both sides one load, every layer's sha1)
Device end stamp (begin -> end, worst chip) and sync wall, ms a chunk, off -> on; 0 builds after warm-up in every cell.

| layers / chunk | cell | device end | wall | layers differing |
|---|---|---|---|---|
| 0-25 / 8192 (probe, 6 rounds) | single 131072 | 119.14 -> 118.81 | 121.63 -> 121.42 | 0/26 |
| | single 1024000 | 175.83 -> 172.91 | 180.34 -> 176.50 | 0/26 |
| | 4x2k 131072 | 124.03 -> 122.53 | 126.53 -> 125.04 | 0/26 |
| | 4x2k 1024000 | 181.33 -> 180.19 | 185.78 -> 183.59 | 0/26 |
| 0-39 / 8192 (3 rounds) | single 131072 | 182.69 -> 182.11 | 186.98 -> 186.22 | 0/40 |
| | single 1024000 | 294.49 -> 286.16 | 302.56 -> 292.65 | 0/40 |
| | 4x2k 131072 | 188.08 -> 185.98 | 192.21 -> 190.05 | 0/40 |
| | 4x2k 1024000 | 302.22 -> 289.99 | 309.32 -> 296.01 | 0/40 |
| 0-39 / 5120 (3 rounds) | single 131072 | 132.41 -> 131.15 | 134.68 -> 133.43 | 0/40 |
| | single 1024000 | 194.21 -> 185.78 | 198.89 -> 189.62 | 0/40 |

Changed-kind score calls a chunk: off 0 transposed / 10 HiFi2, on 10 / 0 (40 layers); 4 / 0 on layers 0-25.

## Gate
`gate IL.2 --check`: PASS (determinism 0.0, chunk8192 reference, fast tier, deep sweep, no_rebuild, the walls 1x8k /
4x2k / 4x1792s / 8x1k, skip positions, served isolation). F339: 3 changed functions reached by the isolation units
(score_qk on every plain indexer call; _QkAllKind.QCHUNK256 / qk_all_mode at L20's construction). The changed calls
themselves do not run in the isolation units (decode mode: never in served prefill).
Fork check (tests/perf/test_il1_fork_check.py, held mesh): 6 passed, incl. test_qk_transposed case 6 (pinned 8-key
max and block bias on the transposed LoFi path), 128 epilogue cases per shape.

## Re-run
- op: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "<gate walls env> IL2_N=6
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_il2_qk_probe.py"`
- model: the same env with `DS41_DECODER_SKIP=off`, `IL2M_LAYERS=26|40`, file tests/perf/test_il2_model_probe.py
  (BRINGUP_CHUNK unset: 5120, single cells).
- gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IL.2 --spec $BRINGUP_SPEC --check`.
