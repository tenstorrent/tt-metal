# EA.1: the gather engine at every history (GATHER_ENGINE_ALWAYS)

OWNER 2026-12-04: one gather path instead of two. With GATHER_ENGINE_ALWAYS=on the engine takes every chunk with a
history on both paths (packed: GATHER_ENGINE_MIN_HIST 393216 ignored; single: SINGLE_GATHER_ENGINE_MIN_HIST 917504
ignored). Off = today's thresholds (GH.1's plan / the serial prefetch below them).

## Verdict

**Accuracy fails with the switch on: the gate's test_packed_fast_tier fails (slot isolation).**

- Failing numbers (the test asserts before recording; these are its ISOLATION line): `packed_fast_output_mismatches`
  12 (need 0), `packed_fast_served_mismatches` 120 (need 0), `packed_fast_output_max_abs_diff` 8.97 (need 0),
  `packed_fast_program_builds_after_warmup` 1 (need 0).
- Where: fast-tier chunk 2 holds G[0,2048) (history 0), A[8192,10240) (history 8192) and D[1536,2560) (history
  1536). The engine takes it only because of the switch; today GH.1's plan does.
- A's outputs differ from A alone at layers 2, 3, 14 and 19, and its served window KV / snapshot differ from layer 3
  on. Chunks 3 and 4 inherit the wrong KV.
- The build is `unpack_fp8_rows` at index_keys.py:189 `_decode`. The warm-up never runs the engine at such mixed,
  short histories.
- Every uniform-history cell below was byte-identical. The bug needs segments with different, short (sub-chunk or
  zero) histories in one engine chunk.
- Not localized, per the brief's stop rule. One fast-tier run with GATHER_TABLE_SOURCE=host would separate DT.1's
  device derive from the engine's plan (BREADCRUMBS EA.1, DS41-503).
- Even without this, the wall rule fails in one cell (below). Today's thresholds (GATHER_ENGINE_ALWAYS=off) are
  correct and pass.

**The decision rule does not hold in every cell, so the thresholds stay and nothing was deleted.**

- One cell loses in both measurements: **single 262,144 resumed**. On is slower by +1.01 / +0.96 ms (side medians),
  +0.92 / +0.99 ms paired, in 14/20 and 27/40 rounds. Host is +1.7 ms on the on side; device is -0.2 ms.
- One cell is mixed: **8x1k 131,072**. In the first run, steady was +0.74 (paired +0.68, 15/20) and resumed was flat.
  In the 40-round recheck, steady was +0.50 / +0.15 (21/40) and resumed +0.59 / +0.91 (31/40).
- Every other cell is inside about ±0.5 ms. The first run's other leaning cells (single 51,200, 4x2k 51,200 resumed)
  came back within ±0.5 ms in the 40-round recheck (paired +0.24 / +0.42 / +0.37).
- What the engine wins: device time -0.2..-1.1 ms at single 262k / 524k. The packed walls are a wash, and the clearest
  wall gain is single 524,288 resumed at -1.0 ms.

The switch ships as the default (on), as the brief says; the owner decides. GATHER_ENGINE_ALWAYS=off restores today's
thresholds.

Not done, because of the rule: deleting the short-history gather plan code and the threshold settings. Even if the
owner keeps the switch on, only part of that code can go:
- The serial prefetch (P.75) stays on the single path. It serves 5120-token loads (SINGLE_GATHER_MIN_CHUNK 8192),
  boxes with no free gather column (`gather_hide.Split.of` is None, agent rule 15), and HISTORY_FORMAT=bf16.
- On the packed path, GH.1's / PB.3H's plans run only for chip-aligned chunks (packed_glued.GluedCall). With the bfp4
  history every item is an OwnedGroup, so with the switch on these plans are reached only with HISTORY_FORMAT=bf16.
- What could go: GATHER_ENGINE_MIN_HIST, SINGLE_GATHER_ENGINE_MIN_HIST, the adapter warm-up that re-runs
  engine-taken packed layouts with `gather_engine.force(False)` (runners/adapter.compile), and the GH.1 plan branches
  reached only from owned chunks.

## Correctness

- Bytes: in every cell and kind, the same chunk (fixed segment order, previous chunk re-run first) was run on both
  sides with every layer's output read back. 0 of 21 layers differ in all 24 cells, and again in the 8-cell recheck.
- Program builds after both sides' warm-up: 0 in every cell (serving never rebuilds).
- The engine ran in every timed on-side chunk (20/20, 40/40) and in none on the off side.
- Frozen tests with the switch on (`orchestrator measure --task EA.1 --part test`, one process): test_no_rebuild,
  test_packed_walls 4x2k / 4x1792s / 8x1k (51,200 / 131,072 / 262,144) and test_skip_positions
  (51,200 / 262,144 / 524,288) all rc 0.

## Walls (ms), interleaved

How the walls were taken:
- One load: layers 0-20, DECODER_SKIP=decode, BRINGUP_CHUNK=8192, the gate's walls env.
- 20 rounds a cell, each side once a round in a seeded random order (seed 1). The real previous chunk ran untimed
  before every timed chunk.
- Packed cells are the walls ladder's chunk (ladder_common.packed_ladder: ChunkDescriptor.packed for 4x2k,
  GluedChunk otherwise, segment order rotating). Single cells are the serving entry (runtime.prefill_chunk,
  PACKED=off, test_ge2_host.Cell).
- Device time: 3 real-time-profiled chunks a side, slowest chip, median. K-83: this is a diagnostic only under
  sub-devices.
- The recheck: 40 rounds, seed 2, on the cells that leaned against the engine.

| cell | kind | wall off | wall on | on - off (side medians) | on - off (paired) | on slower | host on - off | device off / on (rt, slowest chip) | recheck, 40 rounds: medians / paired / slower |
|---|---|---|---|---|---|---|---|---|---|
| 4x2k 51,200 | steady | 92.37 | 92.85 | +0.48 | +0.47 | 12/20 | -0.47 | 79.58 / 79.47 (-0.12) | -0.04 / +0.17 / 24/40 |
| 4x2k 51,200 | resumed | 92.31 | 93.06 | +0.75 | +0.45 | 13/20 | -1.02 | 79.33 / 79.66 (+0.32) | +0.58 / +0.37 / 27/40 |
| 4x2k 131,072 | steady | 92.62 | 92.42 | -0.21 | -0.12 | 7/20 | -0.66 | 80.71 / 80.68 (-0.04) | - |
| 4x2k 131,072 | resumed | 93.58 | 92.97 | -0.61 | -0.77 | 4/20 | -1.52 | 81.09 / 80.84 (-0.25) | - |
| 4x2k 262,144 | steady | 97.26 | 96.78 | -0.48 | -0.87 | 5/20 | -0.18 | 85.69 / 85.60 (-0.09) | - |
| 4x2k 262,144 | resumed | 97.01 | 96.64 | -0.37 | -0.10 | 8/20 | +0.81 | 85.17 / 85.25 (+0.09) | - |
| 4x1792s 51,200 | steady | 93.85 | 93.44 | -0.41 | -0.33 | 8/20 | -1.36 | 79.82 / 80.54 (+0.71) | - |
| 4x1792s 51,200 | resumed | 93.03 | 92.99 | -0.04 | +0.32 | 11/20 | -0.70 | 80.35 / 79.99 (-0.36) | - |
| 4x1792s 131,072 | steady | 92.66 | 92.70 | +0.05 | -0.18 | 8/20 | -0.59 | 81.10 / 80.72 (-0.39) | - |
| 4x1792s 131,072 | resumed | 92.78 | 92.78 | -0.00 | -0.01 | 10/20 | -0.42 | 80.57 / 80.56 (-0.01) | - |
| 4x1792s 262,144 | steady | 97.56 | 96.83 | -0.73 | -0.26 | 8/20 | +1.04 | 85.69 / 85.46 (-0.23) | - |
| 4x1792s 262,144 | resumed | 96.80 | 96.44 | -0.36 | -0.38 | 8/20 | +0.18 | 85.54 / 85.47 (-0.07) | - |
| 8x1k 51,200 | steady | 95.83 | 96.15 | +0.32 | +0.03 | 10/20 | -0.67 | 81.70 / 82.03 (+0.33) | - |
| 8x1k 51,200 | resumed | 96.24 | 96.73 | +0.49 | +0.24 | 12/20 | -1.48 | 81.47 / 82.09 (+0.61) | - |
| 8x1k 131,072 | steady | 94.76 | 95.50 | +0.74 | +0.68 | 15/20 | -0.45 | 82.04 / 81.70 (-0.34) | +0.50 / +0.15 / 21/40 |
| 8x1k 131,072 | resumed | 95.36 | 95.38 | +0.02 | +0.14 | 11/20 | -1.31 | 81.92 / 81.45 (-0.46) | +0.59 / +0.91 / 31/40 |
| 8x1k 262,144 | steady | 98.75 | 98.76 | +0.01 | -0.26 | 8/20 | +0.06 | 86.67 / 86.87 (+0.20) | - |
| 8x1k 262,144 | resumed | 97.44 | 97.31 | -0.13 | -0.07 | 9/20 | -0.18 | 85.85 / 86.51 (+0.67) | - |
| single 51,200 | steady | 91.27 | 92.52 | +1.25 | +0.32 | 10/20 | +2.83 | 78.30 / 78.07 (-0.23) | +0.63 / +0.24 / 22/40 |
| single 51,200 | resumed | 92.33 | 93.21 | +0.88 | +0.69 | 13/20 | +0.71 | 79.63 / 79.53 (-0.10) | +0.27 / +0.42 / 23/40 |
| single 262,144 | steady | 95.67 | 95.28 | -0.40 | -0.29 | 9/20 | +0.79 | 84.84 / 84.68 (-0.16) | +0.13 / +0.04 / 21/40 |
| single 262,144 | resumed | 96.74 | 97.75 | +1.01 | +0.92 | 14/20 | +1.77 | 86.14 / 85.91 (-0.22) | +0.95 / +0.99 / 27/40 |
| single 524,288 | steady | 99.73 | 100.04 | +0.31 | +0.01 | 10/20 | +1.66 | 88.86 / 88.15 (-0.71) | - |
| single 524,288 | resumed | 103.75 | 102.69 | -1.06 | -0.96 | 7/20 | -1.36 | 91.00 / 89.89 (-1.11) | - |

Noise: single host stalls of +20-35 ms hit both sides at random (smoke runs: off 117-119 ms, on 118-119 ms). That is
why every judgement uses medians of 20-40 rounds, never a 2-round sample. A 2-round smoke run showed +6-7 ms that was
only this noise.

## Expected vs measured

- Expected (BREADCRUMBS, before the change): device -0.3..-1.1 ms at 131k-524k, ~0 at 51k; walls within ±0.5 with
  the risk at 51k.
- Measured: device -0.2..-1.1 ms on the single path; packed device ±0.7 (diagnostic). The 51k cells are fine
  (recheck); the cell that loses is single 262k resumed. There the on side's host is +1.7 ms in the host-bound span
  (DS41-442 / -498), more than the 0.2 ms of device time it saves.

## Re-run

```
<the gate's walls env: BRINGUP_CHUNK=8192 DS41_PACKED=on ... DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode> \
  EA1_N=20 EA1_PROF=3 EA1_OUT=/scratch/$USER/ea1/ab.json \
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_ea1_ab.py
# recheck: EA1_CELLS=single|51200,single|262144,8x1k|131072,4x2k|51200 EA1_N=40 EA1_PROF=0 EA1_SEED=2
```

These ran through `resident submit` on the held model: 0 extra device opens. Raw data:
/scratch/dnijemcevic/ea1/ab.json and recheck.json (per-run sequence with the engine's host breakdown).
