# CV.1: convergence check, model_bringup_batching (BT) vs model_bringup (MB)

OWNER 2026-12-02: before model_bringup is reset to model_bringup_batching. Measurement and tests only; no model change.
BT = dnijemcevic/model_bringup_batching at 1f31160c342 (this checkout; only test files changed). MB =
dnijemcevic/model_bringup at 0b09a80c16f (a worktree at /scratch/$USER/cv1/tt-metal, built with build_metal.sh -c and
removed at the end; the branch itself was not touched).

## Answer

- **Single requests are bit-identical on both branches.** This holds at 5120 and at 8192, with DECODER_SKIP off and
  with DECODER_SKIP=decode. 0 of 462 entries differ (every layer output, the final hidden state and every served
  record). Every record also matches its own repeat.
- **The 5120 ladder is at parity.** At all 7 rungs, steady and resumed, device ms on BT is within -1.1 .. +0.5 ms of
  MB, and both match MB.P9. The walls agree within run-to-run noise.
- **The 524k serving-wall scatter is not a BT regression.** Over 60 runs per branch: BT median 71.2 ms, p90 74.2; MB
  median 71.5 ms, p90 73.7. Each branch has 5 runs more than 5 ms over its median.
  - The outliers are **host** stalls, found on both branches. In those runs the host enqueue takes +6..+24 ms longer
    while the device sits idle.
  - The stalls fall in the engram layers' calls or in the runtime's own Python. They are not garbage collection.
  - P1.Zb's 72-102 ms came from 5 runs that caught one outlier. DS41-457.
- **Cold no-rebuild at 5120 (BT): PASS, 0 program builds after warm-up.** The gate's test_no_rebuild ran first in a
  fresh process (BATCH_COLD).
- **Gate `CV.1 --check`: PASS.**
  - cv1_mismatch 0 and cv1_compared 462.
  - steady / resumed tok/s > 0 at every rung.
  - no_rebuild_pass_single5120 1, program_builds_after_warmup 0 (single5120 and serving).
  - determinism_max_abs_diff 0.0.

## 1. Records (tests/test_cross_branch.py; test_cv1_records.py compares them)

New in test_cross_branch: `CROSS_SKIP=decode`. The loaded model runs as DECODER_SKIP=decode, every chunk not-last, as
the serving runtime hands it. The workload is two chunks, each on a fresh state over the golden prefix [0, 40960):

- **cap:** [40960, 40960 + C) with actual end = C - 40 rows. Decode's cap = end // 64 x 64 < end, so the window
  snapshot stops at the cap.
- **replay:** [40832, 40832 + C) with global_write_start 40960. This is a prefix hit: DeepSeek's 128-row Encoder SWA
  Bounded Replay. Every window is truncated at the start and no history row below 40960 is written.

What the decode records hold:

- Entries: layers 0-19 (the outputs that are tensors) and every served record. That covers layers 0-19's window
  snapshots, layer 20's KV head (compressed KV and index keys), every compressed config and the engram tails.
- 140 entries a record.
- The default (off) workload is unchanged: 91 entries.

| BT record (1f31160c342) | MB record (0b09a80c16f) | DECODER_SKIP | compared | differ | repeat mismatch |
|---|---|---|---|---|---|
| bt_cv1_5120 | mb_cl1_5120 (CL.1) | off | 91 | 0 | 0 |
| bt_cv1_8192 | mb_cv1_8192 | off | 91 | 0 | 0 |
| bt_cv1_5120_decode | mb_cv1_5120_decode | decode (cap + replay) | 140 | 0 | 0 |
| bt_cv1_8192_decode | mb_cv1_8192_decode | decode (cap + replay) | 140 | 0 | 0 |
| **total** | | | **462** | **0** | **0** |

Also measured:

- bt_cv1_8192 vs mb_p9_8192: 0 of 91 differ.
- mb_cv1_8192 vs mb_p9_8192: 0 of 91 differ.
- mb_cv1_5120 (new, this run) vs mb_cl1_5120: 0 of 91 differ.
- The MB worktree build therefore reproduces MB's earlier records exactly.

Not covered by these records:

- DECODER_SKIP=replay128 / exact (not the serving mode).
- WINDOW_KV_KEEP other than snapshot128.
- Packed chunks (BT only).

## 2. The 5120 ladder (test_skip_positions, the MB.P9 gate's rungs and switches; steady AND resumed, OV-115)

How it was run:

- Both branches used one process each, with the same command (/scratch/$USER/cv1/cmd5120.sh).
- Switches: DS41_DECODER_SKIP=decode, POS_DYNAMIC=on, ENGRAM_TABLE=resident, agentic_cc.
- 40 layers were loaded (BRINGUP_RUN_LAYERS=all, so the records could share the load). The chunks still run layers
  0-20.
- MB.P9's own numbers are from its gate.
- Units: device = slowest chip, one profiled run; wall = median of 10 clean warm runs.

| history | kind | device ms BT / MB / MB.P9 | wall ms BT / MB / MB.P9 | new tok/s BT / MB |
|---|---|---|---|---|
| 51200 | steady | 57.57 / 57.28 / 58.47 | 65.7 / 65.2 / 64.4 | 77.9k / 78.5k |
| 51200 | resumed | 57.93 / 58.16 / 58.49 | 67.2 / 66.5 / 66.4 | 74.3k / 75.1k |
| 131072 | steady | 59.25 / 59.28 / 59.30 | 67.9 / 67.4 / 67.4 | 75.4k / 76.0k |
| 131072 | resumed | 60.36 / 60.22 / 60.22 | 69.6 / 69.4 / 69.8 | 71.7k / 71.9k |
| 139264 | steady | 59.65 / 60.03 / 59.91 | 68.0 / 68.3 / 67.9 | 75.3k / 75.0k |
| 139264 | resumed | 60.80 / 60.85 / 60.76 | 71.5 / 69.2 / 69.1 | 69.8k / 72.1k |
| 262144 | steady | 61.44 / 61.43 / 61.44 | 68.1 / 68.6 / 68.8 | 75.2k / 74.6k |
| 262144 | resumed | 63.10 / 62.64 / 62.46 | 70.7 / 70.1 / 70.4 | 70.6k / 71.2k |
| 524288 | steady | 63.89 / 64.11 / 64.12 | 71.3 / 73.1 / 71.5 | 71.8k / 70.0k |
| 524288 | resumed | 64.99 / 65.69 / 65.06 | 72.6 / 73.0 / 72.7 | 68.8k / 68.4k |
| 786432 | steady | 70.81 / 70.58 / 70.88 | 76.4 / 78.1 / 76.7 | 67.0k / 65.6k |
| 786432 | resumed | 71.28 / 71.50 / 71.49 | 78.7 / 79.3 / 78.8 | 63.4k / 63.0k |
| 1024000 | steady | 71.71 / 71.97 / 71.97 | 78.0 / 80.6 / 78.0 | 65.6k / 63.5k |
| 1024000 | resumed | 72.85 / 72.74 / 72.77 | 78.7 / 79.0 / 78.5 | 63.4k / 63.2k |

BT gate unit (test_skip_positions as the gate runs it: its own process, 21 layers loaded), against MB:

| history | steady device ms | steady wall ms | resumed wall ms |
|---|---|---|---|
| 51200 | 57.11 / 57.28 | 65.2 / 65.2 | 67.0 / 66.5 |
| 131072 | 59.24 / 59.28 | 67.1 / 67.4 | 68.5 / 69.4 |
| 139264 | 59.56 / 60.03 | 68.1 / 68.3 | 70.1 / 69.2 |
| 262144 | 61.00 / 61.43 | 68.6 / 68.6 | 71.2 / 70.1 |
| 524288 | 64.08 / 64.11 | 71.1 / 73.1 | 72.8 / 73.0 |
| 786432 | 70.67 / 70.58 | 78.3 / 78.1 | 78.4 / 79.3 |
| 1024000 | 71.79 / 71.97 | 77.5 / 80.6 | 80.0 / 79.0 |

Reading:

- **Device time.** BT - MB is -0.70 .. +0.46 ms at every rung and kind in the batch run, and -1.07 .. +0.25 in the
  gate's run. That is within one profiled run's noise; no section stands out.
- **Walls.** Every wall difference is within ±2.6 ms, in both directions. BT is ahead at 1M steady (-2.6) and behind
  at 139k resumed (+2.3 in the batch run, -0.9 in the gate run). Neither repeats, so this is run-to-run noise.

## 3. The 524k serving wall (single 5120, runtime.prefill_chunk + the D2H ack a layer)

tests/perf/test_cv1_serving_wall.py runs test_skip_positions' serving column at 524288 with 30 timed runs, not the
ladder's 5. Each run is split into:

- **enqueue:** host time inside prefill_chunk.
- **tail:** wall - enqueue, the device still busy after the host returned.
- **per model call:** host ms of each model call (begin_chunk, embed, each layer, free), and **rest** = enqueue minus
  their sum (the runtime's own Python).

Two series of 30 runs per branch. Series 1 shared the ladder's process; series 2 ran in its own process with 21 layers
loaded. MB came from the worktree.

| series | BT median / p90 / max / min ms | MB median / p90 / max / min ms |
|---|---|---|
| 1 (40 layers loaded) | 71.2 / 75.1 / 82.5 / 70.3 | 71.6 / 72.4 / 80.7 / 70.5 |
| 2 (21 layers, per-call split) | 71.1 / 74.0 / 80.8 / 70.5 | 71.4 / 73.7 / 81.7 / 70.9 |
| pooled, 60 runs | 71.2 / 74.2 / 82.5; 5 runs > median + 5 ms | 71.5 / 73.7 / 81.7; 5 runs > median + 5 ms |
| ladder's 5-run columns (this run) | 71.9 (gate 71.4) | 72.5 |

Where a normal run spends its time: enqueue 54-56 ms, tail 15-17 ms. The slow runs are host stalls:

| run (series) | wall | enqueue | tail | where the extra host time went |
|---|---|---|---|---|
| BT s1 #9 | 82.5 | 77.4 | 5.2 | enqueue +22 ms (device waited) |
| BT s1 #24 | 77.6 | 75.6 | 2.0 | enqueue +20 ms |
| BT s2 #27 | 80.8 | 64.0 | 16.8 | layer 1 call +9.0 ms (engram layer) |
| BT s2 #22 | 74.2 | 68.2 | 6.1 | layer 14 +3.5 (engram layer), ~+1 ms on every other layer |
| BT s2 #20 | 78.9 | 61.3 | 17.6 | rest +9.3 ms (the runtime's own Python) |
| MB s1 #20 | 80.7 | 76.4 | 4.3 | enqueue +21 ms |
| MB s2 #27 | 81.7 | 78.2 | 3.5 | layer 15 call +23.9 ms (right after engram layer 14) |
| MB s2 #4, #10 | 77.1, 77.4 | 58.6, 59.4 | 18.5, 18.0 | rest +5.7 / +5.9 ms |

Finding:

- The scatter is **host**-side on both branches. In the slow runs either the device tail falls, because the device
  ran dry waiting for the host, or the tail stays normal while the whole chunk shifts later.
- The extra time is not garbage collection (gc_ms 0) and not in the device's own time. Steady device ms is flat, and
  K-83's profiler caveat does not apply to a host wall.
- It sits in the engram layers' calls (1 and 14, where the main thread meets the host engram lookup's rows) or the
  layer after them, or in the runtime's Python between calls. The host load average was 4-8 during the runs.
- No device profile was taken. The split shows the device waiting on the host in every slow run, so a device profile
  of one cannot show the cause.
- If the outliers are to be cut, the next step is host-side: py-spy or a perf sampling of the engram host job against
  the main thread around layers 1 / 14 / 15. That is not this task (no model change).

## 4. What must be carried from MB if it is reset to BT

The model code is not on this list: BT is the single-request superset (§1, and every shared Setting default is
equal).

1. **MB-only tests** (absent on BT):
   - tests/ladder_common.py. BT has tests/packed/ladder_common.py, and BT's own tests import that one.
   - tests/native/mb_nc_report.py (MB.NC's report builder).
   - tests/perf/test_mb6_bsel_crossover.py (MB.6's block-select crossover).
   - tests/perf/test_mb4_history_probe.py imports `tests.ladder_common` (line 156) on BOTH branches. That module does
     not exist on BT, so the probe's import is already broken here: re-point it to tests/packed/ladder_common.
     test_no_conversion_probe already uses the packed one on BT.
2. **tests/perf/test_matmul_sweep.py: MB.9's 5120 sweep recipe.** P23_WIDE (the wider candidate set for 160-row
   chunks) and the docstring recipe that produced GALAXY160 / GMM160 (+70 lines on MB, P23_WIDE absent on BT). BT has
   the tables (tt/mm_configs.py) and tests/test_mm160_offon.py, but not the way to re-sweep them.
3. **bringup/hooks.py: MM_TUNED160 as a call-time switch.** On MB, batch_call_settings lists MM_TUNED160 and
   batch_call_apply refreshes `snap["MM_TUNED160"]`. On BT both name only MM_TUNED256.
   - Effect on BT: MM_TUNED160 is a load-time switch. A held model asked for the other MM_TUNED160 value gets a fresh
     process (F269) instead of a call-time flip.
   - The default (on) and the records are unaffected.
   - Add it beside MM_TUNED256 in both places.
4. **results/MB.\* files** (39 on MB only). They are the model_bringup ledger's evidence and are referenced from MB's
   BREADCRUMBS / README:
   - Reports and data: MB.2_fresh_walls.md, MB.4/5/6/8/9 .json, MB.8_ladder.md, MB.9_ladder.md, MB.EH.json,
     MB.EH_engram.md, MB.NC.json, MB.NC_layer.md, MB.P1 / P1A / P1x / P9 / P9x .json, MB.P9_report.md, MB.QB.json,
     MB.QB_layer.md, ladder_5120_20261121.md.
   - Knowledge-use reports (knowledge_use/): MB.1-9 / EH / NC / P1 / P1A / P9 / QB.
   - Also MB's tasks.yaml / state history for the MB.\* tasks. The ledger directory has the same path on both branches
     but different contents. Either keep a copy (e.g. results/MB_ledger/) or rely on the backup tag.
5. **README numbers.** MB's DEEPSEEK41_README.md is the 5120 single-request README: switch table, the 5120 perf ladder
   at MB.9, run recipe with test_skip_positions. BT's README is the 8192 / packed one.
   - Carry MB's 5120 section into BT's README (owner plan: 5120 is the new default).
   - Update its numbers to MB.P9 / CV.1: steady 78.5k new tok/s at 51200, 75.2k at 139264, 72.0k at 524288, 66.1k at
     1M (gate run; device 57.1-71.8 ms). MB's README still shows MB.9's 70.6k / 68.5k / 62.1k.
6. **Not to carry:**
   - MB's known_issues ids that BT lacks (DS41-131, 135, 171, 263, 272, 277, 394, 404) are the prepared-program entries
     BT's curation deleted on purpose (supervision 2026-12-01 15:2x).
   - MB's other test files differ from BT's only by single-path docstrings, MB task notes or BT's packed / import
     moves. Checked: test_native_p18, fresh_common, test_indexer_block_select, test_p17_moe_plan, test_no_rebuild,
     test_skip_positions.

## 5. Device opens and host RAM

- BT: 3 for the gate (2 resident restarts + 1), plus 1 for the 5120 batch and 1 for the per-call wall series. The 8192
  records reused the resident's held model.
- MB: 3 direct safe-runner processes (5120 batch, 8192 records, per-call wall).
- Host RAM available stayed at 243-248 GB around every open (/scratch/$USER/cv1/mb_ram.log). Unaccounted RAM went from
  78.6 to 86.1 GiB.

## 6. Re-run

- Records:
  - `BRINGUP_CHUNK=<5120|8192> [CROSS_SKIP=decode] CROSS_LABEL=<label> scripts/run_safe_pytest.sh --run-all
    --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_cross_branch.py`, through the resident.
  - Then `tests/test_cv1_records.py` (CPU).
- Serving wall: `BRINGUP_CHUNK=5120 DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc
  DS41_DECODER_SKIP=decode CV1_POS=524288 CV1_SERVING_RUNS=30 ... tests/perf/test_cv1_serving_wall.py`.
- Gate: `gate CV.1 --spec .../galaxy_8x4-full/spec.yaml --check`.
