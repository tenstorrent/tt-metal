# KC.1: the fused KV compressor behind COMPRESSOR_FUSED (attempts 5-8)

## Attempt 7 (2026-12-22): the segment-end fix, OV-178's test fixes, the four gate units

### The fix (OT.1 report, section 'The fix'; one line each, before -> after)
- `tt/history_gather.py` `chunk_periods` (new): `nb = ceil(e / chunk)`, with `e = min(st + chunk, end)` (end None:
  `st + chunk`).
- `tt/history_gather.py` `owned_group` / `OwnedGroup`: no ends -> `ends` = each segment's `SegRun.run_end`.
- `tt/history_gather.py` `owned_tails_prepare` (:991): `nb = -(-(st + chunk) // chunk)` -> `chunk_periods(st, chunk, en)`.
- `tt/gather_hide.py` :560: `nb = -(-(r.start + self.chunk) // self.chunk)` -> `chunk_periods(r.start, self.chunk, r.run_end)`.
- `tt/gather_hide.py` :757: `nb = -(-(int(st) + chunk) // chunk)` -> `chunk_periods(st, chunk, en)` (g.ends).
- `tt/gather_hide.py` :770: device entry `(…, D_TAIL, ln, chunk, M, 0, 1)` -> `(…, D_TAIL_END, ln, chunk, M, 0, KV_BLOCK_SIZE)`.
- `tt/sparse_attention.py` `_compressed(ckv, start)` -> `_compressed(ckv, start, end=None)`, `nb = chunk_periods(start, g.chunk, end)`.
- `tt/packed_glued.py`: `att._compressed(ckv, r.start)` -> `att._compressed(ckv, r.start, r.run_end)`.
- `ds41/gather_engine/device/kernels/engine_derive.cpp` D_TAIL: a new kind 3 (D_TAIL_END). For a header segment,
  `hi = ceil(e / C) M` with `e = min(st + C, (actual_end / mul) mul)`. SEG_VALUE and actual_end 0 keep kind 2's
  `st + C` (`tt/gather_engine.py` D_TAIL_END = 3). It is a JIT kernel, so nothing was rebuilt.
- The bytes are unchanged away from a slot's capacity: for a whole-chunk segment or a single request, end = st + chunk.

### Isolation case (tests/packed/test_served_isolation.py `_segment_end`, ISOLATION_TEST file, the test's last case)
- Calls: J single [0, 6144), then a 4x2k packed chunk with J [6144, 8192) (st % chunk = 6144) | K | L | M [0, 2048).
- Each segment's outputs, served records and acks: shipped end (slots 0-3) vs the stock end start + chunk (slots 6-9).
- OV-178 (1): the one shipped packed call runs with `gather_engine.CHECK` on (one table readback).
  - Asserted: the device-derived table equals the host's trimmed table on every chip, the derive got D_TAIL_END
    entries, and the host trimmed in that call.
  - The device's kind 2, or a kind 3 with actual_end 0, gives the untrimmed range. Equality therefore shows the derive
    took the end kind with a non-zero actual_end.
  - Metrics: served_iso_segend_derive_tables / _derive_mismatches / _derive_end_entries.
- OV-178 (2): the stock side's builds are recorded as `served_iso_segend_stock_builds` (not gated) and taken off
  srv.builds. Comments in the function and at the call site say the case must stay last.

### Gate (four units, switch on): see "Attempt 7 gate" at the end of this file.


Owner brief 2026-12-21. Overseer notes OV-3, OV-159, OV-161, OV-163 to OV-165, OV-168 to OV-171.
Attempt 5 = attempt 4's change re-applied on SR.1 / SR.2 / MK.1 (OV-171), with the packed path simplified by MK.1.

**Probe: `pays`** (results/probes/KC.1.json, attempt 5). Headline 4x2k@1024000: -0.76 ms wall, -0.86 ms device a
chunk.

## Change (model only)
- **Setting.** `COMPRESSOR_FUSED` in tt/settings.py: `off` (default) / `on`.
  - `compressor_fused()` raises at build without `COMPRESS_KV_SERVED=bfp4_rows`, and with `STATIC_TABLES=on`.
  - `_fused_check` raises when a chip's rows are not in the op's `{256, 512, 640, 1024}`, when hidden rows are not whole
    (ATTN_SP32), or when the head dim is not 512. There is no fallback and no padding (OV-3).
- **The op call.** `TtCompressor._fused` (tt/compressor.py):
  - p (projection + TP gather, unchanged) goes to `fused_compress`. That is
    `ttnn.operations.ds41_kv_compressor`, NP.1's C++ op, which returns the bf16 latent plus the 320 B records
    (`FusedRecords`).
  - k is the index-key branch on the op's bf16 latent (wk, then k_norm, then stock rope), written as before.
- **One `valid` for the mesh (OV-161, DS41-605).** The native op takes one `valid` (a common runtime arg); it cannot
  take a per-chip value. The op always runs at `valid = n` (one program).
  - Single-request chunks where the chips' keeps differ (a padded last chunk; a replay's rows below write_start):
    `_mask_p` zeroes the dropped groups' p rows first (an fp32 multiply by a `ttnn.lt` / `ttnn.ge` mask of the SP
    row's load-time token iota; scalar thresholds). A zero p row gives a zero latent and the zero record, which is
    the bytes of the stock mask + encode.
  - Packed chunks (new in attempt 5, MK.1): nothing is masked before the op. MK.1 moved the packed padding mask after
    the SP gather, into the record move (`record_rows`' `keep`). So the op's unmasked records go into the same masked
    move as the stock `own_records`. Gone from attempt 4: the per-source `mesh_partition` + `repeat_interleave` +
    typecast + p multiply.
  - A whole single chunk masks nothing.
- **Off path.** HEAD's ops and bytes, unchanged: `fused` is False and every branch is the committed code.

### Which writes take the op's records (OV-159, OV-165)
Every served compressed-KV write under `on` moves the op's records. None encodes, and none runs latent + stock rope +
pack.

| write | under `on` |
|---|---|
| aligned single (start % S == 0) | `write_records`: the chip's own block as it is |
| unaligned single (follow-up) | `write_records`: all_gather of the records over SP, then `record_rows` (server order) |
| replay (`_write_from`, write_start inside the chunk) | p rows below `lo` and of groups past `end` zeroed; the records are gathered, rotated (page copies) and written at `lo` |
| padded last chunk | p rows of groups past `end` zeroed; then as aligned / unaligned |
| packed lanes (4x2k etc., `GluedCall._compress`) | the op's records gathered over SP; `write_lanes` / per-segment writes move them with MK.1's keep |

### Rules
- **Galaxy core rule (rule 18).** The op has no matmul (copy + SFPU) and runs on the whole grid. It is never called
  inside a gather-hide region (asserted). `_mask_p` is eltwise only.
- **Serving never rebuilds (rule 20).** The op's valid is always n. The single-chunk mask thresholds are scalars, as
  in PW.1's `records`. The packed keep is MK.1's device-derived `_ckeep`. Measured: 0 builds after warm-up in every
  probe cell, and the gate's test_no_rebuild cells all recorded 0.
- **Boxes (rule 15).** 8x4 at 2048 / 4096 / 5120 / 8192-token chunks fits the op. galaxy_4x4, loudbox_2x4 and
  quietbox_2x2 give 1280 / 2560 / 2560 rows a chip, so the switch refuses to build there and they run `off`.
- **Precision (rule 7).** The op is used as NP.1 built it: HiFi2 / fp32 DEST, the DeepSeek rounding (D1-D2). On vs
  the fp32 CPU reference equals off (ckv 0.1193, the bfp4 floor; k 0.0264-0.0265). The bytes differ from off in 18 of
  21 layer outputs, which the brief expects; the goldens judge them.
- **Reach metrics.** `compressor_fused_calls_<unit>` / `compressor_fused_records_served_<unit>` are written under the
  gate's exact names (`_reach_write`). `metrics.record` would append F276's `_t<text>` tag, so the
  BRINGUP_POS_TOKENS=agentic_cc units would show as MISSING.

## Inventory of today's bf16 ckv (STEP 1)
- `TtCompressor.__call__`'s ckv is read only by `TtCompressor.write` (single, `_write_from`) and by
  `GluedCall._compress` (packed).
- Under bfp4_rows, PW.1 turned every one of those into "encode own rows once, move records". The history gathers read
  the served slab's records (RG.1, SR.1). Window, load_host, to_host, served_bytes, the goldens and the decode contract
  read records.
- **No consumer needs bf16 ckv under the switch.** The only exception is the component-test host fn
  (`bringup/hooks.py _compressor_host_fn`). It calls `module(xd, start)` without `end`, which asserts under `on`. It is
  not in this gate, and hooks.py is outside my paths.

## Known 4-bit gaps (owner remark 5): how the op changes each
- `single_gather.py:222-234` / owned packs: closed by RG.1 / SR.1 (they move the served records). The op does not
  touch them; they read the slab.
- Packed served writes (`lanes_ok` excluding record caches): closed by PW.1 / MK.1. Under `on` they move the op's
  records with MK.1's keep. Nothing is packed after the op, and nothing is masked before it.

## Gate (`gate KC.1 --check`; log run1/logs/KC.1.units.log, KC.1.check.log)

| unit | result | reach: op calls / records served |
|---|---|---|
| test_ds41_kv_compressor (--device auto) | PASS | (op unit test) |
| test_compress_kv_served | PASS (10 tests, (a) included) | 4 / 2 |
| test_history_bfp4 | PASS (bfp4-served mode, records exact for sources 2, 8, 14) | 16 / 16 |
| test_determinism | PASS (max abs diff 0) | 96 / 96 |
| test_chunk8192_reference | PASS | 32 / 32 |
| test_packed_fast_tier | PASS | 1028 / 1028 |
| test_served_isolation | PASS | 604 / 604 |
| test_packed_deep_sweep | PASS | 1024 / 1024 |
| test_no_rebuild | PASS (0 builds after warm-up, every layout) | 668 / 668 |
| test_long_paths_forced_reference | PASS | 12 / 12 |
| test_long_paths_consistency | PASS | 64 / 64 |
| test_long_golden_packed_l02 | **FAIL** (assert before any check; below) | 1 / 1 |
| test_packed_walls (1x8k) | PASS | 4096 / 4096 (one name for both walls units) |
| test_packed_walls.15.0 (4x2k) | PASS | (same) |
| test_profile | **NOT RUN** (below) | - |

- **test_long_golden_packed_l02 fails in `history_gather.owned_tails_prepare` (DS41-607).**
  - The error is `AssertionError: (8320, 8192)` at tt/history_gather.py:979, at layer 2's packed attention tails.
  - Each segment starts at p0 = 522240 in a chunk-8192 load, so `local_rows = ceil((st + chunk) / chunk) * stripe / r`
    = 65 blocks = 8320 rows. The test's states are `new_state(524288)`, 64 blocks = 8192 rows.
  - The numbers depend only on the starts, the chunk and the capacity, not on COMPRESSOR_FUSED, so the off side hits
    the same assert. It is a gap in the 4-bit owned-tails path at a segment that ends at capacity. Not fixed: it is
    outside this perf pick, and the brief says stop.
  - No err_state / lg_chunk_err value was reached (OV-170). The OV-170 asserts are in the test.
- **test_profile cannot run in the gate's perf process (DS41-609, F283).**
  - Its env has no `DS41_DECODER_SKIP=decode`, so it executes 40 layers. The packed perf units (no_rebuild,
    served_isolation, packed_walls) hold a 21-layer model.
  - `tests.one_load` refuses the second load: "KC.1#test_profile.0 needs another model ... differ from
    KC.1#test_no_rebuild.0's". This is a tasks.yaml composition issue.
  - I did not run it alone: a frozen test failed, and the brief forbids profiling then.
- To pass, the owner has to decide on DS41-607 (fix the tails' capacity, or size the test's states to whole blocks)
  and on DS41-609 (test_profile's env or its own process).

## Probe (results/probes/KC.1.json, attempt 5, verdict pays)

**Op section** (tests/perf/test_kc1_op_probe.py; mesh 8x4, no model; TtCompressor call + served write; 150 calls;
sync ms a call):

| case (8192 chunk) | off | on |
|---|---|---|
| r2 whole | 1.044 | 1.000 |
| r2 padded | 1.612 | 1.519 |
| r2 unaligned | 1.226 | 1.168 |
| r2 replay | 1.820 | 1.807 |
| r1 whole | 0.974 | 0.948 |
| r1 padded | 1.222 | 1.222 |
| r1 unaligned | 1.107 | 1.046 |
| r1 replay | 1.678 | 1.618 |

- The section is host-bound (~1 ms of enqueue).
- On vs the fp32 CPU reference = off: ckv 0.1193 (r2) / 0.1181-0.1182 (r1), k 0.0263-0.0265.
- Rows outside each write are byte-equal on vs off, and on is deterministic. Raw:
  /scratch/dnijemcevic/kc1/a5/op_probe.json.

**Model** (tests/perf/test_kc1_model_probe.py): layers 0-20, DECODER_SKIP=decode, chunk 8192, the gate's packed env,
one load. A (off: the stock compressor with COMPRESS_KV_SERVED=bfp4_rows) and B (on) interleaved, 15 rounds, medians.

| cell | sync off | sync on | device off | device on | gain wall / device |
|---|---|---|---|---|---|
| 4x2k@1024000 (headline) | 101.17 | 100.42 | 99.01 | 98.16 | 0.76 / 0.86 |
| single@131072 | 82.50 | 82.52 | 80.78 | 80.67 | -0.02 / 0.11 |
| single@1024000 | 96.25 | 95.88 | 94.10 | 93.72 | 0.37 / 0.39 |

- 0 builds after warm-up and 0 nondeterministic layers.
- Each on cell made 8 op calls and 8 served record writes, with 0 masked.
- 18 of 21 layer outputs differ on vs off: the op's DeepSeek rounding (FUSED_COMPRESSOR_SPEC D1-D2), expected.
- Raw: /scratch/dnijemcevic/kc1/a5/model_probe_ab15.json.

## B next to the 16-bit ladder (OV-168; the 16-bit rows are LD.2 / IX.7, not re-measured)
B is this attempt's gate units test_packed_walls (1x8k) and test_packed_walls.15.0 (4x2k), which use the same method as
LD.2 / IX.7. Walls are back to back ms a chunk; device is the steady profiled chunk; sections are the slowest chip's ms.

| ladder | case | pos | steady wall | resumed wall | device | compressor | kv | history_gather |
|---|---|---|---|---|---|---|---|---|
| LD.2 | 1x8k | 131072 | 85.9 | 86.1 | 76.95 | 0.43 | 0.00 | - |
| IX.7 | 1x8k | 131072 | 85.7 | 85.1 | 77.06 | 0.42 | 0.00 | - |
| **B (KC.1 on)** | 1x8k | 131072 | 85.3 | 86.4 | 75.6 | 0.27 | 0.00 | - |
| LD.2 | 1x8k | 1024000 | 103.9 | 104.5 | 93.56 | 0.42 | 0.00 | - |
| IX.7 | 1x8k | 1024000 | 103.1 | 103.4 | 92.45 | 0.42 | 0.00 | - |
| **B (KC.1 on)** | 1x8k | 1024000 | 101.7 | 103.0 | 92.6 | 0.27 | 0.00 | - |
| LD.2 | 4x2k | 131072 | 89.3 | 86.4 | 76.76 | 2.40 | 0.32 | 0.18 |
| IX.7 | 4x2k | 131072 | 88.1 | 85.4 | 76.96 | 2.42 | 0.32 | 0.23 |
| **B (KC.1 on)** | 4x2k | 131072 | 88.1 | 89.8 | 75.9 | 1.49 | 0.32 | 0.10 |
| LD.2 | 4x2k | 1024000 | 108.8 | 106.2 | 94.79 | 2.45 | 0.32 | 1.01 |
| IX.7 | 4x2k | 1024000 | 106.8 | 105.0 | 93.26 | 2.41 | 0.32 | 0.86 |
| **B (KC.1 on)** | 4x2k | 1024000 | 105.7 | 102.5 | 94.9 | 1.50 | 0.32 | 0.69 |

- The compressor section drops from 0.42 to 0.27 ms at 1x8k and from 2.4 to 1.5 ms at 4x2k against the 16-bit
  ladder.
- The whole-chunk device time is within about ±1 ms of the 16-bit rows. The A side (4-bit, stock compressor) was not
  re-run as a ladder; the probe above is the same-load A/B.

## Files
- tt/settings.py: `COMPRESSOR_FUSED`.
- tt/compressor.py:
  - `FUSED_ROWS`, `compressor_fused`, `FusedRecords`, `fused_compress`;
  - the reach counters (`_reach`, `_reach_write`, `reach_flush`);
  - `TtCompressor._fused`, `_mask_p`, `_fused_check`;
  - the write paths taking `FusedRecords`.
- tt/model.py: the single-chunk call passes end / write_from, and frees FusedRecords.
- tt/packed_glued.py: `GluedCall._compress` takes the op's records in place of `own_records`.
- tests/test_compress_kv_served.py: test_fused_records (a).
- tests/test_history_bfp4.py: the bfp4-served mode (b).
- tests/packed/test_long_golden_packed_l02.py: OV-170's asserts.
- tests/perf/test_kc1_op_probe.py: the op probe. tests/perf/test_kc1_model_probe.py is unchanged.
- Non-model: nothing new in this attempt. The op files are NP.1's / f5bc86643e3's, already in the tree
  (results/NONMODEL_inventory.md). No rebuild and no C++ change.

## Attempt 7 gate (four units, COMPRESSOR_FUSED=on, COMPRESS_KV_SERVED=bfp4_rows)

| unit | result | reach: op calls / records served |
|---|---|---|
| test_determinism | PASS (max abs diff 0, code / novel 0; attempt 6 run, same code) | 96 / 96 |
| test_compress_kv_served | PASS (mesh byte identity (a) included) | 4 / 2 |
| test_served_isolation | PASS (every side 0 mismatches, builds after warm-up 0 in 74 calls; segment-end case below) | 1024 / 1024 |
| test_long_golden_packed_l02 | **FAIL**: lg_chunk_err_topk_idx_L02 only (below) | 1 / 1 |

### Segment-end case (served isolation, OV-178)
- Shipped end vs stock end, 4 segments: outputs 0 (max |diff| 0.0), served 0, acks 0.
- 9 host trims, all in the checked call.
- Derived tables read back: 1 (packed); equal to the host's trimmed table on every chip; 12 D_TAIL_END entries.
- Builds: shipped unforced calls 0, stock side 0 (recorded, not gated).
- Forced engine: 1 build (recorded, not gated). It is the derive's first call at this site: the test's MAX_SEQ
  147456 never takes the engine at warm-up. Both sides' packed calls force GATHER_ENGINE_ALWAYS=on. Without it, J's
  6144-token history takes GH.1's basic plan, and the device derive is never reached: the first run read back no
  table.

### 512k packed golden (test_long_golden_packed_l02; attempt 6 run, same tt/ code)
- Paths: gather engine 1 chunk, block top-k 1 of 1 due (packed), verified vs the plain top-k: 0 mismatches
  (8192 rows, 7754 tie rows). lgp_paths_on 1.

| request | L0 / L1 / L2 rel (limits) | compress_kv chunk rows (limit) | index_k (limit) | topk_idx chunk rows (limit) |
|---|---|---|---|---|
| r0 | 0.0221 / 0.0299 / 0.0522 (0.0574 / 0.0742 / 0.1150) | 0.1142 (0.2025) | 0.0292 (0.2356) | **1.000 (0.2942)** |
| r1 | 0.0200 / 0.0256 / 0.0471 (0.0572 / 0.0708 / 0.1027) | 0.1135 (0.2016) | 0.0287 (0.2367) | **1.000 (0.2924)** |
| r2 | 0.0191 / 0.0268 / 0.0466 (0.0543 / 0.0690 / 0.1018) | 0.1138 (0.2020) | 0.0291 (0.2366) | **1.000 (0.2899)** |
| r3 | 0.0196 / 0.0278 / 0.0477 (0.0541 / 0.0715 / 0.1025) | 0.1143 (0.2028) | 0.0293 (0.2357) | **1.000 (0.3078)** |

- Every state over every position also passes: worst state rel 0.1108 (pcc 0.9939); worst index-state overlap 0.996.
  The window_kv, engram_tail and compress_partial chunk checks pass.
- **topk_idx = 1.0 is a readout gap, not the op (DS41-611).**
  - A packed chunk never puts its segments' top-k into the request states. Only the single path's indexer does
    `st.put(st.topk, ...)` (tt/model.py:705); packed_glued keeps the top-k inside the call.
  - `DS41DeviceState.to_torch` therefore returns -1 for rows [522240, 524288), and the overlap is 0.
  - The top-k itself is right: the device block top-k equals the plain top-k, and layer 2's output is within half its
    limit.
- Not fixed here: it changes the packed serving path, or the frozen test. Owner decision: a per-segment top-k put
  (device cost per chunk) or another readout of the packed top-k.
- OV-170: err_state_compress_kv / lg_chunk_err_compress_kv did not trip.

## Attempt 8 (2026-12-22, OV-179): the packed 512k unit without topk_idx

### Change (test only, no model change)
- tests/packed/test_long_golden_packed_l02.py: the per-request comparisons (check_states, _chunk_check) read the golden
  through `_Served`, which leaves out `NOT_SERVED = ("topk_idx",)`. The docstring says why: the top-k is not served
  (serving_contract.md:261), and only the single path stores it (tt/model.py:705). A packed chunk leaves it at -1.
- The packed top-k stays gated where it is computed: each block top-k call is checked against the plain top-k of the
  same scores (lgp_bsel_mismatches == 0, tie rows counted). Every other comparison and limit is unchanged.

### 512k packed golden (gate KC.1 --check --unit KC.1#test_long_golden_packed_l02, 04:35-04:40, switch on)
- pytest: **1 passed** (rc 0, 243 s; resident runner, 1 model load).
- Paths: gather engine 1 chunk; block top-k 1 of 1 due (packed); verified against the plain top-k on 8192 rows
  (7754 tie rows): 0 mismatches. lgp_paths_on 1.
- Prefix load 7.6 s; chunk 17.2 s.
- Reach: compressor_fused_calls 1, records_served 1.

| request | L0 / L1 / L2 rel (limits) | compress_kv state (limit) | compress_kv chunk rows (limit) | index_k chunk rows (limit) | window_kv L2 (limit) |
|---|---|---|---|---|---|
| r0 | 0.0221 / 0.0299 / 0.0522 (0.0574 / 0.0742 / 0.1150) | 0.1108 (0.2023) | 0.1142 (0.2025) | 0.0292 (0.2356) | 0.0312 (0.0977) |
| r1 | 0.0200 / 0.0256 / 0.0471 (0.0572 / 0.0708 / 0.1027) | 0.1108 (0.2023) | 0.1135 (0.2016) | 0.0287 (0.2367) | 0.0276 (0.0876) |
| r2 | 0.0191 / 0.0268 / 0.0466 (0.0543 / 0.0690 / 0.1018) | 0.1108 (0.2024) | 0.1138 (0.2020) | 0.0291 (0.2366) | 0.0266 (0.0884) |
| r3 | 0.0196 / 0.0278 / 0.0477 (0.0541 / 0.0715 / 0.1025) | 0.1108 (0.2023) | 0.1143 (0.2028) | 0.0293 (0.2357) | 0.0287 (0.0969) |

- Also on every request: index_k state 0.0254 (limit 0.235). compress_partial is 0 (limit 0), and so is engram_tail
  (limit 0.667). window_kv L0 is about 0.0048 and L1 0.016-0.019, all within their limits.

### Gate verdict: FAIL, from a gate-infrastructure bug, not the test (DS41-612)
- The pytest run passed, but the gate marked the unit FAIL on 8 metrics:
  `err_state_engram_tail_L01_r<k>_tagentic_cc` and `lg_chunk_err_engram_tail_L01_r<k>_tagentic_cc`.
  - Every value is 0.0, and its limit (0.667) is recorded as `..._r<k>_limit_tagentic_cc`.
  - The gate reports "no ..._limit recorded".
- Cause: models/demos/common/bringup/core/gate.py:94 `_TEXT_TAG = re.compile(r"(_t[^_]\S*)$")`.
  - `search` takes the leftmost match, so the tag becomes `_tail_L01_r0_tagentic_cc`.
  - `_limit_of` then looks up `err_state_engram_limit_tail_L01_r0_tagentic_cc` (checked: it returns None).
  - Every other metric, all 237 of them, passes its limit.
- This attempt did not cause it. Attempt 7 recorded the same names and failed on topk_idx first.
- The fix belongs in shared code (models/demos/common/), which this brief does not allow, so it is not fixed here. It
  needs the owner or overseer: anchor `_TEXT_TAG` on the run's actual tag (e.g. `_t<POS_TOKENS>`), or try every `_t`
  split in `_limit_of`.
- Once fixed, the recorded run is enough: its metrics are in run1/delta/KC.1.json on the same code, so no device re-run
  is needed.

### Units on this code
- test_determinism, test_compress_kv_served and test_served_isolation: PASS (attempt 7, kept; unchanged code).
- test_long_golden_packed_l02: test PASS; gate FAIL on DS41-612 only.
