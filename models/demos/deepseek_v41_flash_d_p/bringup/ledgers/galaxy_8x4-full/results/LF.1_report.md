# LF.1: long-history paths in every gate (test-only)

Two standing units in the gate's 40-layer accuracy load (BATCH_SHARED; the consistency file declares
`BATCH_MAX_SEQ = 1032192`, so the shared load is sized for it and no second load is needed). No model or fork code
changed. NON-MODEL CHANGE: none.

`gate LF.1 --check`: **PASS** (determinism 0.0; forced reference PASS; consistency PASS, every `lc_*_paths_on` = 1).

## 1. tests/packed/test_long_paths_forced_reference.py

This is test_packed_reference's chunk: 4 slots loaded with the golden state at 51200, lanes 2048 / 2048 / 1600 / 777,
compared against golden chunk_10 within drift-last.json's limits. Every layer runs on the decode-loaded model
(`_every_layer`, host lists only). The chunk runs four times from the same golden state, and every switch is
call-time:

| run | forced | how |
|---|---|---|
| def | nothing (the gate's env) | diagnostic baseline |
| lf | block top-k + packed gather engine | `indexer.force_block_select(True)`, `GATHER_ENGINE_ALWAYS=on` |
| lf_blk | block top-k only, checked against the plain top-k | `gather_engine.force(False)`, `PACKED_LONG_HIDE=off`, BSEL_CHECK |
| lf_long | block top-k + PB.6L long hiding | `PACKED_LONG_HIDE=on`, `Hide._long_items -> True`, `index_keys.DECODE_WIDE_ROWS -> 0`, engine off |

The engine replaces PB.6L's plan wherever it runs (`gather_hide.Hide`), which is why the plan gets its own run.

**Asserts that prove each path ran:**
- Every eligible glued-ring indexer call took the block path, and the block top-k call count equals the calls that
  chose it: 3 / 3 in lf, lf_blk and lf_long.
- lf: engine_chunks = 1, the engine table has 12 pieces over 4 sources, 8 regions.
- lf_long: the PB.6L plan ran (1), it gathered 5 pieces over 8 regions, and the engine did not run.
- lf and lf_blk: no PB.6L plan ran.
- lf_blk: 0 set mismatches on the 19419 real query rows. There were 12780 tie rows. Separately, 555 padding rows of
  lanes 2 and 3 differed; those rows score garbage queries and are not checked.

**Errors vs limits** (no new limit; drift-last.json):

| segment | final rel (limit 0.2422) | top-5 (limit 0.9943) | worst layer err / limit |
|---|---|---|---|
| seg0 (2048) | 0.12958 | 1.0 | 0.632 (L6) |
| seg1 (2048) | 0.12958 | 1.0 | 0.632 (L6) |
| seg2 (1600) | 0.12953 | 1.0 | 0.642 (L6) |
| seg3 (777) | 0.12748 | 1.0 | 0.653 (L7) |

The `_blk` and `_long` runs give the same values.

**Diagnostics:**
- lf vs lf_blk and lf_long vs lf_blk: final hidden max abs 0.0 and no differing layer, for every segment. The engine
  and the long plan move data byte-exactly.
- lf vs def: 1.34 (seg0-2) and 0.44 (seg3), first differing layer 2. This is the block top-k at ties (12780 tie
  rows, 0 mismatches).
- Run time: 321 s for the unit (def 131 s with the first-time builds, then about 54 s per run).

## 2. tests/packed/test_long_paths_consistency.py

The test covers histories 262144 and 1024000 on the agentic text (the ladder's history), with DECODER_SKIP=decode.
There are two cases: a single 8192-token request, and a 4x2k packed chunk in 4 slots. Every side starts from the same
state, because the previous chunk is re-run with every long path off before each side. The comparison covers every
executed layer's output (20) and every served write (window ring, compressed KV, index keys of the chunk's
positions): 68 records for single, 212 for 4x2k.

Sides:
- **a**: everything off.
- **c**: block top-k forced, with the plain top-k of the same scores checked beside it.
- **s**: the gate's env unchanged (PACKED_LONG_HIDE=on), as OV-142 asked.
- **fe**: c plus the gather engine forced.
- **fl**: c plus PB.6L forced.
- **fla**: a plus PB.6L forced.
- **ag**: added when fla differs from a. It is a with only fla's in-region plain top-k calls moved to the region grid
  (110 cores), each tie-checked against the whole-grid (120-core) top-k.

| case | served ran | records s vs a | max abs s vs a | fe vs c | fl vs c | fla vs a | ag vs fla | block ties (mism.) | grid ties (mism.) |
|---|---|---|---|---|---|---|---|---|---|
| single 262144 | none | 0 | 0 | 0 | n/a | n/a | n/a | 24576 (0) | 0 |
| 4x2k 262144 | long | 36 | 28.5 | 0 | 0 | 36 | 0 | 24576 (0) | 124 (0) |
| single 1024000 | block, engine | 41 | 36.4 | 0 | n/a | n/a | n/a | 24576 (0) | 0 |
| 4x2k 1024000 | block, engine | 104 | 57.6 | 0 | 0 | 0 | not run | 24576 (0) | 0 |

How the served side is checked: it must match the forced side that has the same choices, byte for byte. That is c
where it took the block top-k (0 records differ at 1M), fla where it ran PB.6L with the plain top-k (0 differ at 262k
4x2k), and a where it ran nothing (0 differ at 262k single). At 262k single, c and fe force the block top-k (3 / 3
eligible calls) and the single engine (1 chunk), even though the thresholds choose neither there. The unit fails if
the thresholds at 1M stop choosing block + engine. Run time: 627 s for the unit.

## 3. The 262k 4x2k difference (DS41-576, OV-142): localised; not a data-movement bug

This is the overseer's "real bug": served (PB.6L) vs all-off gives 36 of 212 records, max abs 28.5. Records are now
listed in layer order; the earlier string sort put ('out', 10) before ('out', 2). The first difference is **layer 2's
output, at 1.95e-3**, growing to 28.5 by layer 13.

- **fl == c byte for byte at 262k and 1M.** PB.6L's piece plan, with its pieces gathered in the attention, dec, topk
  and tails regions, moves the data exactly. The event log shows no piece gathered after its source's flush.
- **fla == ag byte for byte.** ag runs the same bytes with no long plan and no region at all; the only change is that
  layer 2's plain top-k runs on the region's 110-core grid instead of the whole 120-core grid. PB.6L is what puts
  that top-k into a ('topk', 2) region; at 262k it is the only plain top-k call that lands in one.
- **On the same scores**, the 110-core top-k differs from the 120-core top-k in 124 of 8192 rows. All 124 are set
  ties at the 512th value, with 0 mismatches.
- This is DS41-427: the index top-k's tie order follows its core count. The brief allows top-k differences at exact
  score ties, so the unit passes this case. Any difference that ag does not explain still fails it.
- The wide index-key decodes (the other part of PB.6L) do nothing under the gate's POS_DYNAMIC=on: `index_keys._decode`
  already takes the whole grid there, and the glued path decodes through batched multi-target calls. The test's
  counter saw no lone decode.
- Reproducer: `LC_POS=262144 LC_CASES=4x2k <the gate env> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/packed/test_long_paths_consistency.py` through `resident submit` (about
  6 min on a held model).

If the owner wants the served 262k path to match the off path bit for bit, the change is in the model: run the plain
top-k on one grid in and out of regions, or keep it out of PB.6L's topk region. That is not a correctness fix, and
nothing in this task changed it.

## 4. Test-harness problems found on the way (fixed in the tests; known_issues)

- **DS41-577:** with BRINGUP_POS_TOKENS set, `metrics.suffixed` tags `<metric>_limit` as `<metric>_limit_t<text>`.
  The gate then finds no limit, and a glob without a trailing `*` misses the name. Both tests record their gated names
  with the variable unset (`_rec` / `_untagged`).
- **DS41-578:** in a glued chunk, `packed_common.lane_rows` reads the wrong rows of a short lane. seg3's final hidden
  came out at rel 1.41. The test reads the final norm through the glued offsets instead. test_packed_reference has the
  same read; it passes only on unglued runs.
- core/batch's `BATCH_MAX_SEQ` regex reads only a single-line literal. black had wrapped the declaration, so the shared
  load came out too small.
