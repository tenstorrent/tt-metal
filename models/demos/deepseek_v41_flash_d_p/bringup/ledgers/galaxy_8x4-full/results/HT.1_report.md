# HT.1 fix.1: an isolation case for Hide.tails' basic branch (STOPPED: the branch cannot run on HEAD)

## Result
I stopped the step. No test can reach Hide.tails' basic branch (tt/gather_hide.py:552-572) on HEAD. That is the
non-engine, non-owned loop over `oc.pk.segs` that calls `history_gather.chunk_periods(r.start, chunk, r.run_end)` and
builds the per-segment tail plans. It is blocked under every setting the packed path accepts, so the brief's metric
`tails_basic_calls > 0` cannot be met without a change to `tt/`, and the brief allows test changes only. I changed no
model code.

## Why (read from the code, then confirmed on the device)
1. `Hide` is made in one place only: `tt/packed_glued.py:659`, `GluedCall.__init__`. That call path is the glued
   one-call chunk, which needs PACKED_GLUED_ONECALL=on and PACKED_ATTN_ONECALL=on.
2. GluedCall's attention always calls `packed_onecall.sdpa_lanes` (`tt/packed_glued.py:1485`). That function asserts
   ROW_BFP4 records: `packed_onecall.py:172`, `assert bufs[0].dtype == ttnn.uint8, "PACKED_ATTN_ONECALL=on:
   HISTORY_FORMAT=bfp4 (ROW_BFP4 records)"`. So a glued chunk needs HISTORY_FORMAT=bfp4.
3. Under bfp4, `GluedCall.owned = history_gather.owned_on() = bfp4_on()` is True, and `owned_begin` registers every
   segment cache whose `history_key` is a tuple. With HISTORY_GATHER_HIDE=on (the default), every source therefore
   has an owned group, `Hide.groups` is non-empty, and `tails` takes the owned branch (:547-553).
4. The only bfp4 way to empty `Hide.groups` is HISTORY_GATHER_HIDE=off (`history_key` None, compressor.py:827). But
   then `prefetch_prepare` returns None (it needs a tuple key, history_gather.py:617) and `tail_prepare` finds no
   prefetch marker, so it returns None too. The loop runs, but it builds no plan and its `local_rows` is never used.
   That run would cover the lines but test nothing about the segment end.

So the plan-building loop is dead code under the shipped packed path. HISTORY_FORMAT=bf16 is a kept switch value,
but the glued one-call path cannot run with it.

## Device evidence (one run, the held model)
- Command: `gate HT.1 --spec ... --check --unit HT.1`, run with the gate's environment (DS41_SERVING_LOAD=full etc.).
- The batch reused HR.1's 40-layer load: "BATCH (F259): model reused (loaded by HR.1#test_packed_deep_sweep.0 in
  232 s)".
- The three switches were set only in the load's frozen settings snapshot, as test-reviewer (1) asked:
  HISTORY_FORMAT=bf16, COMPRESS_KV_SERVED=bf16, COMPRESSOR_FUSED=off. So test-reviewer (1)'s "no second model load"
  holds: the switches cost no load.
- The run then failed in `Bench.__init__` -> `runtime.compile` (the engine's own warm-up at startup, before any of the
  test's chunks). The path was adapter.py:503 `_compile` -> `prefill_packed` -> packed_glued.py:1485 `sdpa_lanes` ->
  AssertionError "PACKED_ATTN_ONECALL=on: HISTORY_FORMAT=bfp4 (ROW_BFP4 records)".
- So a serving process cannot even warm up with HISTORY_FORMAT=bf16 and PACKED=on.
- Unit wall: 36 s (pytest 24 s, the call 13.4 s). No perf claim.
- The failed Bench init could not free its runtime, its KV cache or its bf16-history slot states (no object, so no
  close()). I stopped the resident runner afterwards (`resident stop`), which also follows the brief.

## A second finding on the case the brief asked for (test-reviewer note 2)
The served-isolation small form (J's history [0, 6144), then J[6144, 8192) packed) cannot build a tail plan in the
basic branch even when the branch runs.
- `prefetch_prepare` and `prefetch` prefetch only `h = (start // chunk)` complete periods, and return None when that
  is 0 (history_gather.py:601-603, 623-625). `tail_prepare` then returns None (:651-657).
- So the basic branch needs a segment that starts past its first period, for example J[14336, 16384). That segment
  starts at 6144 into its period and ends on the period boundary, so `chunk_periods` gives 2 periods against start +
  chunk's 3.
- The test file uses that case: J [0, 8192), [8192, 14336), then J[14336,16384) | K | L | M [0, 2048).

## What the next step needs (owner / overseer decision)
One of these:
- (a) Accept that the branch is unreachable, and fold or remove it in `tt/gather_hide.py`. This needs a `tt/` change:
  the plan loop plus its `tails_input` / `tails_gather` / `tails_finish` users, if nothing else reaches them.
  `test_compress_kv_served` / `test_history_bfp4` may still use `history_gather.tail_*` on the single path; check
  before removing anything.
- (b) Make a bf16 history run in the glued one-call sdpa (`sdpa_lanes` with the fork's BF16 + kv_window), so the
  branch becomes reachable. Then rerun this test as it is.

The test file is in the tree as written (tests/packed/test_tails_basic_isolation.py). It records `tails_basic_calls`
(basic-branch calls that built a plan in the 4-segment chunk), `tails_basic_trimmed`, `tails_basic_mismatches` (vs
alone), `tails_basic_repeat_mismatches` (the packed world twice) and `tails_basic_model_loads`. It runs as soon as
(b) holds, and it fails clearly in Bench's warm-up until then.
