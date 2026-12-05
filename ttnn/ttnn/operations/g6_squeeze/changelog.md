# Changelog: g6_squeeze

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime R-copy-bank: one device program, bank-major coalesced DRAM→L1→DRAM page copy (reader NCRISC/NoC0, writer BRISC/NoC1, no compute kernel) over the full grid; implementer perf pass transposed the bank-major q-ranges over cores (c1 93.6 → 68.7 µs).
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE, ROW_MAJOR] (= TARGET); EXCLUSIONS=[]
- **Accuracy achieved**: bit-exact — PCC=1.0, max_abs_err=0, rel_rms_err=0, max ULP=0 (measured on 4 shapes via test_g6_squeeze_precision_baseline.py); special values (NaN payloads, ±inf, −0.0, denormals) preserved.
- **Golden suite at Phase 0**: 21 / 21 SUPPORTED cells passing (`verifier_report.json`: supported_pass 21, all loud categories 0); 5 regression refusal tests fail only under the eval L1-capture harness (pass under run_safe_pytest).
- **Issues encountered**: verifier fixed a BB-07 violation (descriptor rebuilt every call: 217 µs of 368 µs host time) with a per-signature descriptor cache → 128 µs/call; L1 ledger audited and updated; harness artifacts (L1 capture on refusals, precompile + monkeypatch leak) documented.
- **Tests added**: test_g6_squeeze.py, test_g6_squeeze_perf.py (implementer), test_g6_squeeze_precision_baseline.py, test_g6_squeeze_program_cache.py (verifier)

## Refinement 1 — Speed up the perf-flagged TILE profile (c1)
- Date: 2026-12-05
- What was done: New schedule knob `BANK_RUN_BYTES` (host constant, CT arg `run_pages = max(1, BANK_RUN_BYTES // A)` to both kernels, in the descriptor cache key together with every other program-shaping knob). The page order q is now superblocks of `run_pages·NB` page ids, each walked bank-major (`0` = one superblock = the Phase-0 pure bank-major order). A block became a q-window of ≤ `block_pages` pages moved as one NoC transfer per bank-local run, with one read barrier / write flush per block (`for_each_block` + `for_each_run` in `g6_squeeze_schedule.hpp`). Default 2048 B: every core sweeps all 8 DRAM banks in 2 KiB coalesced runs instead of streaming 1–2 banks. `MIN_BLOCKS_PER_CORE` 1 → 2 (Overlap lamp: both `cb_stage` slots live). Reused: the existing reader/writer/CB/descriptor and the bank-major mapping math; Added: the superblock wrapper and the run iterator.
- Perf (device kernel ns, BH p150, 110 cores, same-session A/B): c1 68.2 → ~59–62 µs; c22 290 → 238 µs; c5 76 → 66; c20 278 → 233; c28 3.42 → 2.41 ms; c29 1.68 → 1.22 ms; c27 1.66 → 1.22 ms; c14 780 → 613; c12 368 → 311; c10 94 → 81; c7 23.4 → 21.1; c18 1.44 → 1.33; c6 2.94 → 2.87; c17 ≈8.8 (unchanged). c1 ablation: read-only 33 µs, write-only 42 µs → write half binds, ≈420 GB/s combined DRAM traffic. Nulls: block × depth sweep on the old order, posted writes (reverted).
- Accuracy achieved: bit-exact (torch.equal on int16 view) on every swept shape and config; PCC=1.0, relative RMS=0.
- Golden test progress: 21/21 passing (test_golden.py).
- Issues encountered: the Tracy `--profile` wrapper intermittently exits 70 (or drops CSV rows) on multi-op runs; plain re-runs pass — measurement artifact only.
- Tests added: test_g6_squeeze_perf_sweep.py (env-driven knob sweep, skipped unless `G6_SWEEP` is set; asserts bit-exactness per config).

## Refinement 2 — Speed up the perf-flagged ROW_MAJOR profile (c6)
- Date: 2026-12-05
- What was done: Added the planner's Grid-synchronization lamp as a host knob `MIN_BYTES_PER_CORE` in `g6_squeeze_program_descriptor.py` (`_work_grid`: split over the first `ceil(P·A / MIN_BYTES_PER_CORE)` cores row-wise, else the whole grid), included in the descriptor cache key. It is parked at `0`, which keeps the whole grid and produces exactly the same program as before, because every cap measured slower. Reused: `split_work_to_cores` (it now takes a CoreRangeSet), core order, kernels and CB, all unchanged. Added: one knob and one helper.
- Perf (device kernel ns, BH p150): c6 ≈2.85 µs at default (Phase 0 was 3.4 µs; that gain came from Refinement 1). Core-count sweep on c6: 110 cores 2.80 µs, 66 cores 3.74, 33 cores 3.40, 17 cores 3.65, 9 cores 3.93. Sweep on c18: 80 cores 1.31 µs, 40 cores 1.34–1.67, 20 cores 1.50–1.74, 10 cores 1.78, 5 cores 2.05. `MIN_BLOCKS_PER_CORE` × `BANK_RUN_BYTES` on c6: flat, with 512 B / 1 KiB runs worse. Swapping the reader and writer NoCs: c6 4.1 µs, c1 82 µs (removed). Ablation on c6: no-NoC floor 0.34 µs, reads only 1.85 µs, writes only 2.2 µs, full 2.85 µs, so the bottleneck is the DRAM rate (≈424 GB/s combined, with the write half binding), not launch.
- Accuracy achieved: bit-exact (torch.equal on the int16 view) on c6, c18 and c1 for every swept config; PCC=1.0, relative RMS=0.
- Golden test progress: 21/21 (the default program is identical to Refinement 1's; the unit suite was re-run and passes).
- Issues encountered: None.
- Tests added: none (the existing `test_g6_squeeze_perf_sweep.py` drives the new knob through `G6_SWEEP=MIN_BYTES_PER_CORE=...`).

## Refinement 3 — Speed up the large members of the flagged ROW_MAJOR class (c28)
- Date: 2026-12-05
- What was done: Changed no code; the verifier note asks for this when Refinement 1 has already brought c28 within 1.35× of its bound. Measured c28 on the current tree: 2.41 ms. That is down from 3 517 µs and is 1.15× of the 2.10 ms nominal bound, the gain coming from Refinement 1's 2 KiB all-bank runs plus 2 blocks per core. Ran the refinement's suggested block × depth co-tune on the Refinement-1 page order through `test_g6_squeeze_perf_sweep.py`. Settings (STAGE_DEPTH, STAGE_BUDGET_BYTES): (2, 1 MiB), (3, 1 MiB), (4, 1 MiB), (8, 1 MiB), (4, 256 KiB), (2, 256 KiB), (2, 1.25 MiB), and (2, 1 MiB) with MIN_BLOCKS_PER_CORE=1. Results were 2.388–2.425 ms, all within noise (measured null), so the defaults stay. Bottleneck: the DRAM rate (≈447 GB/s combined), with the write half binding, as the c1 and c6 ablations found. Next lever would be the write path (trid double-issue on writes, write order across banks).
- Accuracy achieved: bit-exact (torch.equal on the int16 view) for every swept config on c28; PCC=1.0, relative RMS=0.
- Golden test progress: 21/21 (the program is unchanged since Refinement 2).
- Issues encountered: None.
- Tests added: none (the sweep uses the existing test_g6_squeeze_perf_sweep.py).
