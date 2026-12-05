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
