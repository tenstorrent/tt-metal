# Changelog: g6_squeeze

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime R-copy-bank: one device program, bank-major coalesced DRAM→L1→DRAM page copy (reader NCRISC/NoC0, writer BRISC/NoC1, no compute kernel) over the full grid; implementer perf pass transposed the bank-major q-ranges over cores (c1 93.6 → 68.7 µs).
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE, ROW_MAJOR] (= TARGET); EXCLUSIONS=[]
- **Accuracy achieved**: bit-exact — PCC=1.0, max_abs_err=0, rel_rms_err=0, max ULP=0 (measured on 4 shapes via test_g6_squeeze_precision_baseline.py); special values (NaN payloads, ±inf, −0.0, denormals) preserved.
- **Golden suite at Phase 0**: 21 / 21 SUPPORTED cells passing (`verifier_report.json`: supported_pass 21, all loud categories 0); 5 regression refusal tests fail only under the eval L1-capture harness (pass under run_safe_pytest).
- **Issues encountered**: verifier fixed a BB-07 violation (descriptor rebuilt every call: 217 µs of 368 µs host time) with a per-signature descriptor cache → 128 µs/call; L1 ledger audited and updated; harness artifacts (L1 capture on refusals, precompile + monkeypatch leak) documented.
- **Tests added**: test_g6_squeeze.py, test_g6_squeeze_perf.py (implementer), test_g6_squeeze_precision_baseline.py, test_g6_squeeze_program_cache.py (verifier)
