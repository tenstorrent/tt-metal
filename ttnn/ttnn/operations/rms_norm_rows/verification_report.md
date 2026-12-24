# Verification report: rms_norm_rows (Phase 0)

## Review (fixed / confirmed)

| Area | Finding |
|------|---------|
| Registry | four declarations inline; taggers `(inputs, axes)`; `validate()` first line of the entry point, SUPPORTED then EXCLUSIONS, typed refusals (subclass RuntimeError, satisfying the "ValueError or RuntimeError" contract); structural errors (gamma width, non-[1,1,R,W]) raise ValueError; no INVALID in the op file. `default_compute_kernel_config()` exported for `axes.py`. |
| Design conformance | grid filled (120/120 on 640x5632); block knobs `block_rows`/`block_cols`/`num_col_blocks` single-sourced in `_choose_split` → RT/CT args; reader batches a tile-row per barrier, writer a tile-row per flush; all three kernels read as one block. The split cost model was changed during build from "min block tiles" to "min block + exchange tiles" (avoids an 88-way exchange at R=32); op_design.md updated. |
| Ledger | CB inventory matches the descriptor; fp32 pages exactly where DEST results are carried (fp32_dest_acc_en always on). |
| Helpers | all compute through `eltwise_chain` / `reduce` / `prepare_reduce_auxiliary_tiles`; the only raw path is the unicast all-gather (justified in op_design.md API Mapping). |

## verify_supported (generated/solo_golden/rms_norm_rows/stage3)

| Category | Count |
|----------|-------|
| supported_pass | 9 |
| supported_fail | 0 |
| xfail_expected | 0 |
| xpass_drift / xfail_wrong_mode | 0 / 0 |

## Precision

| Shape | PCC | max abs | mean abs | rel RMS | ratio median (p01..p99) |
|-------|-----|---------|----------|---------|-------------------------|
| 32x64 | 0.9999986 | 1.80e-2 | 9.15e-4 | 1.86e-3 | 0.99928 (0.9956..1.0028) |
| 96x2048 | 0.9999985 | 4.02e-2 | 9.82e-4 | 1.92e-3 | 0.99920 (0.9955..1.0027) |
| 640x5632 | 0.9999985 | 4.53e-2 | 1.01e-3 | 1.93e-3 | 0.99917 (0.9955..1.0026) |

## Recommendations (not refinements)

- Shapes whose one-resident-block footprint exceeds the 1.1 MB L1 budget (far beyond INPUTS, e.g. R*W of tens of MB) raise RuntimeError; multi-block per core (regime R3) would lift it. No INPUTS cell is affected.
- The −0.08% ratio bias comes from tf32 truncation in srcA/srcB of the final multiply; harmless for PCC 0.9999, could be removed by an SFPU fp32 multiply at extra math cost.
- Golden runner infrastructure: see changelog (shared-build worktree).

## After Refinements 1–2 (generated/solo_golden/rms_norm_rows/final)

supported_pass 9, supported_fail 0, xfail_expected 0, drift 0. Perf case 42.4 us median (Phase 0 43.2 us); 1280x5632 75.0 us (83.5 us).

## Final (after Perf 1–2; generated/solo_golden/rms_norm_rows/final)

| Category | Count |
|----------|-------|
| supported_pass | 9 |
| supported_fail | 0 |
| xfail_expected | 0 |
| xpass_drift / xfail_wrong_mode | 0 / 0 |

Device kernel ns from the final golden run: 640x5632 35,256 (loose perf case 36,476); 32x5632 12,393; 64x5632 13,312; 1280x5632 71,565; 640x1408 11,773; 640x7168 45,719; 96x2048 9,461; 32x64 3,513.
Perf target 640x5632: 35,798 ns median (ttnn.rms_norm 90,700 → 2.53x; DRAM SOL ≈ 28,200 → gap 1.27x).
