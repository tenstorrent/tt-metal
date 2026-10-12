# t435: LTX-2.3 8+3 stage numbers, 16-bit vs 8-bit (PR 50361)

## Setup
- Tree: blx01 /var/tmp/fasth3/t428/main @ 3ba039aee20 (origin/main, contains PR 50361), #428's build and JIT dir (t428/jit-main).
- Test, unmodified: models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled -k 4x8sp1tp0nl2_ring_is_fsdp0
  (seed 10, 1088x1920, 145 frames, 8+3). Fill mode: the gen #2 PERFORMANCE table is the warm trace-replay number.
- Arms: bf16 = LTX_QUANT unset (main default); bf8 = LTX_QUANT=all_bf8_lofi (PR 50361: bf8 qkv/ff weights, bf8 activations, LoFi, bf8 SDPA inputs).
- TT_DIT_CACHE_DIR unset: no tensorbin cache, each process converts weights from safetensors in its own dtype (no cross-dtype reuse).
- Two jobs, not one: a cold arm (weight load ~4.3 min + compile + 3 generations) is ~5-9 min, so two arms do not fit the 600 s cap.
  Both run back to back on blx01 at the same clock (900 MHz clamp: relative numbers only).

## Expected (PR 50361 body)
bf16 7.05 s (S1 2.47, S2 2.92) vs bf8 6.35 s (S1 2.19, S2 2.51): -10% total. Weight-only bf8: 6.8 s (-3.5%).

## Why #283 saw no difference
Its 8-bit arm was weight-only (LTX_QUANT_ACTIVATIONS=0, because full bf8 crashed in t48's fused rmsnorm, job 078),
ran on t48 with 8+2, and the arms differed in gate fold. Matched fold-off: 4.78 -> 4.62 s (-3.3%) = the PR's weight-only claim.

## #428 job 884
Reaped by the broker's 300 s no-stdout rule: run428.sh sends pytest output only to run.log. run435.sh tees it to stdout.

## Run
Driver: tt-project/t435/chain435.sh bf16 bf8 (detached, run folder 1619). Log: t435/chain.log; per-job logs t435/logs/, clips t435/out/<arm>/.
Next: when chain.log has T435_CHAIN_DONE, quote both gen #2 tables, build deltas, PCC/PSNR (t221/cmp221.py adapted), still frame.

## Run 1643 (2026-10-12 ~02:10 PDT)
- bf16 job 894: OK (409 s). Gen #2 (warm replay) table: enc 0.52, S1 2.92, up 0.14, S2 3.34, VAE 0.97, audio 0.47, total 8.37 s.
  Gen #1: total 10.72 (S1 2.93, S2 3.37). Note: each gen uses a different prompt (test default), so compare gen #2 vs gen #2.
  Weights: transformer_fusedgate (bf16) loaded. 900 MHz AICLK clamp (32 lines): relative numbers only.
- bf8 job 895 (LTX_QUANT=all_bf8_lofi, full tier) CRASHED on main, same as t48 job 078:
  TT_FATAL dit_fused_distributed_rmsnorm_device_operation.cpp:76 "Input dtype must be BFLOAT16 or FLOAT32, got BFLOAT8_B",
  at transformer_ltx.py:396 (norm2 of the residual right after attn1). Likely cause: attention_ltx._to_out_fused_addcmul's
  strided_all_gather_minimal_matmul_async branch (added by #52730, 2 days after PR 50361) passes no dtype, so the
  bf16 output pin is ignored and the residual stream becomes bf8. DISABLE_FABRIC_AGMM=1 skips that branch.
  Excerpt: logs/bf8_job895.excerpt.txt (full log logs/bf8_job895.log, untracked: >500 KB).
- Prior measured bf8 difference exists: #221/#251 (2026-10-08, t220 tree d791f4e9497, 6+1 medium schedule): S1 step
  275 -> 247 ms, S2 814 -> 722 ms (-10..-11%), total warm 5.672 -> 5.451 s (-3.9%). Not 8+3, so not the headline.
- Chain 3 (run folder 1643, chain435c): bf8w (LTX_QUANT=all_bf8_lofi LTX_QUANT_ACTIVATIONS=0, default fabric AGMM),
  bf8nf (full tier + DISABLE_FABRIC_AGMM=1), bf16nf (bf16 + DISABLE_FABRIC_AGMM=1, matched arm). Log t435/chain.log.
- Next: quote gen #2 tables of bf8w, bf8nf, bf16nf; deltas bf16 vs bf8w and bf16nf vs bf8nf; cmp (t221/cmp221.py with
  python_env/bin/python) on gen #2 mp4 (_2) bf8 vs bf16 per pair; still frame.

## Results (run 1644, 2026-10-12 02:45 PDT)
All 3 chain-3 jobs OK on blx01 (900 bf8w 381 s, 901 bf8nf 380 s, 904 bf16nf 319 s). No drops. Verbatim tables: TIMINGS.md.
Gen #2 (warm), s:      enc   S1    up    S2    VAE   audio total | S1+S2
 bf16   (894)         0.52  2.92  0.14  3.34  0.97  0.47  8.37  | 6.26
 bf8w   (900)         0.24  2.87  0.14  3.37  1.01  0.48  8.12  | 6.24  (weight-only: denoise -0.3%)
 bf16nf (904)         0.24  2.97  0.14  3.43  0.95  0.46  8.19  | 6.40
 bf8nf  (901)         0.30  2.67  0.14  3.05  0.96  0.48  7.60  | 5.72  (full tier vs bf16nf: S1 -10.1%, S2 -11.1%, total -7.2%)
Encoder 0.24-0.52 swings are noise (text encode, different jobs), not dtype.
PR 50361 expected: S1 -11.3%, S2 -14.0%, total -9.9% (full); -3.5% weight-only. Full tier matches within ~1-3 pts; weight-only
no longer gains on main (current main already lands at ~0).
Quality first pass (cmp435.py, gen #2, frame 72 stills in out/): bf8nf vs bf16nf PCC 0.790 PSNR 16.9 dB; bf8w vs bf16 PCC 0.873
PSNR 19.4 dB; control bf16nf vs bf16 (bf16 both, only AGMM path differs) PCC 0.962 PSNR 24.5 dB. Stills: same scene and boat,
composition drifts; full bf8 adds a stick across the boat. One seed only: needs the 5-seed check before calling it neutral.
