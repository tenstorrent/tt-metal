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
