# Decode tail: final mixer + LM head + device sampler (one program per chip)

Files: `kernels/lmhead.hpp` (namespace `q4::lm`: top-32 heaps, list merges, integer sampler),
`kernels/test_lmhead.cpp` (the program), `tests/test_fused_lmhead.py` (placement, program build, accuracy /
distribution / perf tests). Reuses `kernels/hc_mix.hpp` (by include, unchanged) for the final hyper-connection mixer.

## What it computes (per chip c of the p300, TP=2)
1. `hs = hc_mix("hyper_connection_mixer.", h, with_inject=False)` from the final hyper state `h` [B, 8192] bf16
   (replicated). Same 64-core HC stage as the layers (`hc_mix.hpp`); the inject columns of `Wd` are zero for the
   final mixer and the inject result is ignored.
2. `logits_c = hs @ lm_head[:, 124160c : 124160(c+1)]` (bfp8 weight [2048, 124160] per chip, fp32 accumulation,
   HiFi4), packed as fp32 tiles and never written to DRAM (except in the debug-logits variant).
3. Per user row: top-32 (logit, vocab id) of the chip's 124160 logits (per-core heaps, then one merger core per row).
4. The 32 candidates per row are exchanged with the other chip over the fabric (in-kernel, 2 KB packets, global
   semaphore reset by the receiver) and merged with a total order (logit desc, id asc): both chips hold the identical
   global top-32.
5. Sampling per row on the merger core with integer arithmetic only (bit-identical on both chips and reproducible on
   the host): temperature, top_k (<= 32), top_p, min_p, greedy; random number = splitmix64(seed + (counter+1) * golden)
   with a per-row draw counter advanced on device (fixed seed reproduces, 64-bit seeds, no frozen state).
6. Token ids (int32) of all rows written to one persistent DRAM page; optional debug: final top-32 (fp32 logit bits,
   ids) per row, and the full logits (compile-time variant).

(sections below are filled from the measurements)
