# t475: next FastH3 Turbo speed steps after ring-joint SDPA LoFi default-on

Written 2026-10-13 11:50 PDT. CPU-only plan; no device jobs, no builds.
Turbo head: origin/ttp/t473-turbo-make-ring-joint-sdpa-lofi-default- @ ae9534f5fb2c (t460 integration + LoFi
cherry-picks #57979/#58032/#58223, LoFi default, opt-out MINIMAX_H3_SDPA_MM_FIDELITY=hifi2).
All timings: blx01, AICLK clamped at 900 MHz, relative only (user #230).

## Where we are now (LoFi arm, #468 notes on ttp/t468-continue-t466-turbo-ring-joint-sdpa-lofi)

| clip | Text | VAE enc | Denoise (per step) | VAE dec | Total | target | still needed |
|---|---|---|---|---|---|---|---|
| 10 s seed 0, job 162 | 0.570 | 0.090 | 10.572 (2.643) | 1.988 | 13.352 | 7 s | -48% |
| 6 s mean seeds 0-4, jobs 165-169 | - | - | 6.672 (1.668) | - | 8.813 | 5 s | -43% |

10 s split (estimate from #466 one-layer microbench, job 103, random weights): attention module 40.75 ms/layer x 50
layers x 4 steps = ~8.2 s (77% of denoise); rest of the block ~12 ms/layer = ~2.4 s; VAE decode 2.0 s; text 0.6 s.
Even with every non-attention lever free (2.4 + 2.0 + 0.6 s), 10 s stays above 7 s unless attention drops by more
than half. Only sparse attention can close the gap at this clock.

## #465 plan status

| # | step | status | evidence |
|---|---|---|---|
| 1 | ring-joint SDPA LoFi | done, default-on | #466 microbench -15.6% ring SDPA; #468 e2e -10.7% denoise (10 s), -7.6% (6 s, 5 seeds), VBench neutral; #471 code, #472 review fail (stale test arm), #473 fix, #474 re-review pass |
| 2 | VSA/SLA fused ring path e2e, Turbo-SLA LoRA 0.85 | open | VSA_RING stall in job 996 unfixed (#453). SLA 0.85 gives colored noise (12-13 dB, #452). #454-#457: host selection matches LightX2V exactly; device ops correct on random data at k=176; real data checked per call only at sparsity 0. Real data at 0.85 never checked per call |
| 3 | sparse kernel efficiency | open, waits on 2 | VSA-0.9 fine kernel 19.2 ms vs dense 39.0 ms at 0.17x tile pairs (2.0x, ideal ~6x); K/V all-gathers 9.4 ms blocking (#453 job 995) |
| 4 | FP8 bf8 matmul subset | not started | PR #59880 numbers are slow-H3 only |
| 5 | bit-identical upstream bundle | not started | #56023, #59325, #58517/#58343/#55792 never ported (#413); #58676 done (#422/#438) |

Not to repeat: VSA-0.9 two-op or dense compare (#453/#457), precomputed AdaLN default-on (#407/#421), full bf8 (#444),
v1.2 adapter (#396).

## Upstream main (origin/main bf0cdd81c3b, 2026-10-13), none of these are in Turbo (base c2a4d40104d)
- d5461453b44 #59325 minimal_matmul: SwiGLU on the pack thread, block-float sigmoid, writer deferral. H3 ff1 is
  bias-free SwiGLU (transformer_block_minimax_h3.py:125), but Turbo runs ff1 through all_gather_minimal_matmul_async,
  whose compute.cpp still has the math-thread swiglu_block epilogue. The change has to be ported to that kernel.
- e99a4393920 #59905: releases the GIL during host tensor conversion and file I/O. This can help the VAE yuv
  readback worker that overlaps the decode waves (#427). Host-only change.
- ae3ec089fa8 #59214 (ring_attention_all_gather halo writer) and 765cca59a0a #59195 (ring_joint_sdpa idle cores
  at short prefill slabs): ring-attention perf. It is unknown whether H3's long slabs hit them; the microbench decides.
- Correctness only: 773c24d10d2 #59255 (dit_layernorm, nlp_create_qkv_heads_decode, rotary_embedding_llama; Turbo
  uses nlp_create_qkv_heads, not the decode op), 1c1ca93cb02 #59834 (matmul fp32 partials), 3a85ca63fe3 #60302
  (softmax fp32 bulk buffers). 1ee889d465c #59770 fixes sdpa_custom_mm, which Turbo's SDPA kernels do not call.
- 8f0630135b8 #59049 fast GELU_TANH: does not apply (H3 uses SwiGLU).

## Proposed tasks (blx01 only; one project job at a time; ordered)
1. SLA 0.85 on real data: find and fix the noise. This is the gate for every sparse-attention gain.
2. Bit-identical upstream bundle, gated by the one-layer microbench (no weights needed).
3. Per-op profile of one Turbo block at 10 s, plus a port of #59325's pack-thread SwiGLU into AG+MM ff1.
4. bf8 matmul subset by linear family (quality risk). Waits on 3's profile.

Staging cost: every e2e task needs MiniMax-H3 (135 GB) and the h3hf cache (115 GB) on blx01. #468 needed ~30 min of
throttled copy and 5 cold jobs (3 of them hit the warm deadline) before the A/B could run. Copying once and keeping
the data through tasks 1, 2-e2e and 4 (under #468's exception: free space at least 250 GiB, total at most 320 GB,
last task deletes it) is a coordinator decision.

Box now: blx01 ssh "No route to host" at 11:45 PDT 2026-10-13 (state/ready/blx01.READY still present). blx03 is
out until trays #364 (latest 10-17), and g15blx02-device is paused.
