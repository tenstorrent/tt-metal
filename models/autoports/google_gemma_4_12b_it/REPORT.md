STATUS: current item: tau2 long eval + prefill sliding-window SDPA narrowing | started at: 2026-12-18T10:30Z | next item: fused decode attention (profile stock ops first), swe-short | latest decode DRAM util @ b1/32K: 0.648

# google/gemma-4-12B-it on p300 (1x2 Blackhole, TP=2)

Target: chips 0,1 of one p300c card (mesh 1x2, TP=2), HF revision 43c9d014b231474fa7212dbb48a762566c2b255d, text
model only. Run spec: `run_spec.json` (copy of `bringup/run_spec.json`). Served with vLLM 0.32.0 + vllm-tt-plugin
through `tt/generator_vllm.py` (`serving/serve.sh MODEL=gemma4`).

## Outcomes (latest)

### 1. Decode (traced step, generator, ms per step and DRAM utilization = floor / measured)
Floor = bytes each chip reads per step / 512 GB/s (`scripts/roofline.py`: bfp8 weights 5.80 GB + bfp8 LM head 0.535 GB
per chip + bfp8 KV at the context; sliding layers read the 1024 window).

| batch | context | ms/step | floor ms | DRAM util | tok/s total |
|---|---|---|---|---|---|
| 1 | 4096 | 19.40 | 12.61 | 0.650 | 51.6 |
| 1 | 32768 | 20.21 | 13.10 | 0.648 | 49.5 |
| 1 | 262144 | not run yet (needs the window-only sliding tables in the timing test) | 17.00 | | |
| 4 | 32768 | 23.70 | 15.30 | 0.645 | 168.8 |
| 16 | 4096 | 28.14 | 16.27 | 0.578 | 568.5 |
| 16 | 32768 | 38.68 | 24.07 | 0.622 | 413.6 |
| 16 | 262144 | does not fit: 38 GB KV per chip (16 x 262144 tokens) > 33.9 GB DRAM | 86.46 | | |

Part by part (b=4, per layer, measured with the per-stage test; per step x48):
| part | measured µs | own floor µs | gap |
|---|---|---|---|
| P1: qkv projection + head norms + rope (fused, 1 program) | 60-76 | 33-37 | ~30-40 µs |
| stock ops: paged_update_cache x2, SDPA decode, reshard, nlp_concat_heads_decode | ~75 | ~5 (KV read at 4K) | ~70 µs (launch + small ops) |
| P4: Wo + all-reduce + post-attn norm + residual + gate/up + GELU + down + all-reduce + norms (fused, 1 program) | 255-258 | 200-216 | ~45 µs |
| LM head (fused: final norm + 262144-wide bfp8 matmul + softcap + per-core top-64) | 1123-1176 | ~1040 | ~100 µs |
| embedding (fused) + sampler (topk merge of 2x1024 candidates, ttnn.sampling) | ~30 + 171 | ~0 | ~200 µs |

### 2. Prefill (generator through the adapter, cold, seconds and FPU utilization = FPU floor / measured)
FPU floor: tile matmuls of the busiest chip x 32 cycles/tile (HiFi2) / (110 cores x 1.35 GHz), attention included.

| prompt | seconds (served TTFT, cold) | FPU floor s | FPU util |
|---|---|---|---|
| 128 | 0.066 served TTFT incl. first token (adapter prefill 63.5 ms; 85.6 traced with minimal_matmul, 97.8 eager) | 0.005 (weight read 12.4 ms dominates) | 0.08 (0.19 vs weight-read floor) |
| 2048 | 0.303 | 0.076 | 0.251 |
| 4096 | (to measure) | 0.155 | |
| 8192 | 1.389 | 0.317 | 0.228 |
| 32768 | 6.547 | 1.443 | 0.220 |
| 262144 | not run (served max_model_len 65536, see limits) | 24.5 | |

### 3. Served speed (vLLM, `serving/bench_served.py`, async decode, device sampling, greedy, ignore_eos)
Latest (commit with traced short-chunk prefill + 1D matmuls at 256 rows; bench/g7.json):
| point | TTFT | ms/token after first | tok/s per user | tok/s total |
|---|---|---|---|---|
| 1 user, 128 in / 128 out, warm | 66.3 ms | 18.58 | 53.8 | 52.8 |
| 4 users, 128/128 cold | 211 ms | 19.82 | 50.5 | 187.6 |
| 16 users, 128/128 cold | 948 ms | 24.06 | 41.6 | 510.8 |
| 1 user, 2048 in cold | 303 ms | 19.52 | 51.2 | |
| 1 user, 8192 in cold | 1389 ms | 20.39 | 49.1 | |
| 1 user, 32768 in cold | 6547 ms | 20.41 | 49.0 | |

Before (commit 942454e4fe6, eager prefill): 128/128 TTFT 99.4 ms, 18.62 ms/token; 16x128 TTFT 1286 ms, 461.7 tok/s.

128/128 at 1 user against its floors: decode floor at ~256 context 12.42 ms -> 0.668 of floor; TTFT floor = weight read
for a 128-token chunk (12.4 ms > FPU 5 ms) + one decode step 12.4 ms = 24.8 ms -> 0.37 of floor.
**Tier (tt-inference-server convention): COMPLETE.** Ceiling step = 11.92 B parameters x 2 B / (2 chips x 560 GB/s)
= 21.3 ms: decode ceiling 47.0 tok/s, TTFT ceiling 42.6 ms. Decode 53.8 tok/s = 114% of ceiling (COMPLETE bar >= 50%);
TTFT 66.3 ms = 1.56x ceiling (COMPLETE bar <= 2x). The next tier has no published bar in this convention; TTFT is the
weaker of the two (0.37 of its floor).

Served decode ms/token at 1 user (18.6-20.0) equals the generator's traced step: async decode leaves no host gap.

### 4. Accuracy on the served path vs fp32 (KL nats, top-1)
Generator, teacher-forced decode through the traced step (gpqa golden, 869 tokens, before the exact embedding scale):
KL mean 0.0215, p95 0.0452, top-1 0.977; positions 0-128: KL 0.126 top-1 0.875; 128-512: 0.0064 / 0.995;
512-2048: 0.0004 / 0.994; model-written tokens: KL 0.0006, top-1 0.9957.
Adapter (served code path), prefill 600 in two chunks then 64 teacher-forced decode steps: KL mean 0.0002, p95 0.0011,
top-1 0.984; prefill last row KL 0.0020. Chunked prefill at unaligned starts after decode capture is bit-identical to
the same row prefilled at once. Full served-path table (short positions on 4 texts, long positions 32767-33022):
`tests/test_served_accuracy.py` (adapter as the plugin calls it, tracker on, prefill in 2048-token chunks, teacher-forced
traced decode; commit 74b3c32d188):

| text / positions | KL mean | KL p95 | top-1 | model-written tokens: KL mean / p95 / top-1 |
|---|---|---|---|---|
| gpqa 15-868 | 0.0395 | 0.0596 | 0.973 | 0.0011 / 0.0045 / 0.9957 |
| gpqa 0-128 (system + question) | 0.275 | 0.920 | 0.832 | |
| code 15-849 | 0.0142 | 0.0449 | 0.971 | 0.0043 / 0.0249 / 0.9850 |
| agentic 15-316 | 0.1249 | 0.3609 | 0.924 | 0.0017 / 0.0004 / 0.9767 (43 tokens) |
| math 15-883 | 0.0037 | 0.0110 | 0.987 | 0.0008 / 0.0037 / 0.9962 |
| long32k 32767-33022 (after a 32768 prefill) | 0.0074 | 0.0387 | 0.965 | (all model-written) |

Reading: model-written tokens (what the evals generate) are within the bound of ports with uncompressed weights (KL
p95 0.01-0.03); prompt tokens at the start of a text are not (p95 up to 1.1). The prefill study (doc/PREFILL.md)
reproduced the same error on CPU with fp32 activations and emulated bfp8 weights (KL 0.264 / p95 1.13 vs TT 0.247 /
0.88 on selfref text): it is the bfp8 weight quantization, not the TT path; bf16 weights halve it. bf16 weights fit
(12 GB/chip) but nearly double the decode floor (weights 5.8 -> 10.9 GB/chip): bfp8 is an accuracy-for-speed choice,
recorded here; a bf16-weight TT measurement for the delta is pending (decode kernels take wdtype).

### 5. Evals (served, against the card, 95% intervals)
Setup vs card and every known difference: `evals/README.md` (thinking on, t=1.0 top_p 0.95 top_k 64, 0-shot CoT,
"Answer: X", choices shuffled, max_tokens 32768, 16 concurrent). Served default (fast) build, async decode, device sampling.

| eval | commit | score | 95% CI | card | wall | tokens | notes |
|---|---|---|---|---|---|---|---|
| GPQA-10 (short) | 942454e4fe6 | 80.0% (8/10) | [49.0, 94.3] | 78.8 | 620 s | | no cap hits, replies clean |
| GPQA-198 (Diamond) | 9be19eb4e36 | 69.7% (138/198) | [63.0, 75.7] | 78.8 | 4969 s (1.38 h) | 2.56 M out; median 11.7K, p90 21.7K per reply | 6 replies hit the 32768 cap without an answer (1 degenerate "re-re-re" loop, 5 unfinished reasoning); by domain: physics 89.5% (77/86), chemistry 52.7% (49/93), biology 63.2% (12/19) |

GPQA-198 is below the card outside its interval. Triage (accuracy skill: failures + controls, TT vs fp32 teacher-forced
on the served replies; `reference/replay_ref.py` + `SA_REPLAY` in `tests/test_served_accuracy.py`, adapter path,
256-row windows):

| reply | outcome | window (positions) | KL mean / p95 | top-1 | P(forced token) fp32 / TT |
|---|---|---|---|---|---|
| rec5rje (chemistry) | cap, "re-re-re" loop | loop onset 11360-11615 | 0.0008 / 0.0045 | 0.992 | 0.935 / 0.936 (last 64: 0.998 / 0.999) |
| recihe (chemistry) | wrong | reply end 5042-5297 | 0.0012 / 0.0068 | 0.992 | 0.906 / 0.907 |
| rechtU (chemistry) | wrong | end 6518-6773 | 0.0026 / 0.0128 | 0.984 | 0.865 / 0.867 |
| rec1oj (chemistry) | wrong | end 6932-7187 | 0.0007 / 0.0041 | 1.000 | 0.929 / 0.929 |
| recxsX (chemistry) | correct (control) | end 3065-3320 | 0.0012 / 0.0067 | 0.996 | 0.882 / 0.884 |
| recWzU (chemistry) | correct (control) | end 3215-3470 | 0.0002 / 0.0009 | 1.000 | 0.976 / 0.976 |

TT follows fp32 on the failures as closely as on the controls, and fp32 continues the degenerate loop with the same
probability: the failures are the model's own (sampled at T=1), not the serving path. The gap to the card lies in
the setup (prompt and choice order, 32768-token cap: counting all 6 capped replies as correct would give 72.7%, one
sample per question; Google's harness is not published). Served speed during the eval: ~590 tok/s total at 16 running requests (server log), i.e. ~37 tok/s per user
at contexts of ~5-20K.

## Served checks per commit
| commit | API parameter tests (tt-inference-server 560d03fc) | determinism probe | notes |
|---|---|---|---|
| 942454e4fe6 | 22/22 passed | default (fast SDPA split): concurrent-twice FAIL (first diff at token 26-367), batched==solo FAIL; session reuse == cold PASS, 32K continuation == cold PASS | the two failures are the SDPA decode reduction order changing with the bucket size (see choices); with GEMMA4_BATCH_INVARIANT=1 all 4 checks PASS (10 users) |
| 881559ddbca | 22/22 passed (`serving/api_results/881559ddbca_*`) | not rerun | traced short-chunk prefill + 1D matmuls |
| 5c11d74a3fd / f11ba819c66 | 22/22 passed (`serving/api_results/f11ba819c66_*`) | not rerun | fix of a served crash found by the tau2 pilot: "device buffer still alive before trace replay" (an eager prefill row's output slab held on device while the next row of the same batch replayed a prefill trace; traceback via TT_METAL_TRACE_ALLOC_TRACEBACKS=1 at prefill.py, eager branch). Eager rows now return host output when traces exist; `tests/test_adapter.py` section 4b (eager 1500-token row + traced 200-token row in one call == solo, KL 0.0). f11ba819c66 changes only the eval harness |

Share of decode steps sampled on the host: device sampling covers temperature/top-k <= 64/top-p/seed. During the API
test suite 5946 of 9971 steps were host-sampled (logprobs, penalties, min_tokens requests); during the speed benchmark
(greedy, no min_tokens) 0; during GPQA-198 0 of 171857. The adapter prints `host_sampled_steps` / `total_steps` every 60 s and at exit.

## Choices and why
- Decode: each layer is two fused programs (P1, P4) plus stock ops for KV update, SDPA decode and concat-heads; the LM
  head, embedding and top-64 candidate selection are fused programs; the final 64-of-2048 merge + sampling are stock.
  Stock ops kept (reason): paged_update_cache, paged SDPA decode, nlp_concat_heads_decode (paged KV + sliding window
  + GQA attention in a custom kernel not yet built; ~70 µs/layer of the gap), topk/sampling merge (171 µs; fusing into
  the LM writer is next on the sampler side).
  Stock SDPA decode measured (ablation, `DM_ABLATE` in tt/decode.py): removing it saves 2.3 ms of 19.4 at b1/4K and
  17.4 ms of 38.7 at b16/32K (global layers 71 µs/layer at b1/4K vs a ~4 µs floor, 1.54 ms at b16/32K vs 1.11;
  sliding 46 µs/layer at b1, 124 µs at b16/32K vs 70); removing concat-heads saves ~0, KV update 0.6 ms. Its knobs
  (cores per head 1/2/4/16, k chunk 64-512, kernel-config ring size) gave no gain anywhere (grid in
  `logs/sdpa_grid.sh`, all within +-3%; ring32/kcg512/cg32 do not fit L1). The remaining time is the op's own fixed
  cost per call, so only a fused attention kernel closes it: est. -1.4 ms at b1 (~7%), -3.7 ms at b16/32K (~10%), ~8-10 h.
- Prefill: stock ttnn ops (minimal_matmul, chunked SDPA, rms_norm, all_reduce); fusing has not started.
- Embedding scale: exact sqrt(3840) = 61.9677 in decode and prefill (the fp32 reference's value); HF's bf16 checkpoint
  rounds it to 62.0 (up to ~1e-3 KL difference).
- Prefill programs do not depend on positions or block ids (device start tensors for slices and chunked SDPA, masks
  per chunk, host output); the adapter compiles every prefill program and every decode bucket before capturing decode
  traces (plugin two-phase warmup). Why: with TT_METAL_TRACE_ALLOC_TRACKING=1 (kept on) the first served request
  failed: prefill compiled new programs per chunk offset after decode capture, whose binaries a decode replay could
  overwrite.
- Decode buckets 1, 2, 4, 8, 16 share one set of L1 buffers (q/k/v/attn: same per-core size for every bucket; one
  bucket runs at a time); re-owning them between captures is done in `corruptible_allocation_scope` and checked to
  land at the same addresses. Why: L1 allocation is lockstep over cores and prefill's static circular buffers need
  ~1.1 MB of the 1.5 MB, so five sets of persistent decode L1 would not leave prefill room.
- Batch invariance: off by default (GEMMA4_BATCH_INVARIANT=0). Stock SDPA decode gives a user min(100, 16·B·kv)/B
  cores, so its key split changes with the bucket size; fixing it (sliding 1, global 6 cores per user-head) makes
  served output independent of the batch (probe all PASS) and costs 6% at b1/4K (19.40 -> 20.65 ms), 13% at b1/32K
  (20.21 -> 22.77 ms), 0 at b16. Open decision for a person; a fused attention kernel would give both.
- vLLM KV groups: vLLM 0.32 splits the 40 sliding layers into 5 groups by stride (group i = layers[i::5]); the
  adapter's `kv_cache.vllm_layer_groups` follows it (caught by the plugin's tensor_idx check).
- KV pool: GEMMA4_KV_GB=12 per chip -> 3590 blocks of 64 (sliding 4 kv heads x 256 / global 1 x 512 per chip, bfp8);
  served max_model_len 65536.
- Max batch 16 (run spec upper bound): fits at 4K and 32K; at 262K one user's KV is 2.4 GB/chip so the pool holds ~5
  users at full length.

## Known limits
- Denied actions (recorded, not retried): `TT_VISIBLE_DEVICES=0,1 tt-smi -r` after stopping the eval server g11 with SIGTERM (2026-12-18 ~12:00Z); the next device job opened the chips without it.
- Text only: multimodal inputs are rejected.
- Penalties and logprobs are sampled on the host (vLLM path), slower per step.
- Max context served: 65536 (pool clamp of the plugin: max_num_blocks_per_req = min(max_model_len/64, num_blocks)).

## Not done yet (estimates, agent-hours)
- Prefill fusion / speed (TTFT tier, FPU 0.20): 6-10 h. Decode: fused attention (KV update + SDPA + concat) ~3-4 h,
  P1/P4 to floor ~2-3 h, sampler fusion ~1.5 h. 262K decode timing ~0.5 h. Long evals GPQA-198 (~2-3 h device) and
  tau2 (~5-10 h device).

## Changes outside the model folder
None (`git diff 705a5d04518 HEAD -- . ':!models/autoports/google_gemma_4_12b_it'` is empty; 705a5d04518 is the run
setup's own commit).

## Versions
tt-metal bringup-base 4a2feaa9efa + this branch; vllm-tt-plugin de09c17; vLLM 0.32.0; board firmware 19.8.1.0;
tt-inference-server test suite 560d03fc50f8.

## Hours and cost
`python3 bringup/run_cost.py` (latest: $91 API-equivalent over 10.0 h wall at 11:45Z; per item: before first status line $58 / 3.2 h, served checkpoint $15 / 2.7 h, decode attention study $19 / 4.1 h). Per attempt
(estimated vs actual): see the log below.

| attempt | est h | actual h | result |
|---|---|---|---|
| fused decode layer v1 (P1+P4) | 4 | ~1.5 | kept (pcc 0.9999) |
| LM head + exact top-64 in the writer | 2 | ~0.7 | kept (36 ms topk -> 171 µs merge) |
| prefill/decode L1 coexistence (release/restore, then shared bucket L1) | 0.5 | ~0.8 | shared-L1 kept |
| trace-safe prefill + two-phase warmup | 0.5 | ~0.6 | kept (tracker on, served) |
