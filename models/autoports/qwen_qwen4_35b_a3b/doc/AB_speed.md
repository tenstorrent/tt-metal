# AB speed: B=1 decode latency (speed agent, worktree wt/speed)

Goal: traced B=1 decode step toward DRAM util 0.4 at 32K (~4.9 ms/step; A release 6.034 ms at 4K, 6.476 at 32K),
B=8/32 not slower. Gains count only as traced 40 layers + head step times (single-layer marks overstated ~8x once).

## 1. rpb 4 at B <= 8 (32 matvec readers per chip instead of 24)
Switch (be0621b3464, opt-in): QMK_RPB=4 sets the builder's default rpb (decode stack builders), moves the AR lanes to
(6,8);(6,9), the weight cache probe captures GR at B 1 / 8 only (B 16 needs 32 glue cores, rpb 4 leaves 29), and the
decode stack refuses a cache built at another rpb, B > 8, or QMK_MV_OUT_ALIGN off (needed at rpb 4: fa830f81800).
rpb 4 cache: /home/ubuntu/bringup/cache/qwen4_weights_v1_rpb4 (`weight_cache build --rpb 4 --variants 1,8`).
Prediction: -7.4 us/layer in-program at B=1 -> ~-0.3 ms/step [marks]; traced may be several times smaller.
Fixes found on the way (no effect at rpb 3): the cache's expert capture put its top-k core at (3,0), inside the rpb 4
reader rectangles (f18221cfe13); layer 1's PLE program needs 32 + 4 free cores, rpb 4 leaves 27: at rpb 4 it takes 16
glue workers (unused by the default sfpu glue) (866b4a2fcd4). rpb 4 cache build: 221 s, 41 x ~0.93 GB.

rpb 3 baselines, same session (rpb4_traced, snapshot f18221cfe13, 12-07 11:55-12:12Z, o1_refresh flags; logs
/home/ubuntu/bringup/speed/rpb4_traced/): B=1 4K 6039 / 6045 us/step, B=1 32000 6481, B=8 4K (distinct) 12367; all
PASS (pcc 0.964-0.966). A's o1_final: 6034 / 6476 / 12362.

Status: PARKED (lead, 12-07 ~13:50Z), traced rpb 4 number NOT measured. Why: board time is the bottleneck, and the
1-user speed now comes from decode buckets (B=1 gets its own stack). Served releases run one weight copy per server, so
rpb 4 would only apply to servers with max_num_seqs <= 8. The CI release runs max_num_seqs 16/32, so it would use rpb 3.
Known: the switch builds; the rpb 4 cache is built (/home/ubuntu/bringup/cache/qwen4_weights_v1_rpb4, 38 GB, built at
f18221cfe13 code); the stack runs past the cache / GR / AR checks up to the PLE program, which 866b4a2fcd4 fixes (not
yet run on device). To resume: `tools/rpb_traced.sh <out> "rpb4:1:4096 rpb3:1:4096 rpb4:8:4096 rpb4:1:32000"` (~20 min of
board), then tie gates at B 1/8 with QMK_MV_OUT_ALIGN=1. Gain bound [marks]: -7.4 us/layer in-program, ~-0.3 ms/step;
traced may be several times smaller. Matvec fix 1b (i) depends on the same per-server rpb and is parked with it.
Hours: est 1.5 agent-h to the traced number; actual ~1.2 agent-h (two device-placement fixes), ~21 min of board (rpb 3
baselines only), ~2.5 h waiting for the lock.

## 2. Served prefill vs the chunked-prefill budget (--max-num-batched-tokens)
Tool: tools/prefill_budget.{py,sh}. Jobs pfb_8192 (+ served_check), pfb_2048, pfb_4096; max_num_seqs 16, max_model_len
172032; est ~45 min of board in total.

Result (B=16, 172K, median TTFT; logs /home/ubuntu/bringup/serve_logs/pfb_*):

| budget | 128 | 4K | 32K | 128K | decode stall during a 32K prefill (4 users) |
|---|---|---|---|---|---|
| 2048 | 0.478 s | 1.625 s | 11.7 s | 76.8 s | max gap 1.61 s, 12 tokens in 11.9 s |
| 8192 | 0.477 s | 1.278 s | 5.59 s | 35.0 s | max gap 2.58 s, 6 tokens in 5.6 s; served_check ALL PASS |

There is a fixed ~0.45 s per prefill call. Recommended budget: 8192 (accepted for CI). pfb_4096 was dropped.

## 3. Short-prompt TTFT (CI 128/128: 481 ms; target <= 340 ms at 150 tokens, TPOT unchanged)
CI sends 128 random tokens through the chat template (+22 tokens), so a request is ~150 tokens, in prefill bucket Sp 512.
Tool: tools/ttft_short.sh (served, 128 and 150 tokens x10, QWEN4_PREFILL_PROFILE marks). Offline split:
tools/pf_short_prof.sh.

Breakdown (B=16 server, profiled, ms, at 128 / 150 tokens):
- prefill call: 472 / 517
  - GDN x29: 201 / 230
  - PLE + GDN: 16 / 18
  - QSA x10: 110 / 123
  - logits: 14
  - restore_l1: 110 / 113
  - park + write_gdn_state + admit + checks: ~17
- host outside the call: ~13
- client TTFT: 485 / 531

restore_l1 split (QWEN4_RESTORE_PROF, rprof), ~86 ms in total:
- rebind_cbs ~72 ms (42 programs' CB descriptors rebuilt)
- swap_refs ~9 ms
- place ~4 ms
- zeros 0.6 ms (so QWEN4_RESTORE_NOZERO is worthless)

The lever counts only if the restore is hidden or shrunk, because CI TPOT includes the first decode step.

Levers:

| lever | measured | status |
|---|---|---|
| bk1 (B=1 bucket stack) | restore 78 ms; TTFT 464 / 504 | reference |
| moe_overlap (ovl) | TTFT 491 / 500 | no gain |
| moe_dev_plan | one sample 427 ms at 128 tokens; dplan2 pending | open |
| traced prefill (lever 3) | A's probe: eager vs traced pre-route 2.01 vs 1.72 ms at Sp 512, i.e. at most 15% of device time | dropped |
| 256 bucket (QWEN4_PF_BUCKET_LIST, 7c1d53e8faa) | estimated −20..30 ms at 150 tokens; warm-up +2-3 s | rel_b256 queued |
| QSA dense short path (pos0 0, S <= 2048: SDPA is_causal on q/k/v, no mask/select/gathers) | bound from pf_short_prof | open |
| QWEN4_RESTORE_LAZY_CB=1 (fa972949ebc) | predicted −70 ms (rebind_cbs moves to the next untraced launch, which traced decode never does) | rel_lazy queued with served_check |

Release config (lead, from 2026-12-07 ~19Z):
- 8 seats, buckets auto, ASYNC_READ, prefix caching
- max_model_len 262144 (no dram entry for 524288 yet), pool 563200
- QSA_PF_KV_LATE=1 + QSA_PF_SDPA_PRESCALE=1 (cherry-picked here from long1m)

Jobs: rel_base, rel_prof, rel_b256, rel_dplan, rel_lazy (chain scripts in the speed agent's scratchpad; logs in
/home/ubuntu/bringup/serve_logs/ttft128_rel_*).

### Results on the release config (2026-12-07 evening)

Base TTFT:
- rel_base (p06t04, 8 seats, 262K, KV_LATE + PRESCALE): 128 / 150 / 699 tokens 0.466 / 0.484 / 0.494 s; lone 150-token request after a 4-user wave 0.47-0.49 s.
- p5_rel512_base (p05t02, CI stack vllm 0.33 + plugin 1c0ef11, 512K): 0.489 / 0.521 / 0.538 s; after a wave 0.48-0.50 s.
  Different host and firmware, so only same-host A/Bs are compared.

Bucket switch: the B=4 -> 1 switch (park 6 + restore ~80 ms) lands on the lone user's first decode step (first token gap ~98 ms), not in TTFT.

The fit tests' ~1.2 s short TTFT (bk_ci_512k8 35 tokens, fit8p 699, long1m 817) comes from QWEN4_DRAM_PEAK=1:
- that switch starts a measurement thread that polls the allocator every 0.5 ms with the switch interval at 1e-4;
- the host-bound prefill call becomes 1160-1200 ms (vs 470 ms without it). Traced decode is unaffected.

L1 floor (lowest parked address):
- 1180352 on one stack, 1370688 on the other;
- prefill CB room ~1.03 / ~1.22 MB above the L1 base, vs B's 1033216 at W=8.

Offline stage split (pf_short_prof, 150 tokens, Sp 512): plain 0.33-0.39 s; profiled 0.491 s.
- MoE ~156 ms: experts 67, items 28, tables 19, route 19, combine 16.
- GR ~114 ms: head 40, mid 23, tail 24, w_down 19, w_up 8.
- GDN core ~73 ms.
- QSA 68 ms.
- inject 30 ms.
- ccl 17 ms.

GR / inject per-call costs are flat from Sp 128 to Sp 512. Cause: the per-call Python ProgramDescriptor build of each custom op (host-bound). Hence QWEN4_PF_DESC_CACHE (54c6983aa62).
