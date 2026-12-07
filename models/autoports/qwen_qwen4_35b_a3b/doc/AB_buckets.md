# Decode batch buckets (agent "buckets", branch qwen4-ab)

Goal: one server that serves its full batch and gives one or a few active users near-B=1 decode speed. Before: every
served step replays the max_num_seqs trace (one user: 153 tok/s on a B=1 server, 84.8 on B=8, 74.1 on B=16, 47.4 on
B=32).

## What was built (`QWEN4_DECODE_BUCKETS`; served default `auto` = 1, 2, 4, 8, 16 below max_num_seqs; `none` = before)
- `QWEN4_DECODE_BUCKETS="1"` (comma list of sizes below max_num_seqs): `Qwen4Generator` builds one `DecodeStack` per
  bucket over the one `DeviceState` (SERVING.md 11 design). Shared: DeviceState (KV pool, GDN rows, QSA tails, decode
  rows), PleTable (`DecodeStack(ple_table=)`), prefill, and every weight of the same layout (`WC.share_uploads`).
- `QWEN4_BUCKET_XL=1` (default): stacks of B <= 8 are built with `QMK_GR_XL=1` (x_local GR W_down at every RB), the
  form the B=8 stack uses: they load the same ng16x weights (no second copy of the GR weights) and run the same W_down
  arithmetic. MK_DESIGN: XL alone at B=1 is speed-neutral (layer 122.9 vs 123.0 us) and gate-PASS.
- Only one stack is resident in L1; the others are parked (`park_l1` / `restore_l1`: same addresses, so traces and
  runtime args stay valid). Build: max stack, park, each smaller stack built and parked, max restored. Capture: each
  bucket in turn (smaller first), the max last (stays resident). L1 base for the prefill leak check is per resident
  stack. An assert checks that no L1 tensor belongs to two stacks.
- PLE ring (per-stack DRAM, layout depends on B) as a logical ring [9, max, 8192]: rows below the resident stack's B on
  the device, the rest on the host (`ring_host`; those slots are idle, so their rows are frozen exactly like idle
  device rows). Switch: read the logical ring and the step counter, park old, restore new, copy the step counter,
  write the rows. Admission into a slot past the resident stack (`_admit`) lands in the host rows.
- Row invariance (`QWEN4_BUCKET_INVARIANT=1`, default): every bucket stack computes each row bit-identically to the max
  stack, so batched == solo holds across buckets and a switch never changes tokens. bk_t3 found B=4 already bitwise
  equal to B=8 (AR schedule mcast vs rs, QSA cores 23 vs 59, tile rows: all row-invariant) but B=1 / B=2 not: (1) MoE
  experts dealt to reader groups by id (`QMK_XP_IDDEAL`) is on only for B > 1; (2) the GR / PLE glue at RB < 4 sums a
  row's lane groups by folding (gr_fold / plg_fold) where RB >= 4 sums each row in one lane group plane by plane. The
  B < 4 stacks are built with `QMK_XP_IDDEAL=1`, `QMK_GLUE_RB_MIN=4`, `QMK_TINY_MIN=4` (glue rows and tiny tile rows at
  least 4; tile rows must be >= glue rows). GDN split (4 at B=1) is row-invariant and stays.
- Host RAM: each Matvec stage kept its quantized host weights (`wq`, zero placeholders under the weight cache) and its
  setup input (LM head fp32 slices): ~11.6 GB per stack; served max 32 with 6 stacks was OOM-killed (p05t02 has ~76 GB
  free). `_free_host_copies()` drops them after each stack build (+ malloc_trim): B=8 + buckets 1, 2: 51.2 -> 13.6 GB.
- Switch policy: up at once; down after `QWEN4_BUCKET_HYST` (default 32) consecutive steps that fit a smaller bucket
  (meanwhile the resident stack runs, rows past the plugin's bucket idle). A down switch at a steady (no reload) step
  feeds the new stack's input stream from the device rows' sampled tokens. Up switch on admission rides on the
  prefill's own park / restore (`QWEN4_BUCKET_PREFILL_UP=1`, default): the larger stack is restored after the prefill.
  The down switch rides on it too (`QWEN4_BUCKET_PREFILL_DOWN=1`, default): a lone request runs B=1 from its first
  decode step (with only the hysteresis, served speed_b1 spent its first 32 steps on the B=8 stack: 142.6 tok/s).
- `generator_vllm`: declares `tt_supported_decode_batch_sizes = gen.buckets` once every trace is captured.
- tests/test_buckets.py: fixed bucket per bucket vs max; down switch with slot_remap and hysteresis at a steady step;
  up switch with a slot admitted while the small stack is resident; up switch riding on a real prefill; speed.
- tools/served_check.py `--extra-conc` (more concurrency levels in the speed check).

## Gates and measurements
Host p05t02 (QB2, firmware 19.11), the agentic-models pin tree (plugin f6fe76b, vLLM 0.32, state in model) with this
model folder; logs under p05t02:~/bringup-qwen4-ab-pins/{devlogs,serve_logs}.

Bucket switch test (tests/test_buckets.py, B=8 generator, 40 greedy steps, logits compared every step):
| run (UTC) | build | result |
|---|---|---|
| bk_t3 13:17 (72269f13520) | plain stacks | B=4 bitwise = B=8; B=2 tokens = but down_b2 near-tie FAIL (0.14 / 0.06); B=1 FAIL step 17 (gap 0.57 / 2.83) |
| bk_t4 13:27 | + IDDEAL, GDN split 1 | B=1 near-tie PASS at step 22, B=2 unchanged FAIL |
| bk_t5 13:32 (14188f120c8) | + glue RB >= 4, tiny tiles >= 4 | ALL PASS: B=1 / 2 / 4 logits bitwise = B=8 (40 / 40 steps), every down / up case identical |
| bk_t6 13:40 | same, GDN split default | ALL PASS bitwise; B=1 6.55 ms |
| bk_t16b 15:05 (e9d69d52b15) | B=16 generator, buckets 1, 8 | ALL PASS (tokens identical; B=1 / 8 logits bitwise to each other, not to B=16: pcc 0.82) |

Traced step with one active user (ms; bk_t3 / bk_abl / bk_t6): B=1 plain 5.84; + IDDEAL 6.06; + RB 4 glue and 4-row
tiles only 6.33; both (bitwise) 6.55. B=2 7.28, B=4 8.02, B=8 9.97, B=16 11.68. Switch 70-106 ms (park 4-8 ms,
restore 62-77 ms). Per extra stack: build ~25 s, capture 0.3-0.6 s, DRAM +17 MB per chip (+0.76 GB for the first B <= 8
stack under a B 16 / 32 generator: the ng16x GR weights), trace 3.1 / 6.1 / 9.0 / 12.8 / 17.5 MB (B 1 / 2 / 4 / 8 / 16),
L1 resident 31.5 / 32.4 / 35.1 / 43.2 / 49.7 MB.

Served (tools/served_check.py via serve_run.sh, QWEN4_DECODE_BUCKETS=auto, default hysteresis):
| run (UTC) | max_num_seqs, buckets | checks | 1 user tok/s, TTFT | 8 users per user / total, TTFT | 16 users |
|---|---|---|---|---|---|
| bk_b8 13:57 (2949861ba96) | 8: 1, 2, 4, 8 | ALL PASS | 142.6, 0.47 s | 78.8 / 318, 3.19 s | |
| bk_b16 15:13 (e9d69d52b15) | 16: 1, 2, 4, 8, 16 | ALL PASS | 134.6, 0.45 s | 79.6 / 323, 3.14 s | 67.9 / 412, 6.18 s |
| bk_cross16 15:46 (ffcd8b4f8bf) | 16, strict cross check | cross repeat-equal FAIL (9 / 12 differ), rest PASS | 134.2, 0.47 s | 78.2 / 313, 3.28 s | 67.0 / 402, 6.39 s |
| bk_ar16 leg 1 15:54 (3c23ceb4ff7), ASYNC_READ=0 | 16 | near-tie gate FAIL (8 equal, 0 accepted, 4 rejected; device strict 10 / 12 differ), rest PASS | 135.0, 0.47 s | 78.8 / 314, 3.28 s | 67.4 / 409, 6.22 s |
| bk_ar16 leg 2 15:59, ASYNC_READ=1 | 16 | near-tie gate FAIL (7 equal, 0 accepted, 5 rejected; device strict 11 / 12 differ), rest PASS | 151.3, 0.45 s | 84.0 / 325, 3.26 s | 71.6 / 427, 6.02 s |
| bk_default16 16:08 (qwen4-ab d07c6f9ea82 + series ed97886e3c9), CI default: buckets none, ASYNC_READ=1 | 16: one bucket | ALL PASS (cross repeats 12 / 12 equal on one stack) | 74.7, 0.43 s | 66.4 / 304, 2.89 s | 71.6 / 433, 5.89 s |
| bk_flip8 16:13 (e2fff8648ea, adapter defaults: buckets auto at max 8, async read) | 8: 1, 2, 4, 8 | ALL PASS (served_check before cross at max 8) | 151.4, 0.46 s | 84.0 / 336, 3.06 s | |
| bk_agentic8 16:23 (461d26f04ec): max 8, max_model_len 262144, prefix caching on, QWEN4_DRAM_PEAK=1, pool 573440 | 8: 1, 2, 4, 8 | ALL PASS (cross 4 -> 8: 8 / 8 equal); 4 users 111.7 / 157, TTFT 4.25 s | 148.1, 1.18 s | 83.6 / 187, 7.90 s | |
| bk_agentic8c 16:42 (7d8b9555870 without the QMK_GR_NG test commit): same config, pool 587776 (QSA cap) | 8: 1, 2, 4, 8 | ALL PASS (cross 8 / 8 equal); 4 users 111.6 / 156, TTFT 4.28 s | 148.3, 1.15 s | 83.5 / 181, 8.28 s | |
| bk_final leg 1 17:11 (558e941669f: buckets auto up to 16, plain B 1 / 2, async read; pins tree) | 16: 1, 2, 4, 8, 16 | ALL PASS; KNOWN-LIMIT: batched_equals_solo (5 / 6 differ, plain B 1), cross strict 9 / 12 differ, near-tie 7 equal; batched_equals_batched_reordered PASS | 169.3, 0.45 s | 84.0 / 325, 3.26 s | 71.5 / 413, 6.34 s |
| bk_final leg 2 (same commit): agentic 8 seats, 262144, prefix caching, pool 587776 | 8: 1, 2, 4, 8 | ALL PASS; KNOWN-LIMIT batched_equals_solo (5 / 6); cross 4 -> 8 8 / 8 equal; 4 users 111.6 / 157, 4.24 s | 165.4, 1.17 s | 83.5 / 183, 8.16 s | |

DRAM at the 8-seat agentic config (bk_agentic8): pool 573440 tokens (sized from 16@262144 less the align blocks and the
buckets' 0.06 GB), peak 32.054 of 33.949 GB per chip, lowest largest-free 1.806 GB -> tools/dram_measured.json
"8@262144" (layout variant "" = default; record notes buckets 1 / 2 / 4 / 8, prefix caching, async read). From it the
next 8@262144 server would size 687104 tokens, but bk_agentic8b (16:37) refused to start: the generator's QSA
batch-sum check, B=4 on 23 QSA cores admits ~622080 tokens in flight. The adapter now caps the pool at the B 2-7
stacks' limit (gen_core.qsa_pool_cap, less vLLM's extra state blocks): 587776 at 8@262144. bk_agentic8c at that pool:
ALL PASS, peak 32.210 of 33.949 GB (lowest largest-free 1.650 GB): at 8@262144 the pool is QSA-bound, not DRAM-bound.

Host gap (step b): the served step log (QWEN4_STEP_LOG) at max 16, 1 user: submit N+1 -> read N 6.53 ms, read N -> submit
N+2 0.58-0.88 ms. The blocking read of step N queued behind trace N+1 on CQ0, so the device idled through the read and
the plugin's host work. QWEN4_DECODE_ASYNC_READ=1 (efc8b6f8dee default on) queues a non-blocking read right behind
step N: 1 user 135.0 -> 151.3 tok/s (6.61 ms per token, about the B 1 device step), 8 and 16 users +5-7 %.

Near-tie gate misses: rejected first-difference gaps (nat, run 1 / run 2) 0.32 / 0.36, 0.32 / 0.63, 0.21 / 0.29,
0.33 / 0.30 (leg 1); 0.21 / 0.50, 0.02 / 0.83, 0.03 / 0.34, 2.24 / 0.65, 0.05 / 0.76 (leg 2). The B 8 vs B 16 top-1
flips in the teacher-forced accuracy runs have max(gap B 8, gap B 16) median 0.13-0.18, p90 0.39-0.45, max 0.88, and
only 21-38 % are < 0.1 nat: the gate cannot pass while B 16 is not bitwise to B <= 8 (the 2.24 is past even that
range: state built on different stacks before the difference).
Before buckets (pins, max 8): batched_equals_solo / solo_repeat FAIL with plain B=1 buckets; 1 user 84.8 tok/s on B=8.

Accuracy of the B 16 stack (RB 16, ng32x, arena; not bitwise to B <= 8) vs the B <= 8 stacks, against fp32
(tests/test_generator_accuracy.py, teacher-forced, cases reasoning / agentic / long; reference/accuracy/score.py;
bk_acc8 15:32 and bk_acc16 15:38 at e9d69d52b15+1fb83d88331, p05t02 19.11; outputs p06t04:~/bringup/ref/accuracy_tt_bk):
| case (n) | B 8: KL mean / p95 / top-1 | B 16: KL mean / p95 / top-1 | paired: top-1 only-B8 / only-B16 (z) | KL(B16)-KL(B8) (se) |
|---|---|---|---|---|
| reasoning 0-4K (2324) | 0.00735 / 0.0326 / 97.72 % | 0.00771 / 0.0319 / 97.12 % | 30 / 16 (+2.06) | +0.00037 (0.00051) |
| agentic 0-4K (570) | 0.01678 / 0.0620 / 95.61 % | 0.02042 / 0.0546 / 94.74 % | 11 / 6 (+1.21) | +0.00364 (0.00353) |
| long 32K-64K, prefill-built (300) | 0.01478 / 0.0467 / 92.67 % | 0.01434 / 0.0508 / 96.33 % | 2 / 13 (-2.84) | -0.00044 (0.00081) |
Equal within noise: KL differences are below 1.1 se in every case, the top-1 discordances go opposite ways (pooled 43 /
35, z +0.9). Not a defect of the B 16 stack. The long bucket stays under the long rule at both B (the known prefill-built
long defect, REPORT.md / PRECISION.md); buckets do not change it.

Plain B 1 / B 2 (bk_plain 16:55, B 8 generator, one active row, ms/step invariant -> plain): B 1 6.68 -> 5.98, B 2
7.42 -> 7.03, B 4 / 8 unchanged (IDDEAL is their default). QWEN4_BUCKET_INVARIANT_MIN default 4 (afe43a504d8): B 1 / 2
plain, not bitwise to B >= 4 (plain B 1 vs B 8: first divergence at step 17, gap 0.57 / 2.83, not a near-tie); a
known limit by the same user rule. served_check: batched_equals_solo is KNOWN-LIMIT when the server logs
QWEN4_BUCKET_PLAIN_BELOW > 1; batched_equals_batched_reordered (prompts at once, then reversed: one stack) is the gate.

User decision (2026-12-07, via the coordinator): evals passing is the hard limit; everything else may change for
speed. Buckets auto up to max_num_seqs 16 are the served default (9606d82fdbb); the 8 <-> 16 non-reproducibility below is
a recorded known limit, ruled acceptable (B 16 equals B <= 8 against fp32 within noise; one user 151 vs 75 tok/s); the
near-tie line is KNOWN-LIMIT at max > 8 and still a gate at max <= 8; the RB 16 fix is dropped.

Known limit (cross_bucket, tools/served_check.py): with buckets, a request that crosses the 8 -> 16 switch under load is
not reproducible run to run; the 16-seat server without buckets (one B 16 stack) was. Cause: the B 16 stack is not
bitwise to B <= 8 (GR glue NG 32 at RB 16 vs NG 16 at RB <= 8: a different fold / reduction order; top-1 agreement
97.9 %), and the step at which a request moves to it depends on when the other requests arrive. bk_cross16 15:46
(e9d69d52b15 + ffcd8b4f8bf): 9 / 12 staggered greedy outputs differ between two repeats, all 24 coherent.
served_check reports both lines every run:
- cross_bucket_repeat_equal (device-sampled, strict): KNOWN-LIMIT line, not a pass.
- cross_bucket_repeat_near_tie: the gate. A's near-tie rule, the same established rule A uses for warm vs cold and for
  bucket down-switches: each pair equal, or a top-1 / top-2 gap < 0.1 nat in both runs at the first differing token
  (each run's own logprobs; these waves are host-sampled). Every miss is a FAIL; accepted / rejected counts reported.
Fix: RB 16 row invariance with B <= 8, e.g. the B 16 stack as two RB 8 halves on NG 16 (the HV = 2 path B 32 uses
with RB 16). Estimate 3-5 h (L1 fit of the halves uncertain; 6-10 h if NG 16 does not fit and the folds need a new
order); expected B 16 step +0.5-1.5 ms (11.68 -> ~12.2-13.2 ms, 16-seat total ~ -4 to -11 %), not measured.

## 1M window on the normal server (p05t02, firmware 19.11, tree 9d51fb51e89, pool 1052672, prefix caching on)

Question (lead): can the normal 8- or 16-seat server also serve one 1M user? max_model_len 1048576, pool pinned 1M +
4096, buckets below max_num_seqs, DRAM peak on, adapter defaults otherwise. A = 8 seats {1, 8}; B = 16 seats {1, 16};
C = 16 seats {1, 8, 16} (only if B fits: skipped).

| leg | result | where / how short |
|---|---|---|
| A:bf16 | DRAM OOM | prefill weights load; 33.12 GB per chip in use after the decode stacks; largest pool that would fit est. ~690K |
| B:bf16 | DRAM OOM | bucket builds: the B 1 stack's ng16x GR weights (~0.76 GB) |
| A:bfp8 | DRAM OOM, ~22 MB short | QSA prefill warm-up at the 1M bucket: 838 MB contiguous needed, largest free block 816 MB |
| B:bfp8 | DRAM OOM, ~415 MB short | QSA prefill warm-up: 472 MB needed, 66 MB free (largest block 58 MB); 29.29 GB per chip after load |

Options listed for A:bfp8 (estimated, not run): prefix caching off (~0.27 GB less), or 7 seats. Lead decision: neither
is run; a 22 MB margin on a fragmented heap is not a release config. First ruling: 1M a separate 1-seat profile
(experimental). Then (user: one release run, ideally one server config including the 1M benchmark): a single-config
fit test, A:bfp8 + long1m's QSA_PF_KV_LATE=1 (4e3f9841c36, cherry-picked here as 7f4aabdb8ca; the warm-up transient
~1 GB lower), below. Multi-user rows need normal lengths only (tti sweep to 128K at max concurrency: 8 x 128K = 1M, the
same pool), so the pool cannot shrink below max_model_len + alignment (the adapter requires pool >= max_model_len);
vLLM adds 7 blocks per seat + 1 on top in align mode (57 at 8 seats).

## Hours: estimated vs actual
