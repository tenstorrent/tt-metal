# Task 1619, step 1 on paper: the lazy rescale in a layout that fits L1 (no device job)

Written 03:05 EST 2026-12-09 from the code on origin/ltx-rt b3c81d4fdda5
(`ring_joint_sdpa_program_factory.cpp` 1876-1900, 2586-2664; `compute_streaming.hpp` 949-1641, 2370-2784)
and task 1511's records (branch head 45006ebb8720, `tt-project/t1511/NOTES.md`).

## 1. L1 map of the program (Flash: Sq_chunk_t 8, Sk_chunk_t 16, DHt = vDHt 4; bf16 tile 2,048 B, Float32 tile 4,096 B)

| what | bytes |
| L1 size (MEM_L1_SIZE) | 1,572,864 |
| other L1 buffers of the Flash pipeline start at | 1,494,016 (the top 78,848 B) |
| switch off: the kernel's static buffers end at | 1,452,096 (41,920 B spare) |
| task 1511's Float32 layout ends at | 1,550,400 (off + 98,304; 56,384 B past 1,494,016: the clash of job 285) |
| same with the double Q buffer kept | 1,615,936 |

Static buffers, switch off, in allocation order (tiles x 2,048 B):
cb_q_in 64 (131,072; two Q chunks) | cb_k_in 192 (393,216; three K chunks, latent V shares it) | cb_mask_in (1 + edge + partial
tiles, lightweight mask only) | cb_scale_in 1 | cb_identity_scale_in 1 | cb_col_identity 1 | cb_qk_im 128 (262,144) |
cb_out_im_A 32 (65,536) | cb_out_im_B 32 (65,536) | cb_max_A 8 | cb_max_B 8 | cb_sum_A 8 (16,384) | cb_sum_B 8 (16,384) |
cb_exp_max_diff 8 | cb_out 32 | cb_stats_in 8 | cb_prev_out 32 | cb_stats_out 8 | cb_recip_scratch 1 | cb_sum_out 8 |
cb_sum_in 8 | cb_signal 16 B | cb_kv_pad_derived 64 B. Sum 596 tiles + mask (1,220,608 B + mask) + 80 B.

## 2. The layout that fits: R1, one running slot

| buffer | off | task 1511 | R1 | R1 against off |
| out slots | A + B bf16, 2 x 65,536 | A + B Float32, 2 x 131,072 | one Float32 slot R, 131,072; B is the same buffer (same CB id) | 0 |
| sum slots | A + B bf16, 2 x 16,384 | A + B Float32, 2 x 32,768 | running sum S Float32 32,768 + chunk sum C bf16 16,384 | +16,384 |
| Q buffer | 2 chunks, 131,072 | 1 chunk, 65,536 | 2 chunks, 131,072 | 0 |
| end of static buffers | 1,452,096 | 1,550,400 | 1,468,480 | +16,384 |
| against 1,494,016 | 41,920 spare | 56,384 over | 25,536 spare | |

Freed against task 1511's layout: 81,920 B (needed: at least 56,384 B). It fits with 25,536 B to spare and keeps the
double Q buffer, so finding 5 of the review (reader pacing with one Q buffer) has nothing left to pace.
Fallback R2 (chunk sum in Float32 too): +32,768 B against off, ends 1,484,864, 9,152 B spare.

Why one out slot is enough: an accepted chunk never needed the second slot (it adds P.V onto the running slot in place
with the packer's L1 accumulate). Only a rejected chunk used it (SALAD: new = P.V + old x alpha into the other slot).
R1 rescales the running slot in place instead: R[row] *= alpha, S[row] *= alpha, then the same accumulate as an accept.

Kernel flow with the switch on (per Q chunk; running state {S, max, R}):
- First K chunk (first ring iteration, or K0 restored from staging): today's path, cur = {S, max, R}. P.V fresh into R,
  sums fresh into S, SALAD adds staging x alpha onto both. No speculation (as in task 1511).
- Middle K chunks: prev = {S, maxX, R}, cur = {C, maxY, R}. Phase 1 speculates exp against prev.max; sums go to C.
  Accept (no row max grew past 16 octaves): Phase 2 accumulates P.V onto R, S += C, prev.max stays the reference.
  Reject: Phase 1 again against cur.max when the Q chunk has more than one row group (K is popped only after the
  test), then alpha = exp((prev.max - cur.max) x scale), R and S times alpha in place (32 + 8 tile multiplies), then
  Phase 2 and S += C exactly as an accept; only the two max slots swap. A chunk that may not speculate (provided mask)
  takes the reject path without the retry.
- Last K chunk before staging (out goes to cb_out / cb_sum_out / cb_max_out): today's path; SALAD reads R and S as
  Float32 sources and pops them.
- Last K chunk of the last ring iteration (normalise): today's path with cur.out = cb_prev_out (bf16, 32 tiles, empty
  by then: K0 popped it) when prev.out is R, so SALAD does not read and write one buffer; cur.sum = C.
- Not offered (host refuses, finding 3): attention sink, the head-serial FIFO path, segmented accumulation, the other
  SDPA ops.

## 3. Each choice and its cost in ms a forward (m measured, e estimated)

| choice | bytes against task 1511 | cost, ms a forward | taken |
| R1: one Float32 out slot, rescale in place on reject | -131,072 | 0 e: accept path is task 1511's; a reject costs about one SALAD (same 40 tile ops, no overlap with the V matmul), rejects are 0.16-0.28 % of chunk steps (task 1511's emulation), about 2 ms a forward either way | yes |
| S Float32 + C bf16 sum slots | -16,384 | 0 e (S += C is the 8-tile accumulate task 1511 ran) | yes |
| double Q buffer back | +65,536 | 0 or better (task 1511's rows were taken with the single buffer) | yes |
| R2: chunk sum Float32 | -65,536 net | 0 e | fallback |
| sum slots back to bf16 in task 1511's layout | -32,768 | 0, but still 23,616 B over and bf16 sums lost level before | no |
| K buffer 3 -> 2 chunks | -131,072 | +20 to +50 e: the reader loses its prefetch slot and "wait for K" (54 ms a forward at 10 s) grows; more than the 25 ms the rescale saves at 10 s | no |
| single Q buffer (task 1511) | already in its 1,550,400 | unmeasured alone; it is finding 5 of the review (reader pacing) and it still ends 56,384 B over | no |
| Q chunk 8 -> 4 tiles | about -260,000 | twice the K passes: +100 or more e | no |
| move the pipeline's L1 buffers | 0 | 0, but they belong to other ops; not this kernel's to move | no |

Expected with R1: task 1511's measured gain, 25 ms a forward at 10 s first + last (0.12-0.13 s a clip) and 80 ms a forward at
15 s first + last (0.44 s a clip), with the picture of the Float32 replay (gain about 1.0, pcc min 0.999471).
15 s first + last: 28.5-28.8 s -> about 28.1-28.4 s against the author's 27.77 s; gap left about 0.3-0.6 s.

## 4. Step 1b on paper: the K-wait relay beside it

Bucket (plan of task 1606, lines 125-140): "wait for K" is 54 ms of the 2,224.8 ms forward at 10 s first + last; the rescale
bucket there is 108 ms.
| cut | ms a forward at 10 s | s a 10 s clip (6 forwards) | s a 15 s clip | state |
| lazy rescale | 25 m | 0.12-0.13 m | 0.44 m (80 ms a forward) | first build measured; R1 expected the same |
| K-wait relay, all of the bucket (bound) | 54 | 0.32 | about 0.6 e (bucket scaled 1.9x with the forward) | cannot be reached: the first K chunk of a pass always waits |
| K-wait relay, plan's estimate (row 14) | 17-33 e | 0.1-0.2 e | up to 0.3 e | 2+ days of kernel work |
| both | 42-58 | 0.22-0.33 | 0.74 | |
Line for building the relay: both together over 0.3 s a 10 s clip = 50 ms a forward. The rescale brings 25 m, so the relay
must remove 25 of the 54 ms (46 % of its bucket): the upper half of its estimate. Verdict on paper: not shown to pass; it
is decided by the rescale's measured 10 s row (step 3). Rescale at 25 ms or less: relay not built in this task. The
rescale holds a K chunk until its accept test ends (short: one subtract, one column max, one read), which adds nothing
measurable to the wait.

## 5. The open bucket pair (ab-check)

| stage | profile bucket (task 1501, with marks) | A/B saving (task 1511) | `fasth3-reconcile bucket` |
| rescale, 10 s | 114.7 ms a forward | 25 ms a forward | exit 1, gap 89.7 |
| rescale, 15 s | 249.1 ms a forward | 80 ms a forward | exit 1, gap 169.2 |
Which number is wrong: the profile bucket, as a size of the saving. (a) Its marks wait for the math unit to drain, so it
also holds the tail of the V matmul, which stays; the marks cost 87.4 ms a forward (5.9 %) in all. (b) The lazy path is
not free: per chunk a subtract and pack of the max tiles, two PACK_DONE waits, a column max, a sync and a tile read, the
sum fold; and a reject repeats Q.K. The A/B is the saving; the bucket is an upper bound that no build can reach.
Not settled by a measure of its own yet: the R1 build's A/B (step 3) gives the second pair.
