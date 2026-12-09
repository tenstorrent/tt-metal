# t1629 notes (plan: Flash beyond the cut list). No device job, no render, no scoring.

State 2026-12-09 05:35 EST: seven read-only subagent reads are back (below). Next: a few
cheap code greps (AGMM mode of Flash, AdaLN table, low-rank ranks, softmax max/rescale),
then write /home/smarton/fasth3/private/flash-cuts/FLASH-BEYOND.txt and result.json.

## Evidence gathered (source in brackets)

Stage split, one clip in full (10 s first+last, job 135 of task 1510, task 1575
[FLASH-CUTS-1606.txt sec 4; GAP-10s-first-last-vs-8s-1575.txt]):
forwards 13.349 (6 x 2.2248) + set-up 0.095 + after last step 0.018 + text 0.021 (repeated
prompt; 0.385 new) + picture encode 0.164 + audio decode 0.059 + video decode 1.311 + rest
0.110 = 15.127. mp4 export is outside the call: 0.30-0.38 s.
Forward 2,224.8 ms: attention kernel 1,476 (Q.K matmul 518, V matmul+accumulate 504,
softmax 116, rescale 108, max 105, wait for K 54, idle before busiest core 43, other 28),
ff1 231, to_qkv 171, to_out 118, ff2+reduce-scatter 100, norms 50, rest 81; sum 2,206.5,
18.4 unassigned; profiler marks 87.4 ms a forward in profiled runs.
Kernel share: 99.7 % of a forward is kernel time; device gaps 5.9 ms, host outside the
device span 1.5 ms [t1491/NOTES.md]. Nothing is traced on the 4x8 preset.

Code read at origin/ltx-rt e6b750851e27 (subagent, file:line in its report):
- 47 blocks (50 less 6, 21, 22), 56 heads x 128, hidden 5376, ffn 14336. One joint
  sequence [text | keyframe cond | audio | video]; 10 s: 72,576 video + 810 audio rows;
  first+last adds 2,016 cond rows; with a 2,288-row prompt 77,690 rows on rung 77,824;
  text with <= 342 prompt rows on rung 73,728.
- Block: modulation rows, 2 gate gathers, norm1, to_qkv (all-gather + matmul), per-head
  RMSNorm + RoPE on q and k, ring joint SDPA, to_out (all-gather + matmul), norm2, ff1
  (all-gather + matmul, SwiGLU), ff2 (matmul + reduce-scatter). TP=4 x SP=8, 110 SDPA cores.
- Prologue: proj_in of all ~72.6k rows on every chip (replicated), eye table uploaded each
  forward. Epilogue: norm_out + proj_out on all rows + all-gathers, then target rows picked.
  Euler on device, no latent readback; temb built on host; synchronize each step.
- Flash multiplies its 102 low-rank pairs (17 each in to_q, to_k, to_v, to_out, ff1, ff2;
  ranks 70-3,137) out to dense at load (densify_lowrank). The authors pad ranks to 64 and
  keep them factored (HF card L213, pad_lowrank_ranks).
- Flash sets _adaln_t_table None (pipeline_minimax_h3_flash.py:248) -> resolve_agmm_mode
  gives ACCURATE pins unless MINIMAX_H3_AGMM_MODE=balanced (agmm_config.py:104-114). The
  author's branch ran balanced (BENCH-author.txt:36, SETTINGS-port-1474.txt:43). TO CHECK.
- SDPA: HiFi2, approx off, K/V bf16; chunks (256,512) long, (320,384) short.
- Step cache off for Flash; clean rows (text, keyframes) are full queries every forward.

Non-attention ops (10Eros-Max zone profiles, tasks 791, 806, 765): ff up is limited by
input delivery (weights more than in0) and pack/unpack, not the multiplier; LoFi moved its
kernel span 3.720 -> 3.702 ms. Flash split below bucket level: not on record; the job is one
forward with tt-project/t791 or t806 zones-profile.patch. Closed on 10Eros (task 806):
pack-thread SwiGLU, bf8 weights, chunk sweep, host AdaLN, idle removal. to_out own work 86
of 118 ms (RULE-add-1498), 32 ms waits on the slowest chip's attention.

Decode (t894/VAE.md, older head, total 1.288 s): 14 temporal chunks (5 new + 2 overlap
latents), 28 tiles of 256 px overlap 64 = 392 units = 13 passes of 91-95 ms on 32 chips;
chip time 1.20 s (MLP up 0.382, q/k/v 0.162, attention 0.147, MLP down 0.139, q/k norm
0.080, LayerNorm 0.055, attn out 0.052, head split 0.052, stitch 0.107, colour+patch 0.056).
Untried estimates (t894 sec 6): matmul blocking for the four 1824-row shapes 0.05-0.18,
small-op fold 0.03-0.10, stitch forms <0.05-0.107, host tail 0.06, audio beside video 0.057.
Sol-H3-VAE 0.7-0.9 s est, paused (msg 1371). Decode beside forwards: not possible (t1067).
Picture encode 0.164 s runs every call (no cache in tt-metal; sulphur tree has one).

Author's branch vs port, same box blx04 (GAP-port-1474.txt, ROWS-author.md): his only
faster stage is the forwards: 10 s text 12.52 vs 12.86 (before rung 73728), 15 s text 24.04
vs 25.98, 15 s first keyframe 24.73 vs 26.19; his decode 2.5-5.5 s vs our 1.3-1.9.
Untried from him: fused ff-down matmul+reduce-scatter pin (<= 0.10 s a forward bucket);
dynamic length on as a whole (pictures differ, task 1200). 15 s first keyframe: 4.35 ->
4.13 with AGMM floor (picture misses), 0.05-0.07 s a forward unexplained (task 1573 owns).
Box share of the gap to his table: 0.59 (10 s text), 0.65 (10 s kf), 1.74 (15 s text),
2.1 (15 s kf) [GAP-after-landings sec 2]; clock 1178-1211 MHz at 160 W vs 1350 idle.

Vendor sources (read by curl, 12-09): HF card VideoRebirthAI/hyperflow-h3-flash, GH
Video-Rebirth/hyperflow-h3-flash (schedule.py L24-47, pipeline.py, distributed.py,
int8.py), NVlabs/Sana sol-engine models/minimax_h3 (HyperFlow-Flash README L29-64,
VALIDATION.md L51-133), MiniMaxAI/MiniMax-H3 card. Steps 4/6/8 only; no step cache, token
reduction or sparse option in the Flash package; audio joint, no off switch; no text token
cap; INT8 is the benchmarked format (int8 sgl 1.25-1.45x on H200, INT8 only). Sana:
Sol-Attn tau 1.25 dense at steps 0-1 and blocks 0,1,48,49; compressed transport (INT8 QKV,
FP8 out); compiled sharded VAE decode 17.8-21.8 -> 0.86 s; --attention-backend dense. Sana
Flash GB200 t2v 10 s: 33.7 / 8.8 / 4.7 s on 1 / 4 / 8 GPUs; DiT only 27.0 / 7.5 / 3.9.

Low-res miss (task 1617) vs camera slide: the flicker+background miss is on the first+last
cell, seeds 42 and 43, where the base camera is still (0.004 px a frame). The arm adds a
camera move (0.33-0.55 px a frame) AND the residue after the camera is removed rises
(background ratio 1.7-4.6x, warp error 3.45-21.4 vs 2.05); at 2/3 seed 43 the camera is
still (0.06) yet flicker is 3.7x. Verdict: not the base slide; a camera fix would not
reopen low-res. [lowres-1617/QUAL-t1617fllr{12,23}-vs-t1617fllr0.txt l.17-42;
/home/smarton/fasth3/data/t1617/post/*/bg/*.jsonl; t1577/NOTES.md l.104-106]
Text cell: flicker held on all seeds; background missed at 1/2 only (2.502 seed 44, 1.449
seed 43), held at 2/3 (0.738, 0.672, 1.182).

Gap table 11-27 (10Eros-Max, sparse Sol ring, 8 forwards): rows not in the 1606 list and
not landed are sparse-kernel rows paused by msg 1371 (plan cache <= 0.53 s, member tables
0.08-0.16, even deal 0.10-0.31, K/Q wait 0.37, first stage of each step <= 0.72 blocked on
L1, skip unused K/V <= 0.10). Dense kernel: no cut on record for Q.K matmul 518, V matmul
504, softmax 116, max 105 ms a forward.

## Result (run 6189, 2026-12-09 06:00 EST)

Deliverable: /home/smarton/fasth3/private/flash-cuts/FLASH-BEYOND.txt (time tables 1a-1d, ranked rows, the
author's branch and vendors, floor, low-res verdict, follow-ups, not on record). No device job, render or scoring ran.

Code finding of this run (origin/ltx-rt e6b750851e27): Flash has no AdaLN curve, so the block counts it as not
pruned (transformer_block_minimax_h3.py:106-107) and resolve_agmm_mode (agmm_config.py:104-114) gives ACCURATE
pins on Blackhole unless MINIMAX_H3_AGMM_MODE is set. The author's branch defaults to balanced
(SETTINGS-port-1474.txt:43, BENCH-author.txt:36). No job script on record sets balanced for the port.

Ranked new rows, seconds a 10 s clip (estimates unless marked):
1. low-rank weights kept factored (densify_lowrank today): 0.3-0.6 likely, 1.1 upper
2. LoFi attention matmul on chosen forwards: 0.35 a forward (measured basis: all six -2.06 s, task 1491, miss)
3. balanced matmul pins: 0.2-0.6
4. outside the forwards (text encoder overlap, decoder blocking, audio beside video, tail): 0.3-0.5, 0.9 upper
5. fused ff2 matmul + reduce-scatter pin: 0.05-0.3
6. prologue and epilogue on own rows: 0.1-0.3
7. softmax without its own max pass: ceiling 0.63, no design
8. norm fusion: ceiling 0.30
9. to_out chip-load skew: up to 0.19
10. bf8 K/V on the ring: up to 0.2
11. skip clean rows as queries: up to 0.7 on first + last, approximate, not proposed
12. per-step host items: at most 0.04

Floor at 6 dense forwards: 10 s text 12.9 s likely, 11.3 s best (now 14.15); 10 s first + last 14.2 s likely,
12.4 s best (now 15.5-15.6). Parshwa's 10 s rows reachable; 8.0 s not (4.4 s short at best).

fasth3-reconcile bucket checks (each flagged, reconciled in section 1d of the file): ff1 230.8 ms a forward
against 38 saved by LoFi (task 1620); to_qkv 171.1 against 32 (task 1620); attention multiplier passes 690
against 345 (task 1491).

Follow-ups handed off (result.json): A linear pins (rows 3, 5), B factored low-rank (row 1), C LoFi on chosen
forwards (row 2), D outside the forwards (row 4), E zones profile + prologue/epilogue (rows 6, 8, 9).
Next step: none in this task.

## Addendum (run 6189, 2026-12-09 06:25 EST): after the coordinator's facts of 05:31 EST

- Lazy rescale (task #1619): 4 ms a forward in the Float32 one-slot layout (0.027 s a 15 s clip); bf16 slots saved
  80 ms a forward and flickered 2.9 times. No cut. The rescale bucket (0.65 s a first + last clip) stays in the floor.
- K-wait relay: ranked as row 6a, 0.1-0.2 s a 10 s clip (estimate, never built); under 0.3 s, no task of its own.
- Low-res first forward (task #1617): not ranked. 10 s text at 2/3: 13.99 to 12.81 s, head dip 2.4-3.4 grey levels
  over frames 1-8 (a new task traces it). On first + last the arm changes the camera take on seeds 42 and 43.
- Exact exp in the streaming kernel: about +2 s a clip (1-3 s), estimate of tt-project/t1623/NOTES.md line 275; not
  measured. The fast exp is 0.42-0.53 % of the op's 2.2-2.5 % error (same file, lines 288-299).
- Floor at 6 dense forwards, corrected: 10 s text 13.2 s likely, 11.7 s best; 10 s first + last 14.5 s likely,
  12.9 s best. Against 8.0 s: 4.9 s short at best, 6.5 s likely. Parshwa's 10 s text (13.54 s) needs 0.61 s: two or
  three of rows 1, 3, 4, 5 at their likely values.
- FLASH-BEYOND.txt updated to these numbers (header, sections 0, 1a, 1d, 2 row 6a, 4, 5, acceptance, conclusion).
- Next step: none in this task; follow-ups A-E are in result.json.
