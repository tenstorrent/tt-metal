# t767 notes (batch b767: #767 sparse ring SDPA kernel efficiency, #768 token grouping for Sol)

Times are PST. Worktree `tt-project/worktrees/t767`, branch `ttp/t767-sparse-ring-sdpa-kernel-efficiency-user-`,
base origin/main ce7d111b5cdd. No code commits yet.

## Set-up (done, 2026-11-26 20:42 PST)
- Host build of the base: `tt-project/t767/build767.sh` (log `state/runs/2941/build767.log`), `COMMIT.build` = ce7d111b5cdd.
  Kernel-only edits need no rebuild; a program-factory edit needs a commit and a rebuild (never while my jobs are queued).
- Kernel snapshots: `snap767.sh <name>` copies the sdpa kernels into `/home/smarton/fasth3/data/t767/snap/<name>`
  (a symlink farm used as TT_METAL_RUNTIME_ROOT, own JIT cache `jit_<name>`). `base` = unmodified main.
- Jobs: `chain767.sh <plan>` submits `run767.sh` jobs through `blx04-submit.sh` (box health, occupancy, device-lint,
  `ttp lock blx04-device`, `--preemptable`, 600 s). State `<plan>.state`, log `<plan>.log`, end marker `<plan>.done`.
- Driver `test_t767_profile.py` (never pushed): results in `/home/smarton/fasth3/data/t767/out_<snap>_<tag>/results.jsonl`.

## Targets (spec + coordinator update 20:57 PST, plan #766)
- Identical output. At d 0.2: minimum 25% lower op time; goal at most 0.30 of the dense LoFi call. At d 0.1: goal at
  most 0.19. Report LoFi and HiFi, the op alone (no Sol pre-pass), gains per call. No blocks under 64 tokens.
- bf8 K/V arm only if K/V read + multicast is 20% or more of the op after the skip fix (own switch, default off).
- Box sharing: before each submit wait while #764's chain state ends in `pending`/`refused` (chain767.sh `wait764`).

## Step 2 profile 1 (done 20:55 PST, job 683): 9184 rows, 14 heads/device, LoFi, base ce7d111b, median of 6 replays
`/home/smarton/fasth3/data/t767/out_base_r9184/results.jsonl`
| case | ms | density | pieces used/core | kept blocks/used piece | members/used piece |
|---|---|---|---|---|---|
| gather | 3.75 | | | | |
| dense LoFi (256/512) | 22.17 | 1 | | | |
| sparse rand1 | 24.02 | 1.0 | 1.0 | 74.84 | 18.84 |
| sparse rand0.5 | 16.67 | 0.5047 | 0.9999 | 37.74 | 17.66 |
| sparse rand0.3 | 12.29 | 0.3067 | 0.9994 | 22.95 | 14.4 |
| sparse rand0.2 | 10.05 | 0.2077 | 0.9986 | 15.55 | 11.32 |
| sparse rand0.15 | 8.99 | 0.1582 | 0.9975 | 11.84 | 9.28 |
| sparse rand0.1 | 7.92 | 0.1087 | 0.996 | 8.14 | 6.85 |
| sparse rand0.05 | 7.38 | 0.0591 | 0.9739 | 4.54 | 4.08 |
| sparse rand0 | 7.22 | 0.0096 | 0.0479 | 14.95 | 12.89 |
| sparse diag | 7.18 | 0.0009 | 0.0189 | 3.44 | 3.44 |
| kept rand0.3 / 0.2 / 0.1 / rand0 / diag | 11.88 / 9.64 / 7.57 / 6.85 / 6.82 | | | | |
| kept steps16 / steps4 | 6.84 / 7.07 | 0.0165 / 0.0636 | 0.99 | 1.25 / 4.77 | 1.25 / 4.77 |
| sparse clus0.1 / clus0.2 / uneven0.2 | 10.08 / 12.28 / 11.57 | | 0.32 / 0.53 / 1.0 | 25.2 / 29.1 / 15.3 | 7.6 / 8.0 / 9.2 |

Reading (a "member" = one resident Q block that keeps a block of one streamed 256-token piece; 288 pieces per pass):
- Compute per core ~ 0.65 ms + 1.8 us per member + 0.63 us per kept block (fit on d 0.3 / 0.5 / 1.0). At d 0.2 random:
  members 5.9 ms (59%), math 2.8 ms (28%). The math per kept block is already at or under the dense op's rate, so the
  excess over the ideal is the per-member fixed cost (softmax stats, thread syncs and reconfigs of every step) and the floor.
- Floor ~6.8 ms whatever the mask (diag = steps16), gather alone 3.75 ms. T ~ max(floor + tail, compute). Not split yet.
- Random masks at d >= 0.1 leave no piece unused on any core: piece skipping gains nothing there.
- Today: d 0.1 0.36 of dense, d 0.2 0.45, d 0.3 0.55. Bars at 9184: d 0.2 min 7.54 ms, goal 6.65 ms; d 0.1 goal 4.2 ms
  (both goals are under the floor: the floor has to fall too).

## Real Sol masks (#764 dumps, CPU stats)
`/home/smarton/fasth3/data/t764/masks/f243/mask_sol_step{1,5}_layer{0,12,24,36,48}.npz`: mask (8, 14, 150, 1200), meta
rows 9600, logical_n 73419, nb 150, tau 1.0. So sulphur's 10 s point is 9600 rows with 73419 real tokens, not 9184.
Density 0.20-0.22; pieces used per head 0.84-0.93 (per core with 19-20 flat Q blocks 0.68-0.86); kept blocks cluster
(about 2.9 of 4 per member); density falls with ring distance (device 0, step 5 layer 0: 0.65 0.44 0.29 0.21 0.18 0.16
0.19 0.12); per-core kept blocks max/mean 2.7-2.8 under a flat split (main's balance kernel, kUnitCost 24, is meant to
even that out: not measured yet). Piece skipping at head-group level would remove only 8-16% of the pieces.

## Step 2 profile 2 (done 21:40 PST, jobs up to 694): base ce7d111b, median of 6 replays, op = gather + SDPA
10 s point as sulphur serves it: 9600 rows, logical_n 73419 (`out_base_r9600/results.jsonl`):

| case | LoFi ms | HiFi ms | density | LoFi / dense |
|---|---|---|---|---|
| gather alone | 3.90 | | | |
| dense | 23.27 | 28.73 | 1 | 1 |
| sparse Sol s5l24 | 11.70 | 15.84 | 0.2176 | 0.50 |
| sparse rand0.1 | 8.21 | 12.53 | 0.1085 | 0.353 |
| sparse rand0.2 | 10.34 | 13.72 | 0.2076 | 0.445 |
| sparse rand0.3 | 12.62 | | 0.3066 | 0.542 |
| kept diag (floor) | 7.27 | | 0.0008 | 0.31 |

Other LoFi: Sol s5l0 12.14, s5l12 11.67, s5l36 12.05, s5l48 12.06, s1l24 11.96; k_chunk 512: Sol 11.27, rand0.2 9.30,
rand0.1 7.85; k_chunk 384: Sol 11.34, rand0.2 9.59; kept rand1 24.20.
6 s point (6144 rows, logical_n 48219, `out_base_r6144`): gather 2.50, dense 11.41, rand0.1 3.45, rand0.2 4.77,
rand0.3 5.91, kept diag 2.82.
`nostep` (steps skipped, K/V still streamed and popped, member tables still built; `out_nostep_r9600`): rand1 7.50,
Sol 7.70, rand0.2 7.46, diag 7.20.

Findings:
- The full K/V stream plus all member tables cost 0.3 ms (nostep rand1 7.50 vs diag 7.20): skipping unused-piece
  traffic is worth 0.3 ms at most; the bfp8 K/V arm's 20% trigger is not met.
- T(d) at 10 s = 7.2 ms floor + about 15 ms x density (dense slope is about 18.5): kept-block math already runs at or
  under the dense rate. The floor is the problem: 7.2 ms with nothing kept, 3.9 of it the gather alone.
  At 6 s the floor is 2.82 (gather 2.50): the 3.3 ms above the gather at 10 s is only 0.3 ms at 6 s.
- Targets: minimum rand0.2 <= 7.76, Sol <= 8.77; goal 0.30 x dense = 6.98 at d 0.2 and 0.19 x dense = 4.42 at d 0.1:
  the goal needs the floor near the gather time. User #999 line: 1.55x per step = about 13.3 ms saved per layer against
  dense 24.2 (op + pre-pass), so the op alone at about 8.5-9.5 ms on Sol masks.

## Step 2 profile 3 (stage timing; started 21:53 PST): chain `chain767e` (run 2955), plan `profile3.plan`
- Snapshot `prof`: `t767_prof.hpp` + marks put in by `prof767.py` (slot map in that file and `reduce767.py`), DRAM
  device profiler (`run767.sh` sets the env for `prof*` snapshots; CSV moved to `<out>/profile_log_device.csv`).
- Reduce: `python3 tt-project/t767/reduce767.py /home/smarton/fasth3/data/t767/out_prof_<tag>`.
- Questions: when each ring iteration's sync returns in the reader (is the floor gather-bound?), the reader's and the
  compute's split per stage, why HiFi adds 4 ms at d 0.1.

## Step 2 profile 3 result: 6 s point (6144 rows, 1 pass of 13 slots), job 698, done 22:08 PST
Stage timing by the legacy DRAM device profiler with in-place accumulators (`t767_prof.hpp`, `prof767.py`, reduce with
`python3 tt-project/t767/reduce767.py /home/smarton/fasth3/data/t767/out_prof_p6144`). Per-core means over 3520 cores;
profiler overhead is small (op 2.80 / 5.07 ms with marks against 2.82 / 4.77 without).
- `kept:diag` (floor): reader kernel 2.62 ms = ring sync wait 0.63 + Q read 0.06 + plan build 0.22 + stream 1.47
  (members: consumer wait 1.16; head cores: DRAM fetch up to 0.95 and multicast up to 0.75 for 193 pieces = about
  8.7 us per piece) + balance pre-pass 0.22. Compute: plan wait 0.92, pop_kv 1.13 (waits on the stream), tables 0.21.
  So the floor is the dense K/V stream: every piece goes to every member whatever the mask.
- `sparse:rand0.2`: compute-bound. Compute kernel 4.25 ms: run_step 3.38 over 215 steps (15.7 us per step; a step is one
  piece for about 7.9 members and 10.9 kept blocks): S1 QK^T 0.87, S2 row max 0.40, S2b rescale test 0.24, S3+S4 0.03,
  S5+S6 1.39, S6b+end 0.25, K/Q wait 0.10; member tables 0.24; pooled 0.24; plan wait 0.14; pop_kv 0.02.
  Reader: stream total 3.43 of which 2.78 waits on compute.
- Model from the density sweep: 6 s T = about 2.0 + 13 x d ms; 10 s T = about 5.9 + 22 x d ms (dense 11.4 / 23.3).
  The slope is the dense rate; the constant is what does not follow density: per-step overhead (about 3.9 us per step,
  215 steps at 6 s, about 600 at 10 s with 2 passes), per-pass fixed work (plan, tables, pooled, about 0.85 ms) and,
  at 10 s, compute waiting on the stream where a pass's 10 slots finish a piece faster than the head delivers it.

## Step 2 profile 4 (10 s point; started 22:12 PST): chain `chain767f` (run 2955), plan `profile4.plan`
t10 = `kept:diag, sparse:rand0.2, sparse:rand0.1, sparse:sol:s5l24` at 9600:73419 into `out_prof_p9600`; th = HiFi
rand0.1 / rand0.2 into `out_prof_p9600h`. Job 697 (first try of t10) failed on run767.sh's own disk check
(`[t767] ~/fasth3/data 924G`, exit 5 after 10 s): the 700 GB cap copied from older runners is no rule of the charter or
the runner README; run767.sh now checks /home at most 85% used, 150 GB free and its own folder at most 20 GB.

## Design direction (from reading sparse_ring_streaming.hpp, not measured)
- A member pays its softmax stats once per piece (row max merge, rescale test, max copy, exp, P@V L1-acc on/off, row
  sums) and a step pays about 4 pack-thread sync round trips. The dense op pays the same stats per 256 x 512 tokens;
  a sparse member pays them per 1.4-2.9 kept blocks. So the lever is more kept blocks per member-step:
  1. k_chunk 384 / 512 (already supported; pair steps exist only when a core holds one head). profile2 measures it.
     If it wins on Sol masks, try wider pieces still (limits: 64 pieces per shard in the union words, L1 for K/V pages).
  2. Cheaper step: fewer sync round trips (S2b rescale test reads a tile on the RISC every step), fewer reconfigs
     (L1-acc on/off per member in P@V, reduce re-init per width).
  3. Head-group piece union (reader skips read + multicast, members skip wait + pop): 8-16% of pieces on Sol masks.
- Kernel-only edits: new snapshot (`snap767.sh <name>`, edit the worktree first or the snapshot copy for ablations).
  Factory edits: commit + rebuild (`build767.sh`), never while my jobs are queued.

## Floor cause from the code (22:00 PST, read not measured; profile 3 must confirm)
- The stream is dense whatever the mask. Reader (sparse_ring_reader.cpp about l.667): chain / group members "stream
  every piece holding a live block of this shard" (`group_mcast = use_head_chain`): every piece is multicast to and
  popped by every member core. So `kept:diag` also carries the full stream; `nostep` rand1 7.50 = diag 7.20 shows
  only that member tables + pops add 0.3 ms. (My earlier reading "the stream costs 0.3 ms" was wrong.)
- The 10 s shape very likely runs 2 passes. Per resident slot in L1: q_in 16,384 + prev_out 32,768 (Float32) +
  sum_in 8,192 + max_A, exp_max_diff, stats_in 12,288 = 69,632 B. Fixed: K/V 3 pages 208,896 B, qk_im 131,072 B,
  plan/out/bias about 30-40 KB. BH L1 about 1.45 MB usable (estimate) -> 15-16 slots. 9600 rows: 2100 chunks x 14
  heads over about 105-110 cores = 20 per core -> 2 passes of 10; 6144 rows: 13 -> 1 pass. Factory: "a pass
  re-streams every piece and repeats every step's fixed cost". Pass 1 hides under the gather (3.9 ms); pass 2 is
  fully exposed: floor 7.2 at 10 s against 2.82 at 6 s (gather 2.50).
- Piece skipping cannot follow density on random masks: P(core needs a piece) = 1 - 0.8^(40..80) = 1 at d 0.2.
- Options weighed: one pass at 20 slots needs <= 56.8 KB per slot (shared exp_max_diff + stats_in scratch saves
  8,192 B per slot, group cap 2 saves 65 KB, 2 K/V pages 70 KB: still about 30 KB short; prev_out bf16 would fit but
  changes numerics). Else make pass 2 cheaper: whatever bounds its stream (profile slots 23-26), mask reads (slot
  19: 20 chunks x 8 iterations of read + barrier per core), wider pieces (k_chunk 512: -10% rand0.2, -4% Sol).
- If pass 2's cost went away: rand0.2 10.34 -> about 7.3 (-29%), Sol 11.7 -> about 8.7 (-26%), rand0.1 -> about 5.2.
- 22:04 PST: chain767e's first job waits behind FastH3 job 696 (t773 time-243); chain_job retries every 300 s.

## #768 (not started)
- CPU go/no-go needs post-RoPE Q/K dumps: #764's chain764b writes `qk_sol_tau1.0_step<S>_layer<L>.pt` under
  `/home/smarton/fasth3/data/t764/masks/f<frames>/` (none at 21:10 PST; only masks). Torch mirror of the Sol rule:
  `worktrees/t764/models/tt_dit/tests/models/minimax_h3/test_sol_prepass_minimax_h3.py::torch_reference`.
- Input from the mask stats above: 84-93% of pieces used per head, so whole-piece skips are rare in raster order.

## Step 2 profile 4 result: 10 s point (9600 rows, logical_n 73419, 2 passes), job 702, done 22:25 PST
Out: `/home/smarton/fasth3/data/t767/out_prof_p9600` (cases 0 kept:diag, 1 rand0.2, 2 rand0.1, 3 sol:s5l24). Prof mode
runs 3-6% above normal mode. Mean / max ms per core:

| | kept diag | rand0.2 | rand0.1 | sol s5l24 |
|---|---|---|---|---|
| op ms (prof mode) | 7.251 | 10.971 | 8.653 | 11.988 |
| compute kernel | 6.346/7.168 | 9.416/10.664 | 7.707/8.449 | 10.102/11.742 |
| plan wait | 1.899 | 0.384 | 1.017 | 0.396 |
| pop_kv | 3.232 | 0.059 | 0.058 | 0.246/2.035 |
| run_step (steps) | 0.064 (4) | 7.231/8.160 (369) | 5.148/5.560 (357) | 7.203/9.108 (363) |
| K/Q wait (inside run_step) | 0.029 | 0.338/0.739 | 0.590/1.162 | 0.966/3.016 |
| S1 QK^T | | 2.075 | 1.332 | 1.803 |
| S2 row max + rescale test | | 1.181 | 0.855 | 0.972 |
| S5+S6 | | 2.905 | 1.803 | 2.787 |
| S6b+end | | 0.494 | 0.370 | 0.476 |
| pooled | 0 | 0.634 | 0.634 | 0.628 |
| member tables | 0.625 | 0.796 | 0.751 | 0.769 |
| pass 1 start -> end (max) | 0.478 -> 4.032 | 0.514 -> 4.824 (6.119) | 0.478 -> 4.285 | 1.194 -> 5.546 (7.696) |
| reader: balance pre-pass | 0.398 | 0.434 | 0.398 | 1.114/1.226 |
| reader: plan build | 0.507 | 0.509 | 0.510 | 0.504 |
| reader: stream total | 4.017 | 7.541 | 5.416 | 7.643 |
| reader: consumer wait | 3.121 | 5.344 | 3.794 | 5.568 |
| reader: DRAM fetch / multicast (mean of all cores) | 0.369 / 0.158 | 0.375 / 0.176 | 0.378 / 0.184 | 0.374 / 0.168 |

HiFi profile at 10 s: not taken (job 705 killed by me at 84.6 s for update 8, see below).

### Cost model (fits rand0.2 at 10 s, the 6 s single-step profile and the dense call)
compute time = 0.53 us x kept block pairs + 1.26 us x member-steps (a resident unit with a kept block in the step)
+ 2.4 us x steps + 2.3 us x step_pieces call (member tables), plus per call: pooled 0.63 ms, plan wait 0.4,
pre-pass 0.4 (static split kept) or 1.1-1.2 (planned), start-up 0.3. Dense LoFi = 12.1 ms pairs + 7.2 ms member-steps.
At d 0.2 random with pair steps (8 K blocks per step) a member-step carries 1.85 kept pairs against dense 4, so a
kept pair costs 1.45 us against dense 0.85. This is why cost does not follow density.

rand0.2 at 10 s (op 10.97): kept math 2.64 (25%), member-step overhead 3.4 (33%), step syncs 0.9 (9%), member
tables 0.8 (8%), pooled 0.63 (6%), pre-pass + plan wait 0.8 (8%), start-up 0.3 (3%), two-head cores' extra 1.25 (12%).
Unused-piece traffic is already skipped (a piece is pushed only if a member of the head's chain keeps a block of it).
The floor (kept diag 7.27): pass 1 is gated by the ring gather to about 4.0 ms, pass 2 is the producer alone, 2.3 ms
(7.7 us per piece: DRAM fetch 4.9 + multicast 2.2-3.9, serial).

### Sol s5l24 (`maskstat767.py`, `perdev767.py`, `dev1767.py`, `tl767.py`)
- Mask [8 shards, 14 heads, 150 Q blocks, 1200 K blocks], density 0.208; row density p50 0.202, p95 0.268, max 0.956.
  Sink rows = first 14 Q blocks of shard 0 per head: 1.17% of rows, 5.4% of kept blocks. Columns kept > 0.99: 2.1% of
  columns, 10% of kept blocks; columns > 0.5: 9.1% of columns, 32.7% of kept blocks.
- All 32 devices end at about the same time (kernel max 10.71-11.74; the 11.74 is on devices 1/5/9/13, not a sink
  device). So the sink rows do not gate the op; no-sink masks mainly lower density by about 5%.
- Devices 17/21/25/29 keep the static split (pre-pass 0.43) and wait more (K/Q wait 1.69, pop_kv 0.48).
- One-head cores of a head group end together; work 5.6-7.4 ms, waits (K/Q + pop_kv) 1.2-3.4 ms each. Two-head cores
  never wait and end pass 1 before their groups (4.43-5.04 against 5.6).
- Refuted: sink rows gate the op; two-head cores gate pass 1; member tables as the main term; "stream is dense".

### Stream model (`sim767.py <mask npz|rand:d> <shard> [two=0] [p=us] [B=pages] [order=alt]`, CPU only, 22:45 PST)
One head group, one pass: producer p us per pushed piece with B pages of credit against its cores' step times from
the cost model, planner replicated (static check, heaviest-first deal, even pass split in table order).
One-head cores only (`two=0`; the model overcharges two-head cores about 3x against the measurement, so leave them out):

| mask | pass ms | busiest core's work | mean work | p 5 us | B 8 pages | every-other-unit pass split |
|---|---|---|---|---|---|---|
| sol s5l24 shard 1 | 3.42 | 3.02 | 2.94 | 3.27 | 3.17 | 3.39 |
| rand0.2 | 3.61 | 3.48 | 3.42 | 3.56 | | |

So the bursty-producer reading explains only about 0.4 ms per pass on Sol; a pipelined producer is worth about
0.3 ms per call (2.5%), an 8-page buffer about 0.5 ms (4%, and it costs L1). Measured Sol passes take 4.4-5.0 ms,
so about 1 ms per pass of wait is still unexplained by the model (candidates: the static-split slack of 20% on 4
devices, two-head cores, the gather gate in pass 1).

### Levers, with size (10 s, LoFi; none implemented)
| lever | size | status |
|---|---|---|
| k_chunk 512 (caller knob, not bitwise) | -10% rand0.2, -4% Sol, -4% rand0.1 | measured; k_chunk 384: -7% / -3% |
| pair steps on two-head cores | <= 10% random, <= 4% Sol | bounded by the k_chunk 512 run |
| head-aligned static split; two-head extra steps in the plan | none | measured, dropped |
| one pass at 10 s | does not fit L1 | ruled out |
| cheaper balance pre-pass for planned masks (fewer improve rounds; assignment does not change the output) | <= 0.7 ms Sol (6%) | not tried |
| member tables built during the PACK_DONE wait; plan built earlier | <= 0.8 ms (7%); 0.4 ms (3%) | not tried |
| pipelined producer (DRAM read of piece k+1 during the multicast of k; reader 896-949) | 0.3 ms model (2.5%) | not tried |
| 8-page K/V buffer | 0.5 ms model (4%), costs L1 | not tried |
| wider steps (16 K blocks per step) | -16% model at rand0.2 if L1 were free; 8 pages cost about 4 slots = a third pass at 10 s | needs a host + kernel redesign |

Conclusion: no single identical-output change gives the 25% minimum at d 0.2 on the 10 s shape. The small levers
add up to about 10-20%. The two large terms (member-step overhead 33%, kept math 25%) belong to the step structure:
reaching 0.30 of dense at d 0.2 needs more kept pairs per member-step (wider steps, or K blocks compacted per unit),
which is limited by L1 at 10 s (12-13 resident slots of 69.6 KB + 4 K/V pages of 69.6 KB).

## Update 8 (22:41 PST): blx04 goes to task #780 (user msg #1014)
Stopped my chain `chain767g` and killed my job 705 (the HiFi 10 s profile). No job of mine is on blx04.
`ttp lock --probe blx04` exits 75 at 22:50 PST. No device step until it passes.

## Run 2982 (23:00-23:20 PST): A/B of the balance pre-pass, levers decided
- User msg #1021 (23:04 PST): "keep work efficient (no idle loops, no re-runs of finished measurements)". So the A/B has
  no base arm: base rows are profile 2's (`out_base_r9600/results.jsonl`: Sol s5l24 11.70, rand0.2 10.34, rand0.1 8.21,
  s5l0 12.14, s1l24 11.96, Sol at k_chunk 512 11.27). `chain767h` (ab1, with a base arm) was stopped before it
  submitted anything; `ab1.*` is unused.
- Running: `chain767i` on `t767/ab2.plan` (2 jobs: `imp2` = `kImproveRounds` 2, `imp0` = 0; 10 s point; imp0 also runs
  Sol at k_chunk 512, s5l0, s1l24). Results: `/home/smarton/fasth3/data/t767/out_imp2_ab2/results.jsonl`,
  `out_imp0_ab2/results.jsonl`; log `t767/ab2.log`; done marker `t767/ab2.done`; detach rc
  `tt-project/state/runs/2982/chain767i.rc`. At 23:08 PST it waits: the broker refuses a submit while another FastH3
  job is running or queued.
- Not implemented, by decision: member tables built before the end-of-step wait (the PACK_DONE waits are Tensix-side
  stalls, so the table builds may already overlap them; it needs a second set of member tables on a 4 KB stack);
  pipelined producer (changes the reserve / fetch / multicast order for a modeled 2.5%). Neither can reach 25%.
- One pass at 10 s stays ruled out: a slot holds Q (8 tiles), the output accumulator (8 tiles) and its max / sum /
  alpha state, 69.6 KB in all (`lay_out_cbs`, factory 1083-1125); 20 slots do not fit beside the K/V pages.

### Where a member-step's fixed cost sits (from profile 4, rand0.2 against rand0.1, rough: member-step counts estimated)
Two-case fit per stage, us per member-step / us per kept pair: S1 0.6 / 0.11; S2 + rescale test 0.5 / 0; S5 + S6
0.7 / 0.24; S6b 0.2 / 0. So S2 and S6b are pure per-member cost, and S1 is mostly per-member. The rescale test
(S2b, streaming.hpp 690-748) is once per group: two pack round trips (PACK_DONE at 721-723 and 735-742) and a
`read_tile_value`; this is the 2.4 us per step. A cut here must keep the lazy threshold, or the output changes.

## Run 3009 (00:10 PST 11-27): A/B of the balance pre-pass read: rejected
Jobs 727/728 (chain767i, `ab2.log`), 10 s point, LoFi, median of 6 replays, against profile 2's base rows:

| case | base | kImproveRounds 2 | kImproveRounds 0 |
|---|---|---|---|
| Sol s5l24 | 11.699 | 11.609 | 11.618 |
| rand0.2 | 10.344 | 10.402 | 10.361 |
| rand0.1 | 8.212 | 8.244 | 8.198 |
| Sol s5l0 | 12.136 | | 12.134 |
| Sol s1l24 | 11.960 | | 11.977 |
| Sol s5l24 at k_chunk 512 | 11.273 | | 10.942 |

Fewer improve rounds give 0.08 ms on one Sol mask (0.7%) and nothing on the others: inside job-to-job spread.
Rejected; `kImproveRounds` stays as on main. No code change comes from it.

## Run 3009 (00:15-00:30 PST 11-27): Sol mask step-width statistics, #768 bound, first kernel cut (chain767j)

Kept pairs per member-step on the real Sol masks (f243, 9600 rows; `mask` is [8, 14, 150, 1200]), by step width:

| mask | step width (K blocks) | member-steps per Q block | kept pairs per member-step | random at equal density |
|---|---|---|---|---|
| s5l24 (d 0.208) | 4 (today) | 110.8 of 300 | 2.25 | 1.37 |
| | 8 | 80.8 of 150 | 3.09 | 1.97 |
| | 16 | 56.3 of 75 | 4.44 | 3.41 |
| | 32 | 31.2 of 38 | 7.99 | 6.66 |
| s5l0 (d 0.218) | 4 (today) | 98.9 of 300 | 2.65 | 1.39 |
| | 8 | 66.2 of 150 | 3.95 | 2.03 |
| | 16 | 43.0 of 75 | 6.08 | 3.56 |

- Sol masks are already more clustered than random inside a 4-block piece, so they have about 60% of a random
  mask's member-steps at equal density. They still run slower than rand0.2 (11.7 against 10.3 ms): the op time is the
  slowest core's, and clustered masks load the cores unevenly.
- Wider steps on Sol: 8 K blocks cut member-steps 27%, 16 cut 49%. But the measured k_chunk 512 run (8 K blocks per
  step) gave only -4% on Sol (11.70 -> 11.27; 10.94 with kImproveRounds 0), so the model's -16% for 16-block steps is
  an upper bound, not a forecast: a wider step also widens the DEST batches and the scratch.
- #768 (token regrouping) bound on today's kernel: perfect K-side grouping would lift 2.25 kept pairs per
  member-step to at most 4, removing at most 44% of Sol's member-steps = about 0.9 ms of 11.7 (8%), before the cost
  of permuting K/V per layer and with masks that differ per head. Verdict: no-go on the current kernel (my bound from
  the cost model and these mask statistics, not a device measurement).

First kernel cut, committed on the task branch (not pushed; measured by chain767j) and frozen as snapshot `s2nc`:
- S2 (row max per member) copied each initialized member's stored max into DEST before the reduce, which also forced
  a reduce uninit + copy init + reduce init in every DEST batch (4 members). The stored max is only needed when the
  step rescales. The cut runs S2 without it first; S2b's test on step max - stored max passes the threshold whenever
  the real growth does (it can only over-report), so "no rescale" from this round is exact. If the round says
  rescale, S2 and S2b run again as before (stored max copied in) and that second test decides. Output is the old
  flow's bit for bit in both branches, as long as the LLK calls are deterministic.
- Expected: part of S2's 0.5 us per member-step (my guess 0.2-0.3 us = 5-8% at d 0.2). Random benchmark inputs
  rarely rescale, so the timing shows the common path.
- Snapshot `s2f` = the same with the second round forced on every step that has an initialized member: the nightly
  subset on it covers the new second round and its PACK_DONE sync.
- chain767j (`ab3.plan`, launched 00:24 PST): `s` timing on s2nc at the 10 s point (Sol s5l24, rand0.2, rand0.1,
  rand0.3 -> `out_s2nc_ab3/results.jsonl`; base rows in `out_base_r9600`), `ta` and `tf` nightly subset
  (test_forced_passes, test_determinism, test_random_density, test_keep_all_matches_dense) on s2nc and s2f
  (`out_s2nc_ab3t/run.log`, `out_s2f_ab3t/run.log`).

## Next step
1. Read chain767j: `ab3.log`, then op_ms in `out_s2nc_ab3/results.jsonl` against the base rows (Sol s5l24 11.699,
   rand0.2 10.344, rand0.1 8.212, rand0.3 12.617) and the pass/fail lines of the two nightly runs. Keep the cut if it
   gains 2% or more and both test runs pass; commit it on the task branch then.
2. It cannot reach the 25% minimum alone. The same pattern is left in the other stages (per-member fixed cost: S1
   0.6, S5/S6 0.7, S6b 0.2 us per member-step; S2b's two pack round trips, 2.4 us per step), then wider steps with
   their L1 cost. After each: A/B at the 10 s and 6 s points, HiFi, the full nightly sparse file.
3. Not done: the HiFi 10 s stage profile (job 705 was killed for update 8); no-sink masks (#772).

## Run 3029 (2026-11-27, from 01:29 PST): one batched run per box

Orders in force: update B (msg #1050: batch, both arms of an A/B in one job, no tau 0 / tau -100 arms), the 00:55 PST
unit (replay the tau 100 masks, split that floor, cut the largest part), msg #1057 and #1064 (blx04 is shared: our
jobs run preemptable in the gaps behind users; the bulk goes to exabox).

Done in this run, before any device job:
- chain767j (one arm per job) stopped by its process group; it never got a job in.
- tau 100 masks (CPU statistics, /tmp/t767w/tstat.py): the 10 files of a frame folder are byte-identical, so one
  per shape is replayed (step5 layer24). 10 s: density 0.0308, 15.7 member-steps per Q block of 304 (Sol tau 1.0:
  111.2), 2.36 kept pairs per member-step, a head uses 25.5% of the pieces (tau 1.0: 92.6%), and the sink rows
  (1.17% of rows: the first 14 Q blocks of shard 0 per head) keep 95.6% of all K blocks. 6 s: density 0.0357, 13.5
  member-steps of 192, 27.0% of pieces, sink rows keep 97.0%.
- What #777's floor is: its per-call times are eager (one sync per call), mine are traced replays. Pipeline tau
  100: 13.4 ms per call at 10 s, 5.5 ms at 6 s; tau 1.0: 16.35 ms eager against 11.70 ms traced here. Model
  estimate for the traced tau 100 replay at 10 s: 8-9 ms, set by the shard 0 devices (the sink rows keep nearly
  every piece, so those devices stream everything). Not measured yet: the batch below measures it.

Batched plan (update B4), old plan 9 one-arm jobs of 10 min:
- blx04, 1 job of at most 10 min (chain chainab767.sh, name ab4, job script ab767.sh, spec-ab4-ab10.txt): sessions
  base, s2nc, base, s2nc at 10 s in ONE job; cases tau 100 mask, Sol s5l24, rand 0.1/0.2/0.3, and on base also
  gather, dense, kept:diag. Results: /home/smarton/fasth3/data/t767/out_{base,s2nc}_ab10_<epoch>_r{1,2}.
- exabox, 1 run (exa767.sh, submit.sh --time 10 --repeat 8, so at most 80 box-minutes; expected 5-6 jobs, about
  55 box-minutes, plus one CPU build job of up to 40 min for the main-based tree trees/t767): units p10 (stage
  profile of the tau 100 mask at 10 s), ab6.1 and ab6.2 (same-job A/B pairs at 6 s), ns:s2nc and ns:s2f (nightly
  subset on the cut and on the cut with the second round forced), p6, nf:s2nc (the whole nightly sparse file).
  The staged tree t764tip is ltx-rt based and its ring op sources differ from main, hence the own build.
- Read: python3 read_ab.py <out_base...> <out_s2nc...>; stage tables reduce767.py / perdev767.py on the CSV.

Next step: when both ended, read the A/B (keep the cut at 2% or more with both nightly subsets green), split the tau
100 floor (traced op time against #777's eager 13.4 ms; sink-row devices against the rest from p10), then cut the
largest part and A/B it the same way (kernel-only arms need no rebuild: add them to kern767.tgz and T767_ARMS).

### Run 3029, state at 02:08 PST (hand-off: waiting)
- Exabox run `t767-batch-1127T100356` (submit log `tt-project/state/runs/3029/sub767c.log`): units
  `ab10.1 p10 ab6.1 ns:s2nc ab6.2 p6 ns:s2f ab10.2 nf:s2nc`, arm `s2nc` (= commit d149eaae9a9c's kernels), 10-min jobs,
  up to 10 of them, after one CPU build of the tree. It queued behind 4 FastH3 jobs on each of our two nodes.
  Two earlier submits did not run: the first was refused by the device lint (exa767.sh lacked the df / du checks, now
  added), the second (`t767-batch-1127T100140`) I cancelled while still queued to put the 10 s A/B first, so the
  acceptance number does not depend on blx04.
- blx04: chain `chainab4` (`ab4.log`, `ab4.state`, end marker `ab4.done`) retries the one batched 10 s A/B job every
  60 s, up to 90 tries (until about 03:30 PST). Every try since 01:57 PST was refused: sulphur holds the box
  (`blx04.test-hold`). If it runs, it is a second same-job A/B on another box, not a re-run.
- The driver now also records an eager time per case (`eager_op_ms`: one call + one sync, median of 6) beside the
  traced one, so the same job tells how much of #777's eager per-call floor (13.4 ms at tau 100, 10 s) is host time.
- Stream model on the tau 100 mask (10 s, `sim767.py`, CPU): shard 0 is planned; its sink rows land in pass 1
  (287 of 300 pieces, 2.5 ms, hidden under the gather gate of about 4.0 ms); pass 2 pushes 31 pieces (0.44 ms).
  Other shards push 35-39 pieces per pass (0.5 ms per pass). So the model puts the traced tau 100 call at about
  5.5-6.5 ms: gather-gated pass 1 about 4.0, pass 2 about 0.5, fixed costs 1.7-2.5. If the measurement agrees, more
  than half of the pipeline's 13.4 ms is host time per eager call, and the gather gate is the largest device part;
  neither is in the sparse kernel. The op's own cached-call host path is light (`override_runtime_arguments`: the
  descriptor and four semaphore patches), so the eager cost would be the generic dispatch of a 32-device workload.
- Wake tools: `probe767.sh <submit log> [n]` (retry_when: 0 once the run ended or n jobs ended, the build counts),
  `wake767.sh <submit log>` (fetches the run, writes `/home/smarton/fasth3/data/t767/report767.txt` with `rep767.py`:
  A/B tables with traced and eager times, nightly counts, markers, the blx04 A/B if it ran).
- Next step on wake: read `report767.txt`. (1) A/B of s2nc at 10 s: keep the cut at 2% or more with ns:s2nc green.
  (2) Floor split at tau 100: traced `op_ms` against `eager_op_ms` against 13.4 ms; gather; kept diag; then
  `gunzip` p10's CSV and run `reduce767.py` / `perdev767.py` on it for the device parts. (3) Cut the largest part if
  it is in this op and safe; a kernel-only arm goes into `kern767.tgz` and `T767_ARMS` of a new run (no rebuild).
  (4) When the run has ended: 6 s A/B, ns:s2f, nf:s2nc. Then the hand-off table: ms per call, ratio to dense and to
  ideal at d 0.1 / 0.2 / 0.3 on both shapes, before and after.
- Job count for update B: old plan 9 one-arm jobs; now 1 exabox run of at most 10 jobs (expected 6-8, about 60-80
  box-minutes) plus one CPU build, and at most 1 blx04 job of 10 min.

## Run 3044 (03:00 PST 11-27): the exit-5 jobs, disk check moved before the submit
- blx04 jobs 776, 781, 786 (chain ab4, tries 1-3) each ended in under 1 s with `[t767] /home at 86%`, exit 5: run767.sh's own
  in-job check (at most 85% of /home). Job 786 started 10:52:02 UTC; the coordinator's edit to 93% reached run767.sh at
  10:52:04 UTC (file mtime), two seconds later. No other copy of the script exists: the job runs tt-project/t767/run767.sh.
- Fix: the three disk checks (93% of /home, 150 GB free, this task's data at most 20 GB) now sit in blx04-submit.sh, before
  the submit; run767.sh has none. Dry run on the host at 03:01 PST: use 86, free 2095 G, own data 5 G: pass.
- Chain ab4 (pid 811615) is on its 4th and last try (ab4.4), refused each minute while another FastH3 job is running or
  queued on blx04 (t790's 789 behind sulphur's 788). Its job is the same batched A/B: base against s2nc at 10 s, two rounds.
- Exabox run t767-batch-1127T100356: build 240190 done (COMPLETED 0, 30 min on a07u08); run job 240299 PENDING on
  bh-glx-120-a07u08 behind t772's build 240294 (started 02:59 PST, limit 40 min) and other FastH3 jobs.
- Next: `bash tt-project/t767/wake767.sh tt-project/state/runs/3029/sub767c.log` once either box has rows; then the
  before/after table and the hand-off (budget: about $24 left of the $120 chain limit).

## Run 3059 (03:20-03:50 PST 11-27): the first kernel cut measured; the floor is the gap
- blx04 job 791 (chain ab4, try 4, exit 0): base against `s2nc` (commit d149eaae9a9c) in the same job, two rounds, 10 s
  shape (9600 rows per device), traced op ms (K/V gather + SDPA, median of 6). Rows:
  `/home/smarton/fasth3/data/t767/out_{base,s2nc}_ab10_1795777842_r{1,2}/results.jsonl`.

  | case | density | base r1 | s2nc r1 | change | base r2 | s2nc r2 | change |
  |---|---|---|---|---|---|---|---|
  | gather only | | 3.889 | | | | | |
  | dense LoFi | 1.0 | 23.493 | | | | | |
  | kept:diag | 0.001 | 7.266 | | | | | |
  | Sol tau 100 s5l24 | 0.032 | 8.234 | 8.244 | +0.1% | 8.249 | 8.199 | -0.6% |
  | Sol tau 1.0 s5l24 | 0.218 | 11.721 | 11.599 | -1.0% | 11.735 | 11.583 | -1.3% |
  | rand0.1 | 0.108 | 8.213 | 8.062 | -1.8% | 8.195 | 8.037 | -1.9% |
  | rand0.2 | 0.208 | 10.363 | 10.113 | -2.4% | 10.351 | 10.111 | -2.3% |
  | rand0.3 | 0.307 | 12.606 | 12.301 | -2.4% | 12.597 | 12.287 | -2.5% |

  Eager (one call + one sync), base r1: gather 4.02, dense 24.49, diag 8.06, tau 100 9.17, Sol 12.91, rand0.1 9.29,
  rand0.2 11.87, rand0.3 14.08. Spread within a case is under 0.5%, so the 2.3-2.5% is real and small.
- After the cut, ratio to dense / to the ideal (density x dense), round 1: tau 100 0.351 / 10.9x; Sol tau 1.0
  0.494 / 2.27x; rand0.1 0.343 / 3.16x; rand0.2 0.430 / 2.07x; rand0.3 0.524 / 1.71x.
- Verdict against the spec: the 25% minimum at density 0.2 on the 10 s shape is not met (2.4%). No PR. The cut stays
  on the branch (bit-identical by design; the forced-second-round test `ns:s2f` covers its new branch).
- What dominates: the base rows fit op = 6.05 ms + 21.5 ms x density (dense 23.5). The slope is already close to the
  ideal's 23.5; the constant is the whole gap. The constant = gather gate of pass 1 (3.89 ms: nothing can start before
  the ring gather has delivered K/V) + pass 2's re-stream at near-zero density (about 2.3 ms, producer-bound) + fixed
  costs (about 1.1 ms: pooled, plan wait, pre-pass, start-up). kept:diag (density 0.001) costs 7.27 ms = 0.31 of
  dense, so "0.30 of dense at density 0.2" cannot be reached with identical output unless both the second pass and the
  gather gate go.
- Against msg #999's 1.55x per-step line at 10 s (1213 ms/step): op + pre-pass per sparse layer must fall from about
  13.2 ms to about 9.0 ms. Even the tau 100 mask (8.23 + 1.3 = 9.5 ms) misses it, so no mask reaches 1.55x at 10 s on
  today's structure (agrees with #777's tau sweep).
- Reconcile with the pipeline (t764 job 718, tau 1.0, traced): per-step x steps + stages = whole clip, and
  1880 ms/step dense - 48 sparse layer calls x (23.5 - 11.7 - 1.3 pre-pass) = 1376 ms/step against 1414 measured:
  residue 38 ms/step (about 0.8 ms per sparse call; the pipeline's masks are per layer and step, mine is one layer's).
  The cut is worth 0.12-0.25 ms x 48 = 6-12 ms/step (under 1% of a step).
- Refuted before it was reported: "3-4 ms per Sol call is host time outside the kernel" (pipeline eager 16.4 ms
  against my traced 11.7). t764's notes say the eager per-call number sits between two syncs and overstates; the
  traced step reconciles as above. No host-time lever is claimed.
- Review (ponytail lane, opus, fresh context, diff ce7d111b5cdd..d149eaae9a9c): no block finding. One `fix`: the
  second round only runs when a later step raises a row max by over 16 ln2 / scale, which random-normal test inputs
  probably never do, so it needs a forcing test: that is `ns:s2f` on the exabox run. Notes: three stale comments,
  fixed in 43c58ec30684 (comment-only). `ttp checks` passed on d149eaae9a9c (3 of 3) and was restarted on 43c58ec30684.
- Exabox run t767-batch-1127T100356: job 240299 ran unit ab10.1 (a third 10 s A/B round, on bh-glx-120-a07u08) and
  ended with exit 75 (progress kept); job 240607 is queued behind other FastH3 jobs. Still out: ab6.1 (the 6 s rows),
  ns:s2nc, ns:s2f, nf:s2nc. ab10.2 and ab6.2 would repeat finished rounds and p10 / p6 repeat profile 4.
- Left, in order of size (all need a redesign, none is a kernel trim): (1) no second pass at 10 s (L1 room for 20
  slots, or K/V kept resident across the passes): about 2.3 ms; (2) pass 1 not gated by the whole gather (stream K/V
  blocks to the SDPA cores as the ring delivers them): up to about 2.5 ms of the 3.9; (3) more kept pairs per
  member-step (steps of 16 K blocks or K compacted per unit): model -16% at rand0.2, less on Sol masks;
  (4) small ones measured or modelled before: k_chunk 512 (-10% rand0.2, -4% Sol, not bitwise), pipelined
  producer (2.5%), 8-page K/V buffer (4%), member tables during the pack wait.
- 03:50 PST: took the units that repeat finished rounds out of the queued exabox run (remote `job.env`, read at each
  job's start; the old one is `job.env.orig`): now `ab10.1 ab6.1 ns:s2nc ns:s2f nf:s2nc` (ab10.2, ab6.2, p10, p6
  dropped). 2-3 ten-minute jobs are left instead of 6-7.
- Hand-off tool: `mkresult767.py waiting <epoch>` / `mkresult767.py final <six.txt> <nightly.txt> [nightly_ok]` writes
  result.json (10 s table, chat message, tried list, the two follow-up specs). The final wake only fills in the 6 s
  table and the nightly counts from `/home/smarton/fasth3/data/t767/report767.txt`.

## Run 3067 (04:05-04:35 PST 11-27): 6 s rows in; nightly units blocked by my job script, fixed; mechanical finish

- **6 s A/B is in** (exabox job 240607, bh-glx-120-a07u08, same job both arms, traced op ms, dense 11.843, gather 2.526, kept:diag 2.809):
  rand0.1 (0.113) 3.474 -> 3.397 (-2.2%); rand0.2 (0.212) 4.797 -> 4.669 (-2.7%; 0.39 of dense, 1.9x ideal); rand0.3 (0.310) 5.953 -> 5.771
  (-3.1%); Sol tau 1.0 (0.228) 5.461 -> 5.348 (-2.1%); Sol tau 100 (0.036) 3.240 -> 3.240 (0%).
- **Third 10 s round** (exabox job 240299, another machine than blx04 job 791): rand0.2 10.443 -> 10.207 (-2.3%); Sol tau 1.0 11.846 -> 11.721
  (-1.1%); rand0.1 -0.9%; rand0.3 -2.2%; dense 24.520. Same size as job 791: the verdict (2.4% against a 25% minimum, no PR) stands.
- **Nightly units did not run in job 240607: my job script's fault, not a test's.** `exa767.sh` listed test ids with `--collect-only -q`;
  the repo's pytest.ini adds `-vv`, so pytest printed the tree, not ids, and the unit stopped at "no test ids collected" (three units, one
  try each). Checked on CPU with the repo's pytest.ini: `-qqq` prints the ids. Fixed in `exa767.sh` and in the run folder's `job.sh`
  (old copy `job.sh.orig`); the three `try.*` markers went to `old/` so a real test failure still gets its one more try. Job 240658
  (queued) runs them. The status parser was checked on CPU on a small pytest log.
- **Finish is mechanical** (the on_pass contract: on a passed probe the command must write a done hand-off to `$TTP_RESULT`):
  `final767.sh <submit log> <bound>` fetches the run, `final767.py` writes `final/six.txt`, `final/nightly.txt`, `final/jobs.txt` and
  exits 0 (all green), 2 (nothing failed, a unit not finished) or 1 (a failure). 0, or 2 after the bound (05:40 PST; the run is cancelled
  first), writes the final hand-off with `mkresult767.py final`; anything else exits 1 so a model run judges it.
- Exabox jobs so far (all bh-glx-120-a07u08, self-ending): 240190 build 02:25-02:35 PST; 240299 03:22-03:29 PST (ab10.1); 240607
  03:57-04:02 PST (ab6.1; the three nightly units stopped at the id listing); 240658 queued. 240184 was a build cancelled before it started.

## Run 3094 (06:05-06:25 PST 11-27): final hand-off, no new job (05:57 PST budget order)

- Verdict: the cut (d149eaae9a9c) gives 2.4% at density 0.2 at 10 s and 2.7% at 6 s against a 25% minimum: not met,
  no PR, the cut stays on the task branch. Status done, outcome shelved; cell nightly_sparse not finished.
- Per step and clip (computed; no clip ran with the cut): Sol tau 1.0 mask 0.12-0.15 ms per call at 10 s, 0.11 ms at
  6 s; x 48 sparse calls = 6-7 ms of a 1425 ms step (10 s), 5 ms of a 774 ms step (6 s); x 3 sparse steps = about
  0.02 s per clip (8.66 s and 4.62 s on blx04, #793's scoreboard). Residue not measurable (inside the clip's range).
- Nightly on a device: subset on the cut 20 passed, 2 skipped (test_forced_passes[...-3]: '3 / 2 blocks per core
  cannot be split into 3 passes'), job 240658 on bh-glx-120-a07u02; forced second round (`s2f`) 14 passed, 8 not run,
  job 240728 on a07u02 (out of time); whole file (`nf:s2nc`) not run. The run ended by 05:28 PST with these two open.
- Remaining cuts with expected gain (cost model, not measured): one K/V pass at 10 s 2.3 ms (20% of a Sol call);
  ungated gather up to 2.5 ms (21%); more kept blocks per step up to 1.6 ms random / 0.9 ms Sol; four small trims at
  most 2 ms together; k_chunk 512 measured -10% random / -4% Sol, not bitwise. 1 + 2 in full: 4.8 ms per call,
  1425 -> about 1195 ms per step (1.58x over dense 1886), about 0.7 s per 10 s clip (8.66 -> about 8.0 s; NVIDIA 3.73).
- Follow-ups handed to the coordinator: the redesign (1 + 2) and the ltx-rt landing of the cut with main's three
  follow-ups (it carries the whole nightly file and the forced-round build). Hand-off writer: state/runs/3094/mk3094.py.
- ssh to exabox-login gave no answer within 25-40 s at 06:10 PST (two reads); the 05:47 PST queue read showed no job
  of this task.
- Sixth exabox job of the run: 240877 on bh-glx-120-a06u08, 05:27:38-05:27:46 PST, rc 5, no result. It ended on my job
  script's own root-disk limit (88%; the node's / was at 91%) after task 800 moved it from a07u02 while pending (task
  800's record: tt-project/exabox/remote/fh-lib.sh lines 33-34; ledger tt-project/exabox/JOBS.md). Its log was not
  read: exabox-login did not answer from about 06:00 PST (the login node refused new ssh connections, "Exceeded MaxStartups"; the tunnel was fine: user msg #1120). Remove that limit from exa767.sh's job script before reuse.
  Ledger times of the two before it: 240658 04:34-04:41 PST and 240728 05:10-05:17 PST, both on a07u02, both rc 75
  (ended at the batch's time bound with units left).
