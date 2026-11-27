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

## Next step
1. When `t767/profile3.done` exists: reduce each `out_prof_p*` folder, name the floor's cause, implement in order of
   measured cost, one snapshot per kernel edit, A/B on Sol s5l24, rand0.1/0.2/0.3 at 9600:73419 and 6144:48219, LoFi
   and HiFi; no-sink masks once #772 has them. Then nightly sparse tests on device (`run767.sh <snap> pytest ...`).
2. Deliver: commit on the branch, `ttp checks`, slop, ponytail review, `ttp push --own --detach`, draft PR to main via
   `ttp gh-queue` (build command `./build_metal.sh --enable-ccache`), ltx-rt landing follow-up spec. #768: go/no-go.
