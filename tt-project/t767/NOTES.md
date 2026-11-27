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

## Step 2 profile 2 (running since 21:10 PST): chain `chain767b` (run 2941), plan `profile2.plan`
- s10: base at 9600:73419: gather, dense, sparse on 5 step-5 Sol masks + one step-1, kept on one, rand 0.1/0.2/0.3,
  kept:diag, k_chunk 384 / 512 variants (`sparse@512:...`), kept:rand1. Results `out_base_r9600/results.jsonl`.
- a10: snapshot `nostep` (compute skips every step, K/V still streamed and popped; kept mode only): stream + fixed part
  without math on Sol / rand0.2 / rand1 / diag. Results `out_nostep_r9600/results.jsonl`.
  nostep:rand1 ~ nostep:diag -> the stream is not what bounds the floor (look at the fused gather and fixed parts);
  nostep:rand1 well above -> stream-bound (producer read + multicast, one-piece credit lockstep).
- p6: 6 s point estimated as 6144 rows, logical_n 48219 (47 x 1008 + 843): correct it from #764's 158-frame run log.
- h10: HiFi dense and HiFi sparse at the 10 s point.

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

## #768 (not started)
- CPU go/no-go needs post-RoPE Q/K dumps: #764's chain764b writes `qk_sol_tau1.0_step<S>_layer<L>.pt` under
  `/home/smarton/fasth3/data/t764/masks/f<frames>/` (none at 21:10 PST; only masks). Torch mirror of the Sol rule:
  `worktrees/t764/models/tt_dit/tests/models/minimax_h3/test_sol_prepass_minimax_h3.py::torch_reference`.
- Input from the mask stats above: 84-93% of pieces used per head, so whole-piece skips are rare in raster order.

## Next step
1. When `state/runs/2941/chain767b.rc` exists: read `out_base_r9600`, `out_nostep_r9600`, `out_base_r6144` results,
   fill the before table (ms, ratio to dense, ratio to d x dense) and split the floor.
2. Implement in order of measured cost (design direction above), one snapshot per kernel edit, A/B on Sol s5l24,
   rand0.1/0.2/0.3 at 9600:73419 and the 6 s point; then nightly sparse tests on device (`run767.sh <snap> pytest ...`).
3. Deliver: commit on the branch, `ttp checks`, slop, ponytail review, `ttp push --own --detach`, draft PR to main via
   `ttp gh-queue` (build command `./build_metal.sh --enable-ccache`), ltx-rt landing follow-up spec. #768: go/no-go.
