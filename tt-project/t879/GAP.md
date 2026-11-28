# Gap table: our clip times against NVIDIA's 3.7 s, and what each cut closes

Task #879, written 2026-11-27 16:45 PST from this project's records. Corrected and updated by task #899,
2026-11-27 18:15 PST: the NVIDIA row is rewritten from the repo and the paper (it is a Sol run, not a VSA
run), NVIDIA's settings are set beside ours (section 9), the results of tasks 847, 863, 864, 865, 869, 873
and 874 are in, every open cut has an owner task and a state (message id 1281), and the stack is re-run with
a corrected low-res term (section 4). No new measurement.
This table ranks; it drops and closes nothing. A line the user ordered is ended only by the user.

"Measured" names the task and job. "Estimated" says how. "≤" is a ceiling: the most a cut can give if all
of its bucket goes away. `SANA/` is `tt-project/state/runs/3048/src/sana/models/minimax_h3/`, our copy of
NVIDIA's repo. `paper` is `/home/smarton/fasth3/data/t775/web/solh3.txt` (arXiv 2609.35110).

## Answer

- **Gap today, 10 s clip at 1344x768, 10Eros-Max, 4x8 Blackhole Galaxy:** served dense at 8 forwards 16.9 s;
  with Sol 13.15 s. NVIDIA: 3.73 s. Gap 9.4 s (3.5x).
- **NVIDIA's 3.73 s is a 4-forward Sol run, not a VSA run.** It is full H3 with the FastH3 Preview v1
  `dense-datafree` adapter (trained with dense attention), four forwards, Sol attention applied at run time
  (tau 1.0, first forward dense, blocks 0-1 dense, prefix sinks, pooled term on), BF16 compute, on 8 B300
  (section 8, with cites). Trained VSA at 90% is stage 1 of NVIDIA's other, two-stage pipeline at 672x384.
- **Like for like:** we have run the same adapter file with Sol: 8.87 s (#790, blx04 job 840, busy host).
  Gap 5.1 s (2.4x). Our fastest 4-forward rows use 10Eros-Max, a different, pruned checkpoint: 7.50 s (gap
  3.8 s, 2.0x), and 6.13 s with the first 2 forwards low-res (gap 2.4 s, 1.6x).
- **Biggest cuts, seconds per 10 s clip at 8 forwards:** 4 forwards instead of 8: 5.7 s. Low-res first
  steps: 1.4 s (first 2) to 3.0 s (first 4). Non-attention matmuls (#769): 1.2-1.4 s. 10% kept: 1.0 s.
- **Where the stack ends (10Eros-Max):** at 8 forwards 13.15 s today, 11.0 s with the work in flight, 8.9 s
  with every sized ceiling in full (7.6 s with the first 4 forwards low-res). At 4 forwards 7.50 s today,
  6.4 s in flight, 5.2 s with every ceiling; with the first 2 forwards low-res 6.13, 5.4 and 4.7 s.
- **Gap left:** 0.7-1.0 s at 4 forwards at the very best, 3.4-4.6 s at 8 forwards with low-res first steps (5.1 s without). No stack on record
  reaches 3.7 s. The pieces with no cut on record are the non-attention work of a step (570 ms a full-res
  step after the matmul landings) and the VAE decode's device part (0.81 s).

## 1. Start rows

### T1: 10 s clip (243 frames), 1344x768, 10Eros-Max

| Row | Forwards | ms a step | Clip s | Gap to 3.73 s | Source |
|---|---|---|---|---|---|
| NVIDIA Sol-H3, 8 B300: full H3 + FastH3 `dense-datafree` adapter, Sol attention | 4 | not on record | 3.732 | - | `SANA/Sol-H3/README.md:28`, table at `:47-57`; section 8 |
| Dense, as sulphur serves | 8 | 1873-1888 | 16.9 (16.80 / 17.04) | 13.2 s, 4.5x | measured, #764, blx04 job 685 |
| Sol (`H3_SOL_ATTN=1`, all 8 forwards sparse) | 8 | 1414 | 13.15 (13.10 / 13.20) | 9.4 s, 3.5x | measured, #764, blx04 job 685 |
| Sol, quiet exabox node | 8 | 1419 | 13.22 | 9.5 s | measured, #832, exabox job 241550 |
| Dense | 4 | 1886 | 10.05 (VAE 1.95 s on a busy host) | 6.3 s, 2.7x | measured, #793, blx04 job 730 |
| Dense, second clip of the job | 4 | 1875 | 9.42 | 5.7 s, 2.5x | measured, #864, blx04 job 894 (9.29 in #790 job 826) |
| Sol, all 4 sparse | 4 | 1418 | 7.50 | 3.8 s, 2.0x | measured, #832, exabox job 241550 |
| Sol, all 4 sparse, busy blx04 | 4 | 1426 | 8.09 | 4.4 s | measured, #793, blx04 job 811 |
| Sol with NVIDIA's policy (first forward dense, 2 dense layers), busy blx04 | 4 | 1880 first, 1425 later | 8.66 (7.96-9.39; VAE 2.07) | 4.9 s, 2.3x | measured, #793, blx04 job 811 |
| Sol + first 2 forwards at 896x512 | 4 | 623 low, 1410 full | 6.13 | 2.4 s, 1.6x | measured, #832, exabox job 241550 |

### T1b: the same clip on full H3 with a 4-step adapter (4 forwards)

| Row | ms a step | Clip s | Gap to 3.73 s | Source |
|---|---|---|---|---|
| FastH3 Preview `dense-datafree`, dense | 2329 first, 2245 later | 11.27 | 7.5 s, 3.0x | measured, #790, blx04 job 789 |
| **FastH3 Preview `dense-datafree` + Sol, all 4 sparse: the like-for-like of NVIDIA's run** | 1706 first, 1586 later | 8.87 (VAE 1.93, 1.37-2.94: busy host) | 5.1 s, 2.4x | measured, #790, blx04 job 840; clips are 'pre-fix: speed only', no quality verdict |
| The same with NVIDIA's policy (first forward dense, 2 dense layers) | - | about 9.6 on the same busy host, about 8.9 on a quiet one | 5.1-5.9 s | estimated: 8.87 + 0.62 (first forward 2329 against 1706 ms) + 0.08 (dense layers, arithmetic); not run |
| LightX2V v1.3, dense | 2233 | 12.21 | 8.5 s, 3.3x | measured, #793, blx04 job 769 |
| LightX2V v1.3 + Sol, NVIDIA's policy | 2230 first, 1567 later | 9.85 (8.79-10.12; VAE 2.49) | 6.1 s, 2.6x | measured, #793, blx04 job 769 |

Full H3 with an adapter steps slower than 10Eros-Max (1586 against 1418 ms sparse, 2245 against 1886 dense):
the ring attention matmuls run at LoFi only for pruned checkpoints such as 10Eros-Max
(`tt-project/t790/NOTES.md:184-186`). LoFi on full H3 is not measured (section 9, arm 2).

Reconcile (per-step x steps + stages = clip):

- Dense, 8 forwards: 8 x 1.88 + preamble 0.1 + VAE 1.36 + other 0.3 = 16.8 s against 16.80 / 17.04. Residue 0.0-0.2 s
  (the two repeats differ by 0.24 s).
- Sol, 8 forwards: 8 x 1.414 + 0.1 + VAE 1.355 + other 0.35 = 13.12 s against 13.15. Residue 0.03 s.
- Sol, 4 forwards: encoder 0.194 + start 0.134 + 4 x 1.418 + tail 0.018 + audio 0.057 + VAE 1.384 + gaps 0.043
  = 7.502 s against 7.498. Residue 0.00 s. Stages outside the steps: 1.83 s.
- End row, Sol + low-res, 4 forwards: encoder 0.204 + start 0.192 + 2 x 0.623 + switch 0.150 + 2 x 1.410 + tail 0.014
  + audio 0.056 + VAE 1.398 + gaps 0.050 = 6.130 s against 6.129. Residue 0.00 s.
- Dense, 4 forwards, job 894: text 0.369 + between stages 0.040 + denoise 7.666 + audio 0.057 + VAE 1.288 =
  9.420 s against 9.420. Denoise 7.666 = set-up 0.132 + 4 x 1.875 + 0.034. VAE 1.288 = device 0.813 + readback
  0.091 + readback wait 0.238 + joining 0.013 + host prep, upload and tiling 0.111 + unnamed 0.007 + outside the
  profile 0.015.
- Sol with NVIDIA's policy, job 811: 1.88 + 3 x 1.425 + VAE 2.07 = 8.225; the other 0.435 s of the 8.66 s is
  text, start, audio and gaps, by difference (the record gives no split).
- FastH3 Preview + Sol, job 840: text 0.362 + denoise 6.490 + VAE 1.930 + audio 0.057 + other 0.058 = 8.897 s
  against the 8.874 median. Residue -0.02 s (medians of parts). Denoise 6.490 = 1.706 + 3 x 1.5855 + 0.027.
- FastH3 Preview dense to Sol: denoise fell 2.58 s (9.069 to 6.490; the forwards alone: 0.62 first + 3 x 0.66 later = 2.60); the clip gains 2.39 s
  because text encode ran 0.16 s slower in the Sol job (0.201 to 0.362, busy host).
- LightX2V + Sol, job 769: 2.23 + 3 x 1.567 + VAE 2.49 = 9.42; the other 0.43 s is by difference.
- `fasth3-reconcile` on dense to Sol (8 forwards) and on Sol 8 to 4 forwards: both pass within 0.1 s
  (`reconcile.txt`).

The Sol step is 1414 ms = 50 sparse calls x 13.21 ms (660 ms) + about 754 ms outside the sparse op (#840 run
3206; #872 settled 50 calls a step, not 48).

### T2: 6 s clip (158 frames), 8 forwards, 10Eros-Max v1.0 (#807, blx04 jobs 803/805/807, medians of 5 seeds)

| Row | Dense forwards | ms a sparse step | Clip s | Step gain | Clip gain | VBench (#867) |
|---|---|---|---|---|---|---|
| Dense | 8 | 1049 (dense) | 9.85 | - | - | reference |
| d1 (plain Sol, 1 dense) | 1 | 772 | 7.79 | 1.36x | 1.26x | pass |
| card13 (about 21% kept, start at 0.2) | 2 | 751 | 7.92 | 1.40x | 1.24x | pass |
| c@1.68 (13% kept) | 2 | 715 | 7.66 | 1.47x | 1.29x | motion smoothness lower by 0.0005-0.0008 |
| c@1.97 (10% kept) | 2 | 699 | 7.77 | 1.50x | 1.27x | motion smoothness lower |
| wf10 (10%, no dense forward) | 0 | 751 | 7.72 | 1.40x | 1.28x | motion smoothness lower |
| c@1.68, 4 forwards | 1 | 715 | 4.44 | 1.47x | 1.31x against dense at 4 forwards (5.83) | pass |
| card13 with 3 dense steps (#863's audio preset, jobs 883/890) | 3 | 751 | 8.39 | 1.39x (1047 against 751) | - | audio level within 1.0 LU of dense; not scored on VBench |

NVIDIA has no 6 s number on record, so T2 has no target line.

Reconcile:

- Dense: text and preamble 0.315 + 8 x 1.049 + after denoise 1.149 = 9.86 s against 9.85. Residue 0.01 s.
- c@1.68 (end row at 8 forwards): 0.324 + 2 dense x 1.05 + 6 x 0.715 + after 0.969 = 7.68 s against 7.66. Residue
  0.02 s (medians of parts).
- #863's 3-dense preset: set-up 0.217 + 8 steps 6.986 + tail 0.020 + decode 1.159 + hook 0.007 = 8.389 s against
  8.389. Residue under 0.001 s.
- `fasth3-reconcile` dense to c@1.68 with only the later forwards changed: the forwards explain 2.01 s of the
  2.19 s; the other 0.18 s is the after-denoise part (1.15 to 0.97 s), which moves with host load (0.92-1.39 s
  across arms). Named, not a gain.

**Why the clip gains 1.24-1.29x when the step gains 1.40-1.50x.** Of the 7.66 s clip, 3.4 s does not get
faster: text and preamble 0.32 s, the 2 dense forwards 2.10 s, after denoise 0.97 s. Only 6 of 8 forwards
are sparse. With all 8 sparse at 715 ms the clip would be about 7.2 s (1.37x), still under the step gain
because 1.3 s of stages stay.

## 2. One row per cut

Counts: T1 at 8 forwards = 400 sparse calls a clip (50 a step), at 4 forwards 200. T2 = the 7.66 s row: 6
sparse forwards (300 sparse calls) and 2 dense. T2 kernel numbers have no 6 s profile: they are the T1 per-call
saving x 0.54 (the 6 s over 10 s sparse step time, #764) x 300 calls, so all estimated.

State is one of: measured on ltx-rt (with its commit); in review; running; queued; none (no owner task yet:
task #907 gives each such row an owner).

### Kernel cuts (inside the sparse attention call)

| Cut | ms a call | ms a step | T1 s, 8 f | T1 s, 4 f | T2 s | Kind | Owner task | State | Overlap | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| A: main's #66705 on ltx-rt | 1.43 | 72 | 0.57 | 0.29 | 0.23 | measured (13.21 against 11.78 ms a call) | #871 (review #889) | queued; commit 3ddf0a0443e picked on 98bac7b10f3, no device numbers yet | none | #840 run 3206, #872 |
| A2: row-max cut | 0.17 | 9 | 0.07 | 0.03 | 0.03 | measured (11.78 against 11.61) | #871 | queued; commit ee405fbbaf9 | none | #840, #767 |
| Cross-chip row-block swap (already on in the kernel) | 0.65 net (costs 0.11, buys 0.77) | 31 | 0.25 already in the start rows | 0.13 | - | measured: swap on 11.612, off 12.262 ms a call (blx04 job 897); 11.645 against 12.291 (exabox job 242186) | #873, done | measured; not a new cut | - | #873 |
| Mask reuse as #773 tested it (host pre-pass skipped) | 0 | 0 at 10 s, 13 at 6 s | 0 | 0 | 0.08 | measured | - | no-go at 10 s; notes only | inside the plan cache row | #773 |
| Plan cache inside the op (unit tables 1.13 + step plan 0.39) | ≤1.52 | ≤76 | ≤0.53 (350 reuse calls) | ≤0.23 | ≤0.21 | estimated ceiling | #901; A/B of held masks #890 | running (coding); #890 queued. Needs masks held across steps, 34 MB DRAM a chip; quality not shown. #891 (running) checks that the 1.01 ms unit-table wait is planning, not transfer | holds D's pre-pass part | #872 CUTS.md |
| C1: member tables, a cheaper build in the compute kernel | 0.2-0.4 | 10-20 | 0.08-0.16 | 0.04-0.08 | 0.03-0.06 | CPU model (#874) | #904 | running. No table is built twice in a call, so 'build once' removes nothing (#879's ≤0.77 is withdrawn). Building in the reader instead: up to 0.70 ms a call (0.28 s at 8 f), 3 agent-days, no owner | none | #874, `tt-project/t874/MESSAGE.md` |
| D: wait for K/Q: start each core on its home rows before the swap lands (dropped by the user) | ≤0.014 (was ≤0.11) | ≤0.7 (was ≤5.5) | ≤0.005 (was ≤0.04) | ≤0.003 (was ≤0.02) | ≤0.002 (was ≤0.02) | measured ceiling: the K/Q wait before a core's first step of the call, 0.014 ms a call, 0.005 s a clip at 350 sparse calls (#912, exabox job 242395, ltx-rt d7b4928b5ca, real Sol mask sol:s5l24); before: the swap's whole cost, #873 | #892; #912 (measured); marks #891 | dropped by the user, message id 1320, 2026-11-27: "yes, drop the swap-overlap cut (0.04 s a clip); put that effort on the K/Q wait and the uneven core/chip load". Not built. The effort moves to the K/Q wait (#926) and to B2 (#905). Earlier finding, kept: the 0.97 ms K/Q wait and the 1.01 ms unit-table wait do not change with the swap off, so #840's 1.40 ms for the swap was wrong and #879's ≤0.72 is withdrawn. #912 split the K/Q wait (see the K/Q wait row in section 3) | - | #873 exabox job 242186, blx04 job 897; #912 `tt-project/t912/ANSWER.md` section 1 |
| D: pre-pass part | ≤0.69 | ≤35 | 0 extra | 0 extra | 0 extra | estimated ceiling | #901 | same time as the plan cache's 1.13: counted once, there | plan cache | #872 |
| B1: step-aware cost in today's planner | 0 | 0 | 0 | 0 | 0 | CPU model (-0.49 ms a call over 10 masks; 0.00 on the profiled mask) | #874, done | saves nothing | - | #874 |
| B2: deal a head's work evenly per K/V piece | 0.26 median, 0.76 mean (bound 0.97) | 13-38 | 0.10-0.31 | 0.05-0.15 | 0.04-0.12 | CPU model; most of the mean comes from one unverified mask | #905 | running: checks the load model on a device first. #879's ≤1.68 is withdrawn | not added in the stack's third row | #874 |
| E: first stage of each step | ≤1.81 | ≤91 | ≤0.72 | ≤0.36 | ≤0.29 | estimated (#840) | none | blocked: L1. Each core must hold 20 units and holds 11 (613,332 B short); the layout that fits models slower | not added in the stack's third row | #840, #820, #837 |
| F: do not stream unused K/V pieces | ≤0.25 | ≤12 | ≤0.10 | ≤0.05 | ≤0.04 | estimated ceiling | none | sized only | none | #872 |
| 13% kept (c@1.68) | about 1.96 | about 98 | about 0.79 | about 0.39 | 0.26 measured (7.92 to 7.66) | T1 estimated: the 10% row x 57/73 (the 6 s step savings) | none (the fallback of #900) | `H3_SOL_TAU` on ltx-rt (577d5aaaa5a), off by default; 8 f: motion a narrow miss; 4 f: pass | 10% row: pick one | #807, #867 |
| 10% kept (Sol thinned, c@1.97) | 2.51 | 126 | 1.00 | 0.50 | 0.10 by steps (715 to 699 ms x 6); clip measured +0.11 s, in the after-denoise spread | measured a call on main's kernels (11.65 to 9.14 ms); T2 step measured | #900 | running: 10 s clips, step times, verdict. 6 s verdicts: 8 f motion lower; 4 f pass | 13% row: pick one. Planning ceilings above were profiled at 20.5% kept | #869 exabox job 242165; #807, #867 |
| Pooled term off, at 10% kept | 0.85 | 42 | 0.34 | 0.17 | 0.14 | measured a call (9.14 to 8.29 ms); a quality arm: the ComfyUI node runs 10Eros-Max without it | #900 | running | on top of the 10% row | #869 `tt-project/t869/TABLE.md` |
| VSA cube mask at 10% kept | 2.55 | 128 | 1.02 | 0.51 | about 0.4 against card13; about 0.1 against the 7.66 s row | measured a call on main's kernels (11.65 to 9.10 ms) | #869, done | answered: no. Not faster than Sol at the same kept share (9.10 against 9.14); at 20% slower (14.67 against 11.65). 6-8 agent-days; no pipeline run | not additive with the 10% row | #869 exabox job 242165 |
| VSA at 90% sparsity, trained, with gates (NVIDIA's Spark stage 1; the FastH3 `vsa-*` adapters) | 10.9 a call (10.3-11.5), against 13.21 | 111 (82-140) | 0.89 | 0.44 | - | call measured; gate path +1 to 2 ms assumed (#869's 48-call model) | none | no runs: stopped by the user (message id 1212). 12-14 agent-days and a VSA-trained checkpoint; fits if DRAM has 963 MB a chip for the gates (not checked) | slower than Sol at 10% kept (9.14) | #869 `TABLE.md:60,145` |

Buckets these cuts come out of (ms a call on ltx-rt f5a3c0431f34, real Sol mask, #840 as corrected by #868):
compute 7.56, ring K/V 0.002, mask pass 2.34, sync waits 2.92, rest 0.39 = 13.21 unprofiled. Profiler's own
cost 0.31 (profiled total 13.53).

- **Mask pass, 2.34 ms a call = 117 ms a step = 0.94 s a clip.** A bucket, not a cut: its cuts are the plan
  cache (≤1.52) and C1 (0.2-0.4).
- **Sync waits, 2.92 ms a call = 146 ms a step = 1.17 s a clip.** Its sized cuts are B2 (0.26-0.76, model), F
  (≤0.25); D was dropped by the user (message id 1320; its ceiling is ≤0.014, #912). The K/Q wait in it
  (0.97 ms a call = 0.39 s a clip at 8 forwards) was split by #912 (exabox job 242395, node bh-glx-120-a06u08,
  19:14-19:24 PST 11-27, ltx-rt d7b4928b5ca, real Sol mask sol:s5l24; 350 sparse calls a 10 s clip). Whole wait:
  1.064 ms a call profiled, 53.2 ms a step, 0.37 s a clip. Parts: K wait in lock step inside a ring iteration
  (347 steps a call) 0.768 ms a call, 0.18-0.27 s a clip: the same time B2's row (#905) aims at, counted there;
  first step of the 15 later ring iterations 0.250 ms a call, ≤0.09 s a clip (ceiling 0.05-0.09 s; sized only,
  the K stream starts only after the plan; no cut on record); before a core's first step of the call 0.014 ms
  a call, 0.005 s a clip (row D, dropped); Q wait 0.006 ms a call, 0.002 s a clip; the split's own clock reads
  0.027 ms a call (profiler overhead); ring shard arrival 0.002 ms a call (nothing waits on it). #873 showed the
  swap does not cause it. Owner of the K/Q wait: #926 (per-head planning and exit tuning, running) with #912
  (measured).
- **Compute, 7.56 ms a call = 3.0 s a clip.** A takes it to main's 6.12. More sparsity takes about 2.5 more at
  10% kept. No other cut on record.
- Looked at and not recommended (#872): a sparse ring saves ≤0.55 ms a call (≤0.21 s a clip); head-parallel is
  1.0-3.8 ms a call slower.

ab-check, each bucket beside the earlier A/B of the same stage (`reconcile.txt`):

| Bucket | Profile | Earlier A/B | Check |
|---|---|---|---|
| Mask pass (op's own planning: unit-table wait, step plan, member tables) | 2.34 ms x 50 = 117 ms a step | #773: skipping the host pre-pass saved 0 ms a step at 10 s, 13 at 6 s | flagged, and reconciled by #872: both right. #773 skipped only the host pre-pass; the op plans from the mask on every call. 27-30 ms a step at 10 s is still unexplained |
| A2, row-max cut | 0.17 ms x 50 = 8.5 ms a step | #767: 1.0-1.3% of the call on the real mask = 7-9 ms a step | agrees |
| 10% kept | 2.51 ms x 50 = 126 ms a step | #807: 73 ms a step at 6 s, x 1.86 = 136 at 10 s; #777 estimated the most any mask can save at 146 | agrees |
| A, main's #66705 | 1.43 ms x 50 = 72 ms a step | none on record (#764 timed three earlier follow-ups: 1770 to 1414 ms a step) | #871's device check is the first A/B |
| Cross-chip swap, as #840 named it (wait on the swap) | 1.40 ms x 50 = 70 ms a step | #873: turning the swap off costs 0.65 ms a call (saves -31 ms a step) | flagged (a 101 ms gap), and reconciled by #873's profile: #840's number is wrong. The swap costs 0.11 ms a call (row copy and sort) and buys 0.77; the waits #840 put on it stay with the swap off |
| Cross-chip swap, cost part (row copy and sort on the balance core) | 0.11 ms x 50 = 5.5 ms a step | #873: the same A/B bounds what overlapping compute with the swap can save at 5.5 ms a step | agrees |
| Sync waits | 2.92 ms x 50 = 146 ms a step | #873 (swap off): the 0.97 ms K/Q wait and the 1.01 ms unit-table wait unchanged. #794/#811 barrier fix: no change; #820/#837 one K/V pass: about 0.4 ms a call, shelved | no A/B removes them yet; #891 marks the balance kernel |
| Pooled term | 0.85 ms x 50 = 42 ms a step | none on record | #900 is the first A/B |
| B2, C1 | CPU model: 13-38 and 10-20 ms a step | none on record | #905 and #904 measure them |
| Small kernels of a block (norm kernels 44.7, head split and merge 15.4, gathers 11.4) | 71.4 ms a step (#847, exabox job 242118; block call 44.63 ms profiled, 44.98 unprofiled) | no A/B on record. #775's profile of the same ops: 79 ms a step (RMS norm 52, heads 17, gather 10) | two profiles agree within 8 ms; nothing built, so no A/B |
| AdaLN table write after a schedule switch | old writer 0.59-1.55 s, new 0.13-0.14 s (#865, blx04 jobs 891, 898) | #851: 0.37-1.29 s on served requests | agrees |
| Clip join (the decode profile's blend phase) | 0.012-0.013 s new against 0.025-0.043 s old, warm (#864 job 894) | t851: 0.05 s to seconds with host memory state and load | agrees: the old code's first 10 s decode took 4.02 s |
| Profiler | 0.31 ms a call | - | its own bucket; real buckets sum to the unprofiled 13.21 |

### Pipeline cuts (outside the sparse call)

| Cut | ms a step | Count | T1 s, 8 f | T1 s, 4 f | T2 s | Kind | Owner task | State | Overlap | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| Sol itself (dense to sparse) | 472 | 8 | 3.75 (16.9 to 13.15) | 2.5 (10.05 to 7.50, two hosts) | 2.19 (9.85 to 7.66) | measured | #880 (ship the preset) | measured on ltx-rt (577d5aaaa5a), switch off by default; #880 queued | already in the start rows | #764 job 685; #807 |
| 4 forwards instead of 8 | 1418 | 4 fewer | 5.72 (13.22 to 7.50) | - | 3.22 (7.66 to 4.44) | measured | #893 (verdict of 10Eros-Max at 4 against 8 forwards, 5 seeds) | queued. Runs today (a step-count setting). The 10Eros-Max card says 8-12 steps. Card-backed 4-step models: FastH3 Preview 8.87 s, LightX2V 9.85 s with Sol | halves every per-step cut | #832 job 241550; #807 |
| Low-res first steps, 896x512 | 790 a low step, less 0.21 s once | 2 or 4 | 1.42 (first 2); 2.98 (first 4) | 1.37 (first 2) | 0.63 (first 2) and 0.97 (first 3) measured at 4 forwards; 8 forwards not measured | measured | #875 (5-seed verdicts); #884 (on by default where it passed) | measured on ltx-rt (3f6678aa7ed), off by default; #875 running, #884 queued. Quality: passes at 6 s (5 seeds); 10 s at 4 f fine on 1 seed; 10 s at 8 f flagged (green flare, 1 seed) | a low-res step runs dense (01d92f5536d): it keeps 0.44 of the non-attention cuts and none of the sparse-call cuts | #832 jobs 241550, 241788 |
| Sparse attention on the low-res steps | not measured | 2 or 4 | about 0.1 a low-res step | same | - | estimated (Sol's share of a dense step x the 623 ms low step); a quality question too: NVIDIA keeps its first forward dense | none | not sized | acts only with the row above | this table |
| Low-res first steps, 672x384 (#808, dense) | - | 2 or 5 | not run | not run | 1.4 (2 low) and 3.7 (5 low), estimated steady by #866's note; measured 0.97 and 1.97 | measured, corrected | none | does not pass quality | same switch | #808 jobs 804, 820; t851 note |
| Non-attention matmuls (balanced pins, FF up and to_qkv LoFi) | 173 on exabox, about 154 at blx04 speed | 8 | 1.39 (about 1.23 at blx04 speed) | 0.69 (about 0.62) | 1.19 (about 1.06) | measured on dense steps; assumed the same on sparse steps (the ops are outside the sparse call) | #857 (landing) | queued; picks done at 676427bc1ad; quality passed (5 seeds) | to_out row below not timed together | #769 run 3171 |
| to_out by rows | 30 | 8 | 0.24 | 0.12 | about 0.13 | measured at 10 s; T2 estimated x 0.54 | #809 (review of #791) | queued (needs #857); on its branch, not landed | see above | #791 |
| Ring attention matmuls at LoFi on full H3 (FastH3 Preview, LightX2V) | up to 161-172 sparse, 359 dense | 4 | 0 on 10Eros-Max (already LoFi, 837397d5d01) | 0 on 10Eros-Max; up to 0.7 on the FastH3 row | - | estimated: the whole step gap between FastH3 Preview and 10Eros-Max; `MINIMAX_H3_SDPA_MM_FIDELITY` on full H3 was never run | none | proposed (section 9, arm 2); needs a quality look | only the full-H3 rows | `tt-project/t790/NOTES.md:159-160,184-186` |
| FF up (#806's profile) | about 1 of 187 | 8 | 0.01 | 0.00 | 0.00 | measured | - | no change proposed | - | #806 run 3143 |
| Small kernels of a block (norm 44.7, head split and merge 15.4, gathers 11.4) | 71.4 | 8 | 0.57 | 0.29 | not profiled | profiled; residual add and modulation are already inside other kernels | #847, done | nothing built: no single fold reaches the stop check's 37.5 ms a step | inside the row below | #847 run 3241, exabox job 242118 |
| What is left outside attention | about 570 of 754 | 8 | 4.6 s with no cut on record | 2.3 | - | from #775's split | none | parts: matmuls 527 before the #769 cut (FF up 189, to_qkv 144, to_out 107, FF down 87), small kernels 71-79, small matmul 14, idle 20-30, unattributed 60-80. #775 guessed 0.3 s more from matmuls at 4 forwards | - | #775, t765, #847 |
| Step cache | - | - | open: not measured on an 8- or 4-forward model | open | open | - | #774 | queued. Standard H3, 50 steps, 6 s: 60.65 to 32.56 s at the mildest setting, no quality verdict | - | #774 run 3179 |
| Dense steps for audio level (#863's preset: 3 dense steps, tau 1.13, no dense layers, sinks on) | +472 a dense step at 10 s, +296 at 6 s | 3 at 8 f | costs 1.42 against all sparse, 0.47 against the card's 2 dense (arithmetic; 10 s not run) | - | costs 0.30 against 2 dense steps, measured (denoise 6.686 to 6.986 s) | measured at 6 s: sound events within 1.0 LU of dense (card13: -2.9 / -7.4 LU), speech and music within 0.2 LU on 8 of 8 | #880 (ship); #902 (3 and 4 dense steps on more sound-event prompts) | #880 queued; #902 running. The schedule switches `H3_SOL_DENSE_STEPS` and `H3_SOL_DENSE_LAYERS` (333b1638c2b) are on task branches, not on ltx-rt | sets how many steps the sparse cuts act on | #863 run 3236, blx04 jobs 883, 890 |
| NVIDIA's policy: first forward dense, blocks 0-1 dense | +440 once (10Eros-Max), +623 once (FastH3 Preview) | 1 | - | costs 0.44 measured (first forward 1.88 against 1.44 s) plus 0.06 for the 2 dense layers (arithmetic) | - | measured, #793 job 811; the dense layers are not measured apart | #880 lands the switches | same branch as the row above | the other direction of the sparse cuts | #793 `tt-project/t793/NOTES.md:36` |
| VAE decode | - | 1 | today 1.26-1.38 s: device 0.81, readback wait 0.24, host prep, upload and tiling 0.11, readback 0.09, joining 0.01 (job 894). Sized: 0.3 s likely (#775: 0.1-0.6); the readback wait is 0.18-0.42 s | same | today 0.79-0.86 s | measured; the 0.3 is an estimate | #894 (size the gap); #903 (readback wait) | #894 running, #903 queued. Assembly beside decode is measured on ltx-rt (db64696263a, 0.06 s). NVIDIA's 0.36 s is its 5 s clip (`paper:246-257`); it gives no 10 s figure. About 0.70 s if it scales with frames (assumption), so we are about 0.6 s apart, not 1.0 | - | #864 job 894, #792, #824, t851 |
| Clip join | - | 1 | 0.014 steady (decode 1.274 to 1.260 s); under host load 3.98 to 0.15 s, about 0.5 s a served request | same | 0.015 (0.806 to 0.791 s); under load 3.04 to 0.09 s | measured; all 22 decodes identical to the old joining | #897 (fix), #898 (re-review) | in review: code 1cdb067a3e4 is not on ltx-rt; review #888 failed on one code finding | inside VAE decode | #864 run 3244, blx04 jobs 888, 894 |
| Set-up and AdaLN tables | - | - | 0 on a steady clip | 0 | 0 | measured | #865, done | measured on ltx-rt (d7b4928b5ca): table write after a schedule switch 0.77-0.86 to 0.15-0.22 s, first step of the clip 2.91 to 2.26 s (blx04 jobs 891, 898). 0.27-0.64 s on a request after a switch (55 of 506 served) | - | #865 |
| ref2va set-up | - | 1 a ref2va request | 0 (t2v) | 0 | 0 | measured: 0.63 s of host time in the token refiner per ref2va request (of 0.88-0.99 s set-up) | #906 | queued (starts when #895 lands) | - | #865 |
| Preamble, text, audio, gaps | - | 1 | today 0.45 s; cut about 0.1 (#775 guess) | same | same | estimated | none | sized only | - | #832 job 241550, #775 |
| Warm-up | - | - | 0 on a steady clip (the first clip compiles for about 60 s) | 0 | 0 | measured | - | - | - | #832 |

## 3. Ranked by seconds per clip on T1 (10 s, from the 13.15 s Sol row)

| Rank | Cut | Seconds at 8 f | Seconds at 4 f | Kind | Owner task | State |
|---|---|---|---|---|---|---|
| 1 | 4 forwards instead of 8 | 5.7 | - | measured | #893 | queued; runs today, verdict missing |
| 2 | Low-res first steps at 896x512 | 1.4 (first 2), 3.0 (first 4) | 1.37 | measured | #875, #884 | on ltx-rt 3f6678aa7ed, off; #875 running, #884 queued |
| 3 | Non-attention matmuls (#769) | 1.2-1.4 | 0.6-0.7 | measured on dense steps | #857 | queued (landing) |
| 4 | 10% kept (Sol thinned) | 1.0; pooled term off 0.34 more | 0.5; 0.17 more | measured a call | #900 | running |
| 5 | Planning cuts: plan cache ≤0.53 + C1 0.08-0.16 + D ≤0.04 | ≤0.73 | ≤0.33 | ceilings and a model | #901, #904, #892 | running, running, queued |
| 6 | E, first stage of each step | ≤0.72 | ≤0.36 | estimate | none | blocked on L1 |
| 7 | VAE decode down to about 0.70 s | 0.6 (0.3 sized; readback wait 0.18-0.42) | same | gap and estimates | #894, #903 | running, queued |
| 8 | A + A2 | 0.64 | 0.32 | measured | #871 | queued |
| 9 | Small kernels of a block | 0.57 | 0.29 | profiled | none (#847 done) | nothing built: no fold is large enough |
| 10 | B2, even deal per K/V piece | 0.10-0.31 | 0.05-0.15 | model | #905 | running |
| 11 | to_out by rows | 0.24 | 0.12 | measured | #809 | queued |
| 12 | F ≤0.10; preamble 0.1; sparse low-res steps about 0.1 a step; clip join 0.014; mask reuse 0; B1 0 | ≤0.5 together | ≤0.4 | mixed | none; clip join #897 | sized only; clip join in review |
| - | Not on a steady t2v clip: AdaLN write after a switch 0.27-0.64 s a request; ref2va set-up 0.63 s a ref2va request; clip join under host load about 0.5 s | 0 | 0 | measured | #865 done; #906; #897 | on ltx-rt d7b4928b5ca; queued; in review |
| - | Step cache | open | open | - | #774 | queued |
| - | No cut on record: non-attention work left after rank 3 (570 ms a step, the small kernels inside it) | 4.6 | 2.3 | from #775's split | none | - |
| - | K/Q wait (0.97 ms a call; #912 measured 1.064 profiled, 53.2 ms a step, 0.37 s a clip at 350 calls) split: 0.18-0.27 s inside B2's row (#905), counted there; ≤0.09 s at ring iteration starts (sized only, no cut on record); 0.005 s before a core's first step (row D, dropped by the user, message id 1320); the rest is Q wait 0.002 s and the split's own clock reads. No cut on record: VAE device part (0.81 s) | 0.39 (K/Q wait, old count at 400 calls; totals not changed); 0.81 | 0.19; 0.81 | measured buckets; K/Q split measured by #912 (exabox job 242395, 19:14-19:24 PST 11-27) | K/Q wait: #926 (per-head planning and exit tuning, running) with #912 (measured; #891 marks); VAE: #894 | running |

Settings that go the other way: #863's 3 dense steps for audio level cost 1.4 s at 8 forwards against all
sparse; NVIDIA's own policy (first forward dense, 2 dense layers) costs 0.5 s at 4 forwards on 10Eros-Max.

## 4. The stack, no double counting

Model (`tt-project/t899/stack.py`): clip = stages + dense steps x dense step + sparse steps x sparse step +
low-res steps x low step + 0.21 s for the switch. It reproduces the five measured rows within 0.05 s.

What #899 changed in the model. A low-res first step runs dense on ltx-rt, so it takes none of the cuts inside
the sparse call, only 0.44 of the non-attention cuts (#879's model gave it 0.44 of every cut, which overstated
the low-res columns: its 4 f low-res best case was 4.2 s, now 4.7 s). Dense steps are their own term. The plan
cache does not act on a clip's first sparse step. D fell from ≤36 to ≤5.5 ms a step (#873), C from ≤39 to
≤20 (#874), B from ≤84 to 38 modelled (#874).

| Stage | Sparse step | Dense step | Low step | Stages | 8 f | 8 f, first 2 low | 8 f, first 4 low | 8 f, 3 dense (#863) | 4 f | 4 f, NVIDIA's policy | 4 f, first 2 low |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Landed today (switches on ltx-rt, off by default) | 1414 ms | 1886 | 623 | 1.83 s | 13.15 measured | 11.80 measured | 10.24 measured | 14.6 | 7.50 measured | 8.0 (8.66 measured on busy blx04 with VAE 2.07) | 6.13 measured |
| + in flight: A + A2 (80), matmuls #769 (154), to_out rows (30), clip join (0.014 s) | 1150 ms | 1702 | 542 | 1.82 s | 11.0 | 10.0 | 8.8 | 12.7 | 6.4 | 7.0 | 5.4 |
| + sized only, every ceiling in full: plan cache (76), C1 (20), D (5.5), F (12.5), 10% kept (126), VAE 0.3 s | 910 ms | 1702 | 542 | 1.52 s | 8.9 | 8.3 | 7.6 | 11.2 | 5.2 | 6.1 | 4.7 |
| + B2 at its model mean (38) and E (91; blocked) | 781 ms | 1702 | 542 | 1.52 s | 7.8 | 7.6 | 7.1 | 10.6 | 4.7 | 5.8 | 4.4 |

- Rows 2-4 are estimates. Rows 3 and 4 are best cases: ceilings and model figures, summed.
- The same rows for the like-for-like model (FastH3 Preview, NVIDIA's policy, 4 forwards): about 8.9 s today on
  a quiet box, about 7.8 s with A + A2, every sized ceiling of the sparse call and VAE 0.3 s (estimates; the
  matmul cut #769 is not measured on full H3 and is not in this figure).
- Against the 1.55x bar (message id 999), 10 s: today 1886 / 1414 = 1.33x. After A + A2: 1.41x. With C1 and B2
  too: 1.44-1.47x at best, 62-97 ms a step short (#874). The plan cache in full on top: 1.52-1.57x (estimate).
  Sol at 10% kept on main's kernels: 1.55x (#869). The matmul cut speeds the dense step too, so it does not
  move this ratio much.

## 5. The gap left, and what would have to be true

**What NVIDIA's 3.732 s run is** (cites in section 8): full MiniMax-H3 with the FastH3 4-step Preview v1
`dense-datafree` adapter merged, four DiT forwards, one pass at 1344x768 for 243 frames, Sol attention through
cuDNN block-sparse attention (tau 1.0, first forward dense, blocks 0-1 dense, prefix sinks, pooled term on),
BF16 compute, 8 B300 GPUs with INT8 QKV and FP8 output transport, and a sharded, batched, compiled VAE decode.
The timed span is text encode, denoise and video and audio decode, median of 3 requests after 1 warmup.

3.7 s = stages + steps. Per-step budget for a full-res sparse step:

| Setting | Stages | Budget at 4 forwards | Budget at 8 forwards | Our sparse step |
|---|---|---|---|---|
| Stages as today | 1.83 s | 468 ms | 234 ms | 1414 today, 1150 in flight, 910 with every sized ceiling, 781 with B2 and E |
| VAE at its device part alone (0.81 s) | 1.26 s | 611 ms | 306 ms | same |
| VAE at 0.70 s (NVIDIA's 0.36 s x 243/124: assumption) | 1.15 s | 639 ms | 319 ms | same |
| First half of the forwards at 896x512 (0.54 s each after the matmul cut), stages as today | 2.04 s | 288 ms | none: the 4 low-res steps and the stages alone take 4.2 s | same |
| First half at 896x512, VAE 0.3 s faster | 1.74 s | 438 ms | none: 3.9 s | same |
| First half at 896x512, VAE at 0.70 s | 1.36 s | 630 ms | 44 ms | same |

- **No stack on record reaches 3.7 s, at 4 or at 8 forwards.** #879 said 4 forwards could end at 3.5 s. That
  rested on a 0.36 s VAE, which is NVIDIA's 5 s clip, and on sparse-call cuts acting on the low-res steps,
  which run dense.
- **At 4 forwards** the best case is 4.7 s with the first 2 forwards low-res (4.4 s if B2 and E also came in
  full): 0.7-1.0 s short. With a VAE at 0.70 s too: 4.1-4.3 s, 0.3-0.6 s short. The step would have to be
  290-640 ms; our best case is 780-910 ms.
- **At 8 forwards** the best case is 8.3 s with the first 2 forwards low-res and 7.6 s with the first 4 (7.1 s
  with B2 and E): 3.4-4.6 s short.
- **What the missing time is made of** (4 forwards, first 2 low-res, best case 4.4 s): stages 1.52 s (VAE
  1.07), 2 low-res steps 1.08 s, switch 0.21 s, 2 sparse steps 1.56 s (plus 0.08 s on the first of them, which the plan cache does not reach), of which 1.14 s is non-attention work
  with no cut on record. A new cut has to come from there, from the VAE's device part, or from the low-res
  steps.
- A 4-forward run also needs a checkpoint that holds quality at 4 forwards. NVIDIA used one trained for it,
  and we can load the same file.
- How NVIDIA's 3.73 s splits into steps and stages: no cite on record. If its 10 s decode took about 0.7 s and
  text encode 0.1-0.2 s, its four forwards averaged about 0.7 s. That is an assumption and sets no target.

## 6. The three cuts to do next

1. **Settle 4 forwards (#893, queued).** It is the largest cut (5.7 s) and it is what NVIDIA's number uses.
   Needed: a quality verdict of 10Eros-Max at 4 forwards against 8, or a 4-step checkpoint as the served
   model. FastH3 Preview `dense-datafree` is NVIDIA's own choice and loads today (8.87 s with Sol).
2. **Low-res first steps on by default** where the 5-seed check passes (#875 running, #884 queued): 1.4 s at 4
   or 8 forwards, 3.0 s with 4 low-res forwards of 8.
3. **Finish the two landings: matmuls (#857) and A + A2 (#871).** Together 1.9-2.0 s at 8 forwards, about 1.0 s
   at 4. Both are measured and reviewed; both are queued.

Behind those, already owned: 10% kept (#900, running), the plan cache (#901, running), C1 (#904, running), B2
(#905, running), the VAE decode (#894 running, #903 queued, clip join fix #897).

## 7. Where each model stands against 1.55x a sparse step (message id 999)

| Model, clip | Dense ms a step | Sol ms a step | Step ratio | Source |
|---|---|---|---|---|
| 10Eros-Max, 10 s | 1886 | 1414 | 1.33x | #764 job 685 |
| 10Eros-Max, 6 s | 1043 | 762 | 1.37x | #764 job 690 |
| 10Eros-Max v1.0, 6 s, card arms | 1049 | 699-772 | 1.36-1.50x | #807 |
| 10Eros-Max v1.0, 6 s, #863's arms | 1047 | 751 (743 without sinks) | 1.39x | #863 jobs 883, 890 |
| 10Eros-Max, 5 s | - | - | 1.26x | #793 |
| 10Eros-Max fl2v, 6 s | - | - | 1.21x | #793 |
| HyperFlow | - | - | 1.37x t2v, 1.28x fl2v | #772 jobs 720, 723 |
| LightX2V, 10 s | 2233 | 1567 | 1.43x | #793 job 769 |
| LightX2V, 6 s | 1197 | 839 | 1.43x | job 787 |
| LightX2V fl2v, 10 s | 2594 | 1894 | 1.37x | #821 |
| Standard H3, 50 steps, 6 s | 1203 | 850 | 1.42x | job 797 |
| FastH3 Preview, 10 s | 2245 | 1586 | 1.42x | #790 jobs 789, 840 |
| FastH3 Preview, 6 s | 1192 | 822 | 1.45x | #790 jobs 782, 831 |

No model reaches 1.55x. The closest are 10Eros-Max v1.0 at 10% kept (1.50x, motion smoothness lower) and
FastH3 Preview at 6 s (1.45x). NVIDIA's own figure for Sol on HyperFlow is 1.54-1.59x a step.

## 8. NVIDIA's numbers and their sources

Read from the primary sources by task #899 on 2026-11-27. `SANA/` and `paper` are defined at the top.

### What the 3.732 s run is

| Claim | Source |
|---|---|
| 3.732 s: T2V, 243 frames (10 s), 1344x768 at 24 fps, warm pipeline median on 8 B300 | `SANA/Sol-H3/README.md:8-12`, `:28`, table `:47-57` |
| Hardware and method: B300 SXM6 AC; median of three requests after one warmup; same prompt and seed; the time covers text encoding, DiT denoising and video and audio VAE decoding. Not timed: checkpoint load, warmup, MP4 encode | `README.md:32-34`, `:42-45`; `SOURCE_SNAPSHOT.json`; the timed call `h3_runtime/engine.py:421-427` |
| The model: MiniMax-H3 with the FastH3 4-step Preview v1 adapter, file `dense-datafree/adapter_model.safetensors`, merged, alpha 64 | T2V command `README.md:117-123`; `download_checkpoints.py:46-51` (the only adapter file the T2V download fetches); `h3_runtime/lora.py:6-10` ("this delivery accepts the dense-datafree adapter only"); `engine.py:277-281`, `:140` |
| That adapter was trained with dense attention: variant `dense-datafree`, attention "dense", `requires_vsa` false. The `vsa-datafree` and `vsa-synthetic` variants are other files of the same HF repo | `/home/smarton/models/fasth3-preview-v1-lora/adapter_manifest.json` (HF revision f509e629374c) |
| Four DiT forwards (five scheduler points); shifts 12.0 video, 3.0 audio; no guidance scale passed | `engine.py:22`, `:267-268`, `:407-415`; `README.md:61`, `:199-204` |
| One pass at 1344x768, frames 124 / 243 / 362 for 5 / 10 / 15 s; no upscaler, no second stage | `engine.py:19-23`, `:407-415` |
| Attention: backend `sol_bsa` by default, which is Sol routing run through cuDNN block-sparse attention with Sol's omitted-block residual restored (the pooled term is on), 64-token blocks | `engine.py:136`; `h3_runtime/sparse_attention.py:691`, `:720-729`; `h3_runtime/sol_residual.py:1` |
| Sol policy for T2V: tau 1.0, first forward dense (`dense_steps=1`), blocks 0 and 1 dense (`dense_layers=2`), `sink_mode="prefix"`: text, condition and audio rows are exact KV sinks and their queries stay dense | `engine.py:326-334`; `sparse_attention.py:17`, `:26-37`, `:115-117`, `:345-350` |
| 8 GPUs by head-parallel Ulysses; INT8 QKV and FP8 attention-output transport between GPUs | `engine.py:290-296`; `README.md:61-65`; `h3_runtime/comm_quant.py:1`, `:14-24`; `sparse_attention.py:178-182` |
| Compute is BF16. MXFP8 (blocks 2-46) is optional, off by default and not in the 3.732 s row; measured only on the 5 s clip (1.655 to 1.472 s, lossy) | `README.md:14-16`, `:61`, `:71-87`; `engine.py:139` |
| VAE: video and audio decoded in parallel, sharded over the 8 ranks, batched, compiled | `engine.py:341-346`; `h3_runtime/vae_parallel.py:1-5`, `:19-24` |
| NVIDIA calls the default profile lossy, "not a runtime-only speedup", and says of Sol "a visual metric alone will rate it too highly on this model" | `README.md:14-16`, `:67-69`; `sparse_attention.py:46` |

### Other numbers of the same sources

| Claim | Source |
|---|---|
| B300, 5 / 10 / 15 s: 8 GPUs 1.653 / 3.732 / 6.612 s; 4 GPUs 2.918 / 6.993 / 12.542 s; 1 GPU with dense attention 13.745 / 37.813 / 52.260 s. Baselines at 10 s on 1 / 4 / 8 GPUs: SGLang 376.942 / 100.440 / 50.660 s, Diffusers 442.533 / 127.461 / 71.316 s | `README.md:47-57`, `:61-65` |
| Sol needs 2, 4 or 8 GPU processes in the shipped code; 1 GPU runs dense | `engine.py:194-195`; `README.md:61-62` |
| Paper Table 1 (GB200, not B300), 5 / 10 / 15 s: 8 GPUs 1.434 / 3.350 / 6.062 s; 4 GPUs 2.530 / 6.212 / 11.471 s; 1 GPU 9.475 / 24.309 / 44.958 s. Note: "Base H3: 49 DiT forwards; Sol-H3: 4 DiT forwards." Median of five calls after two warmups | `paper:321-367` (Sec 6.2 at `:319-320`) |
| The paper's evaluated system adds MXFP8 GEMMs to SOL/BSA attention, quantised transport and the VAE work | `paper:319-320`, `:184-186` |
| VAE decode at 1344x768 and 124 frames (the 5 s clip): 7.55 s unsharded, about 1.16 s over eight ranks, 0.6021 s batched, 0.3593 s compiled; "decode-level measurements rather than whole-pipeline speedups" | `paper:246-257` |
| Sol in the paper: first two transformer layers dense, prefix queries dense, prefix KV always attended; taus 1.0, 1.25, 1.5 belong to the three refiner steps of the two-stage pipeline | `paper:205-218` |
| Trained VSA at 90% sparsity is stage 1 of the two-stage Spark pipeline: MiniMax-H3 + FastH3 VSA DataFree LoRA, 4 updates at 672x384x124, 64-token tiles, cuDNN BSA; stage 2 is an LTX-2.5 refiner. On 1 GB200: 5 s clip 6.852 s, 10 s clip 14.931 s | `paper:121`, `:294`; `SANA/Sol-H3-Spark/README.md:26-27`, `configs/default.json:5-12`, `runtime/stage1_ops/vsa.py:24-37` |

### Where the paper and the shipped code differ

- **Which number.** 3.732 s is the repo README's B300 row (BF16 compute, median of 3 after 1 warmup). The
  paper's Table 1 is GB200: 3.350 s on 8 GPUs, with MXFP8 in the evaluated system, median of 5 after 2
  warmups. #879 cited "Sol-H3 page, Table 1" for both.
- **One GPU.** The README's 1-GPU row runs dense attention (37.813 s) and the code refuses Sol with one
  process. The paper's 1-GPU row uses "the same SOL/BSA policy" (24.309 s).
- **Dense first forward.** The code sets it for T2V (`engine.py:331`). The paper's text names the two dense
  layers and the prefix sink but not a dense first step. #879 listed this as an assumption; for the B300 run
  the code answers it.
- **Adapter.** The paper's Table 1 text says "merged four-step LoRA" and does not name the file. The repo does.
- **MXFP8.** In the paper's evaluated system; optional and off in the shipped default.

Corrections to #879's version of this section: the adapter of the 3.732 s run is `dense-datafree`, not a
VSA-trained one. "Dense on 1 B300: 28.18 s" is in neither the paper copy nor the README and is removed. "24.3
to 14.9 s" joined two different rows (24.309 s is Table 1's 1-GPU Sol-H3 row; 14.931 s is the two-stage Spark
pipeline). The 0.36 s VAE decode is the 5 s clip's.

The user's message id 1212 took VSA to be what the 3.7 s run uses. The repo shows Sol on the dense-trained
adapter, with the cites above; VSA at 90% is the Spark pipeline's stage 1 at 672x384.

Carried from this project's records, not re-read by #899 (`tt-project/t775/NOTES.md`, #766 run 2942, t803, t790):

| Claim | Source |
|---|---|
| HyperFlow with Sol: 7.8 to 4.9 s a step on 1 H200 (1.59x), 2.15 to 1.4 s on 4 H200 (1.54x); PSNR about 23 dB; e2e 7-13% faster; ring attention not supported | HyperFlow README |
| Kept share about 16% at tau 1.0; 18.04% density on H3 | Sol-Attn 2607.24027; Sol-Engine H3 page |
| FastH3 with Sol: 74.8% sparsity, attention 2.64x, e2e 1.48x; "full attention in the first step" | Sol3 Table A1, Appendix B |
| VSA: (4,4,4) cubes of 64 tokens, top-K cubes a row from pooled attention | FastVideo code and card (t790) |

Assumptions (no cite, set no target): NVIDIA's per-step and per-stage times; its VAE decode time at 10 s.

So the 3.7 s is not 10Eros-Max at 8 steps. It is the same clip shape on full H3 with a 4-step adapter trained
with dense attention, Sol attention applied at run time, on 8 GPUs.

## 9. Settings beside what we run

### NVIDIA's 3.732 s run against our 4-forward rows (10 s, 1344x768)

Our rows: **FastH3** = FastH3 Preview + Sol, 8.87 s (#790 job 840, ltx-rt's Sol). **Eros** = 10Eros-Max at 4
forwards, 7.50 s (#832 job 241550, ltx-rt's Sol) and 8.66 s (#793 job 811, the schedule branch). **LightX2V**
= 9.85 s (#793 job 769, the schedule branch). NVIDIA cites are under `SANA/Sol-H3/`.

| Setting | NVIDIA's 3.732 s run | FastH3 | Eros | LightX2V | Difference: an arm (seconds per 10 s clip) or a reason |
|---|---|---|---|---|---|
| Hardware | 8 B300, head-parallel (`README.md:28`, `engine.py:290-296`) | 32 Blackhole chips, ring attention | same | same | reason: the box is the target's. A head-parallel layout on TT sized 1.0-3.8 ms a call slower (#872) |
| Base and adapter | MiniMax-H3 + `dense-datafree/adapter_model.safetensors`, merged, alpha 64 (`README.md:117-123`, `download_checkpoints.py:46-51`, `lora.py:6-10`) | the same file (sha 4ce198c83132), merged (`tt-project/t790/NOTES.md:11,79`); our loader refuses `vsa-datafree` | 10Eros-Max, a pruned H3 checkpoint, no adapter | full H3 + `minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16` LoRA (`tt-project/t793/test_t793_alt.py:48-62`) | FastH3: same. Eros and LightX2V are other checkpoints, so not like for like |
| Forwards | 4, five scheduler points (`engine.py:22`) | 4, rungs 999 / 749 / 500 / 250 | 4 (a speed arm; the card says 8-12) | 4 | same. Eros at 4 forwards waits on a verdict (#893) |
| Shift, video / audio | 12.0 / 3.0 (`engine.py:267-268`) | 12 / 3 | 12 | 6 / none (its LoRA's setting) | same on FastH3 and Eros; LightX2V: reason, its own card |
| Guidance | none passed (`engine.py:407-415`); the adapter manifest says 1.0 | 1.0, one DiT call a forward | one DiT call a forward | same | same |
| Resolution passes | one pass at 1344x768, 243 frames, no upscaler (`engine.py:19-23`, `:407-415`) | same | same; the 6.13 s row adds 2 first forwards at 896x512 | same | same. Low-res first steps go beyond NVIDIA's settings: an arm of ours, -1.37 s (#832; verdict #875) |
| Attention kernel | `sol_bsa`: Sol through cuDNN block-sparse attention, 64-token blocks (`engine.py:136`, `sparse_attention.py:691,720-728`) | Sol on our sparse ring attention op, 64-token blocks (`attention_minimax_h3.py:32`) | same | same | reason: different kernels. The kernel cuts of section 2 are the arms |
| tau | 1.0 (`engine.py:330`, `sparse_attention.py:17`) | 1.0 | 1.0 | 1.0 | same. Higher tau (10% kept) is an arm of ours: -0.50 s at 4 forwards (#900) |
| Dense steps | first forward dense (`engine.py:331`, `sparse_attention.py:345-350`) | none: all 4 forwards sparse (ltx-rt has no schedule; `tt-project/t790/NOTES.md:182-183`) | 7.50 s row: none. 8.66 s row: first forward dense | first forward dense | **arm 1**: NVIDIA's policy on FastH3 costs about +0.62 s (estimate: 2329 against 1706 ms). Measured on Eros: +0.44 s (job 811) |
| Dense layers | blocks 0 and 1 dense on every forward (`engine.py:332`) | none | 7.50 s row: none. 8.66 s row: 2 | 2 | part of arm 1: +0.06-0.08 s by arithmetic (3 sparse forwards x 2 of 48 blocks); not measured apart |
| Sinks | prefix rows (text, condition, audio) are exact KV sinks, their queries dense (`engine.py:333`, `sparse_attention.py:26-37`) | prefix rows always dense (`pipeline_minimax_h3.py:3495-3530`) | same | same | same. Dropping sinks gained nothing (743 against 751 ms a step at 6 s, #863) |
| Pooled term | on (`sparse_attention.py:729`, `sol_residual.py:1`) | on (`attention_minimax_h3.py:327`) | on | on | same. Off is a quality arm: -0.17 s at 4 forwards at 10% kept (#869; owner #900) |
| Compute precision | BF16; MXFP8 optional and not in this row (`README.md:14-16,71-87`, `engine.py:139`) | BF16; ring attention matmuls at default fidelity | BF16; ring attention matmuls at LoFi (pruned checkpoints only, 837397d5d01) | default fidelity | **arm 2**: LoFi ring matmuls on full H3: up to -0.7 s on the FastH3 row (estimate: the whole 161-172 ms step gap to Eros x 4); not measured, needs a quality look |
| Transport between devices | INT8 QKV, FP8 attention output (`README.md:61-65`, `comm_quant.py:14-24`) | BF16 K/V around the ring | same | same | reason: another layout. Our ring K/V transfer is 0.002 ms of the 13.21 ms call (#840): nothing to cut |
| VAE decode | parallel video and audio, sharded over 8 ranks, batched, compiled (`engine.py:341-346`); 0.36 s on the 5 s clip (`paper:246-257`), no 10 s figure | 1.93 s (busy host; 1.37-2.94) | 1.38 s quiet; 1.26-1.29 s with #864's join (device part 0.81) | 2.49 s (busy host) | **arm 3**: owned by #894 (size the gap), #903 (readback wait 0.18-0.42 s), #897 (clip join). About 0.6 s to NVIDIA's level if its 10 s decode is about 0.70 s (assumption) |
| What is timed | text encode + denoise + video and audio decode; median of 3 after 1 warmup, one prompt and seed (`README.md:42-45`) | the same span; median of 5 seeds | the same span | median of 3 | same span |
| Quality status | "default profile is lossy" (`README.md:14-16`) | Sol clips are 'pre-fix: speed only': no verdict | 4 forwards: no verdict (#893) | no verdict on record here | reason: open verdicts |

**Like for like.** The FastH3 row is the like-for-like of the 3.732 s run: the same base model, the same
adapter file, four forwards, the same shifts, tau and sinks, one pass at the same size. It ran at 8.87 s, so
the gap on it is 5.1 s (2.4x). It still differs in two settings: all four forwards were sparse and no layers
were dense. With NVIDIA's policy it would be about 9.6 s on the same busy host and about 8.9 s on a quiet one
(estimate), a gap of 5.1-5.9 s. The Eros row is faster (7.50 s) because 10Eros-Max is pruned, not because it
is closer to NVIDIA's settings.

Arms the table names, with no owner task yet (follow-ups of #899):

1. FastH3 Preview `dense-datafree` with NVIDIA's exact Sol policy at 10 s on a quiet box, 5 seeds, with a
   quality look: expected about 8.9 s. A proposal only: the user stopped runs on NVIDIA's VSA checkpoint
   (message id 1212), and this adapter is from the same NVIDIA repo.
2. LoFi ring attention matmuls on full H3 (FastH3 Preview, LightX2V): up to 0.7 s a 4-forward clip, with a
   quality look.
3. Sparse attention on the low-res first steps: about 0.1 s a low-res step, not measured.

### Card settings

| Model | Card says | We run | Difference is |
|---|---|---|---|
| 10Eros-Max | "8-12 steps", LCM/simple (`tt-project/state/runs/3048/card/TenStrip__10Eros-Max/README.md:25`) | 8 (served, as #879 recorded); 4 as a speed arm | an arm, outside the card: #893 |
| 10Eros-Max | "10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2" (card `:25`) | dense (served); arms d1, card13, 13%, 10%, wf10, 3 dense steps | arms: #807, #863, #900; VSA kernel sized by #869 (not faster than Sol) |
| 10Eros-Max | "First pass MP resolution around 0.4-0.6"; an upscale pass "is still optimal" (card `:25`) | one pass at 1344x768 (1.03 MP); arm with first steps at 896x512 (0.46 MP) | an arm: #832, #875 |
| 10Eros-Max | "12/3 shift, 8 step Euler/Simple or Er/SGM" on 8stepTurbo versions (card `:36`) | shift 12, one pass | the second shift belongs to the two-pass arm |
| Standard H3 | 768 short side, 24 fps, 50 steps, full attention | the same; Sol and step cache as arms | arms: #793, #774 |
| LightX2V | v1.0: 4-step 768p LoRA, shifts 6/3 | v1.3, 4 steps, video shift 6 | the served version is v1.3; the card on record is v1.0's and no copy of the card is in our files |
| HyperFlow | 8 forwards, shifts 12/3, Sol off by default (dense_steps=2, dense_layers=(0,1), tau=1.0) | 8 forwards; Sol as an arm | an arm: #772 |
| FastH3 Preview | manifest: 4 forwards on rungs 999 / 749 / 500 / 250, guidance 1.0; variants `dense-datafree` (dense attention) and `vsa-*` (VSA at 90%, 64-token tiles) | `dense-datafree`, dense and Sol | same file as NVIDIA's 3.7 s run. The `vsa-*` variants need a VSA path (#869) and their runs are stopped (message id 1212) |
| NVIDIA's 3.7 s run | see the table above | 10Eros-Max, 8 forwards, dense, 32 Blackhole chips (served) | arms: 4 forwards, Sol, the three arms above; the box is the target's |

The FastH3 Preview VSA card's wording was read only through a summarising fetch (#869): treat it as approximate.

## Files

- This table: `tt-project/t879/GAP.md`; HTML copy `/home/smarton/fasth3/private/gap-table/index.html`.
- Checks: `tt-project/t879/reconcile.txt`. Stack model: `tt-project/t899/stack.py`.
