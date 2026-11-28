# Gap table: our clip times against NVIDIA's 3.7 s, and what each cut closes

Task #879, written 2026-11-27 16:45 PST from this project's records. No new measurement.
This table ranks; it drops and closes nothing. A line the user ordered is ended only by the user.

"Measured" names the task and job. "Estimated" says how. "≤" is a ceiling: the most a cut can give if all
of its bucket goes away.

## Answer

- **Gap today, 10 s clip at 1344x768, 10Eros-Max, 4x8 Blackhole Galaxy:** served dense at 8 forwards 16.9 s;
  with Sol 13.15 s. NVIDIA: 3.73 s. Gap 9.4 s (3.5x).
- **NVIDIA's 3.7 s is a 4-forward run** (FastH3 Preview 4-step checkpoint trained with VSA at 90% sparsity,
  8 B300 GPUs; section 5). Our 4-forward Sol clip is 7.50 s; with low-res first steps 6.13 s. Gap 2.4 s (1.6x).
- **Biggest cuts, seconds per 10 s clip at 8 forwards:** 4 forwards instead of 8: 5.7 s. Low-res first
  steps: 1.4 s (first 2) to 3.0 s (first 4). Non-attention matmuls (#769): 1.2-1.4 s.
- **Where the stack ends:** work in flight brings 4 forwards to about 5.4 s. Every sized-only ceiling
  reached in full: about 4.2 s. At 8 forwards the same stack ends at about 6.7-7.7 s.
- **Gap left:** 0.5 s at 4 forwards at the very best, 3-4 s at 8 forwards. To reach 3.7 s we need 4 forwards,
  low-res first steps, a full-res sparse step near 0.9 s (today 1.41 s) and a VAE decode near 0.4 s (today
  1.35 s). No cut on record takes 1 s out of the VAE.

## 1. Start rows

### T1: 10 s clip (243 frames), 1344x768, 10Eros-Max

| Row | Forwards | ms a step | Clip s | Gap to 3.73 s | Source |
|---|---|---|---|---|---|
| NVIDIA Sol-H3, 8 B300 | 4 | not on record | 3.73 | - | Sol-H3 page, Table 1 (section 5) |
| Dense, as sulphur serves | 8 | 1873-1888 | 16.9 (16.80 / 17.04) | 13.2 s, 4.5x | measured, #764, blx04 job 685 |
| Sol (`H3_SOL_ATTN=1`, all 8 forwards sparse) | 8 | 1414 | 13.15 (13.10 / 13.20) | 9.4 s, 3.5x | measured, #764, blx04 job 685 |
| Sol, quiet exabox node | 8 | 1419 | 13.22 | 9.5 s | measured, #832, exabox job 241550 |
| Dense | 4 | 1886 | 10.05 (VAE 1.95 s on a busy host) | 6.3 s, 2.7x | measured, #793, blx04 job 730 |
| Sol, all 4 sparse | 4 | 1418 | 7.50 | 3.8 s, 2.0x | measured, #832, exabox job 241550 |
| Sol, all 4 sparse, busy blx04 | 4 | 1426 | 8.09 | 4.4 s | measured, #793, blx04 job 811 |
| Sol + first 2 forwards at 896x512 | 4 | 623 low, 1410 full | 6.13 | 2.4 s, 1.6x | measured, #832, exabox job 241550 |

Reconcile (per-step x steps + stages = clip):

- Dense, 8 forwards: 8 x 1.88 + preamble 0.1 + VAE 1.36 + other 0.3 = 16.8 s against 16.80 / 17.04. Residue 0.0-0.2 s
  (the two repeats differ by 0.24 s).
- Sol, 8 forwards: 8 x 1.414 + 0.1 + VAE 1.355 + other 0.35 = 13.12 s against 13.15. Residue 0.03 s.
- Sol, 4 forwards: encoder 0.194 + start 0.134 + 4 x 1.418 + tail 0.018 + audio 0.057 + VAE 1.384 + gaps 0.043
  = 7.502 s against 7.498. Residue 0.00 s. Stages outside the steps: 1.83 s.
- End row, Sol + low-res, 4 forwards: encoder 0.204 + start 0.192 + 2 x 0.623 + switch 0.150 + 2 x 1.410 + tail 0.014
  + audio 0.056 + VAE 1.398 + gaps 0.050 = 6.130 s against 6.129. Residue 0.00 s.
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

NVIDIA has no 6 s number on record, so T2 has no target line.

Reconcile:

- Dense: text and preamble 0.315 + 8 x 1.049 + after denoise 1.149 = 9.86 s against 9.85. Residue 0.01 s.
- c@1.68 (end row at 8 forwards): 0.324 + 2 dense x 1.05 + 6 x 0.715 + after 0.969 = 7.68 s against 7.66. Residue
  0.02 s (medians of parts).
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

### Kernel cuts (inside the sparse attention call)

| Cut | ms a call | ms a step | T1 s, 8 f | T1 s, 4 f | T2 s | Kind | State | Overlap | Source |
|---|---|---|---|---|---|---|---|---|---|
| A: main's #66705 on ltx-rt | 1.43 | 72 | 0.57 | 0.29 | 0.23 | measured (13.21 against 11.78 ms a call) | in flight: #871, commit 3ddf0a0443e picked on 98bac7b10f3, no device numbers yet | none | #840 run 3206, #872 |
| A2: row-max cut | 0.17 | 9 | 0.07 | 0.03 | 0.03 | measured (11.78 against 11.61) | in flight: #871, commit ee405fbbaf9 | none | #840, #767 |
| Mask reuse as #773 tested it (host pre-pass skipped) | 0 | 0 at 10 s, 13 at 6 s | 0 | 0 | 0.08 | measured | no-go at 10 s; notes only | inside the plan cache row | #773 |
| Plan cache inside the op (unit tables 1.13 + step plan 0.39) | ≤1.52 | ≤76 | ≤0.53 (350 reuse calls) | ≤0.23 | ≤0.21 | estimated ceiling | sized only; needs masks held across steps, 34 MB DRAM a chip; quality not shown | holds D's pre-pass part | #872 CUTS.md |
| C: member tables once a call | ≤0.77 | ≤39 | ≤0.31 | ≤0.15 | ≤0.12 | estimated ceiling | task open: #874 sizing | none | #872, #874 |
| D: K/Q wait | ≤0.72 | ≤36 | ≤0.29 | ≤0.14 | ≤0.12 | estimated ceiling | task open: #873 measuring (exabox job 242186, blx04 A/B queued) | B | #872, #873 |
| D: pre-pass part | ≤0.69 | ≤35 | 0 extra | 0 extra | 0 extra | estimated ceiling | same time as the plan cache's 1.13: counted once, there | plan cache | #872 |
| B: even out cores and chips (last core 1.05 + slowest chip 0.63) | ≤1.68 | ≤84 | ≤0.67 | ≤0.34 | ≤0.27 | estimated ceiling | task open: #874 sizing | D; not added in the stack | #840, #874 |
| E: first stage of each step | ≤1.81 | ≤91 | ≤0.72 | ≤0.36 | ≤0.29 | estimated (#840) | blocked: L1. Each core must hold 20 units and holds 11 (613,332 B short); the layout that fits models slower | not added in the stack | #840, #820, #837 |
| F: do not stream unused K/V pieces | ≤0.25 | ≤12 | ≤0.10 | ≤0.05 | ≤0.04 | estimated ceiling | sized only | none | #872 |
| 13% kept (c@1.68) | about 1.96 | about 98 | about 0.79 | about 0.39 | 0.26 measured (7.92 to 7.66) | T1 estimated: the 10% row x 57/73 (the 6 s step savings) | landed as a switch, off; 8 f: motion a narrow miss; 4 f: pass | 10% row and VSA: pick one | #807, #867 |
| 10% kept (Sol thinned, c@1.97) | 2.51 | 126 | 1.00 | 0.50 | 0.10 by steps (715 to 699 ms x 6); clip measured +0.11 s, in the after-denoise spread | measured a call on main's kernels (11.65 to 9.14 ms); T2 step measured | landed as a switch, off; 8 f: motion lower; 4 f: pass | 13% row and VSA: pick one. Planning ceilings above were profiled at 20.5% kept | #869 exabox job 242165; #807, #867 |
| VSA cube mask at 10% kept | 2.55 | 128 | 1.02 | 0.51 | about 0.4 against card13; about 0.1 against the 7.66 s row | measured a call on main's kernels (11.65 to 9.10 ms); T2 estimated | task open: #869 (kernel timed 16:31 PST; table being written; no pipeline run, no quality) | same speed as Sol at 10% (9.10 against 9.14): not additive. At 20% VSA is slower (14.67 against 11.65) | #869 exabox job 242165 |

Buckets these cuts come out of (ms a call on ltx-rt f5a3c0431f34, real Sol mask, #840 as corrected by #868):
compute 7.56, ring K/V 0.002, mask pass 2.34, sync waits 2.92, rest 0.39 = 13.21 unprofiled. Profiler's own
cost 0.31 (profiled total 13.53).

- **Mask pass, 2.34 ms a call = 117 ms a step = 0.94 s a clip.** A bucket, not a cut: its cuts are the plan
  cache (≤1.52) and C (≤0.77).
- **Sync waits, 2.92 ms a call = 146 ms a step = 1.17 s a clip.** Its cuts are D's K/Q part (≤0.72 of 0.97), F
  (≤0.25) and B (≤1.68).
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
| Sync waits | 2.92 ms x 50 = 146 ms a step | none that removes them (#794/#811 barrier fix: no change; #820/#837 one K/V pass: about 0.4 ms a call, shelved) | #873 is the A/B, pending |
| Profiler | 0.31 ms a call | - | its own bucket; real buckets sum to the unprofiled 13.21 |

### Pipeline cuts (outside the sparse call)

| Cut | ms a step | Count | T1 s, 8 f | T1 s, 4 f | T2 s | Kind | State | Overlap | Source |
|---|---|---|---|---|---|---|---|---|---|
| Sol itself (dense to sparse) | 472 | 8 | 3.75 (16.9 to 13.15) | 2.5 (10.05 to 7.50, two hosts) | 2.19 (9.85 to 7.66) | measured | landed on ltx-rt, switch off by default | already in the start rows | #764 job 685; #807 |
| 4 forwards instead of 8 | 1418 | 4 fewer | 5.72 (13.22 to 7.50) | - | 3.22 (7.66 to 4.44) | measured | runs today (a step-count setting). The 10Eros-Max card says 8-12 steps: no verdict of 4 against 8 forwards on record. Card-backed 4-step models: LightX2V 9.85 s, FastH3 Preview 8.87 s with Sol | halves every per-step cut | #832 job 241550; #807 |
| Low-res first steps, 896x512 | 790 a low step, less 0.21 s once | 2 or 4 | 1.42 (first 2); 2.98 (first 4) | 1.37 (first 2) | 0.63 (first 2) and 0.97 (first 3) measured at 4 forwards; 8 forwards not measured | measured | landed 3f6678aa7edf, off by default. Quality: passes at 6 s (5 seeds); 10 s at 4 f fine on 1 seed; 10 s at 8 f flagged (green flare, 1 seed). 5-seed check #875 queued | a low-res step keeps 0.44 of every per-step cut | #832 jobs 241550, 241788 |
| Low-res first steps, 672x384 (#808, dense) | - | 2 or 5 | not run | not run | 1.4 (2 low) and 3.7 (5 low), estimated steady by #866's note; measured 0.97 and 1.97 | measured, corrected | does not pass quality | same switch | #808 jobs 804, 820; t851 note |
| Non-attention matmuls (balanced pins, FF up and to_qkv LoFi) | 173 on exabox, about 154 at blx04 speed | 8 | 1.39 (about 1.23 at blx04 speed) | 0.69 (about 0.62) | 1.19 (about 1.06) | measured on dense steps; assumed the same on sparse steps (the ops are outside the sparse call) | in flight: #857 landing, picks done at 676427bc1ad, build running; quality passed (5 seeds) | to_out row below not timed together | #769 run 3171 |
| to_out by rows | 30 | 8 | 0.24 | 0.12 | about 0.13 | measured at 10 s; T2 estimated x 0.54 | on its branch, not landed (review #809) | see above | #791 |
| FF up (#806's profile) | about 1 of 187 | 8 | 0.01 | 0.00 | 0.00 | measured | no change proposed | - | #806 run 3143 |
| What is left outside attention | about 570 of 754 | 8 | 4.6 s with no cut on record | 2.3 | - | from #775's split | parts: matmuls 527 (FF up 189, to_qkv 144, to_out 107, FF down 87), RMS norm 52, heads 17, small matmul 14, gather 10, idle 20-30, unattributed 60-80. #775 guessed 0.3 s more from matmuls at 4 forwards | - | #775, t765 |
| Step cache | - | - | open: not measured on an 8- or 4-forward model | open | open | - | #774 waiting. Standard H3, 50 steps, 6 s: 60.65 to 32.56 s at the mildest setting, no quality verdict | - | #774 run 3179 |
| Card's dense start (start at 0.2) | +472 a dense step at 10 s, +298 at 6 s | 2 at 8 f | costs 0.94 (card13 at 10 s: 13.82 s, job 809) | costs 0.47 | 0.30 back with 1 dense (d1 passes), 0.60 with none (wf10 is lower on VBench) | measured step times | switch on ltx-rt. #863 proposes 3 dense steps to hold audio level: +0.30 s a 6 s clip measured, about +0.5 s a 10 s clip estimated; presets not final | sets how many steps the sparse cuts act on | #793, #807, #863 |
| VAE decode | - | 1 | today 1.35 s. Landed: assembly beside decode, 0.06 s (db64696263a9). NVIDIA: 0.36 s, so 1.0 s apart. Sized: 0.3 s likely (#775: 0.1-0.6) | same | today 0.86 s = device 0.43 + join 0.27 + blend 0.08 + other | measured; the 0.3 is an estimate | no task open for the 1.0 s | - | #792, #824, t851, Sol-H3 section 3.6 |
| Clip join | - | 1 | 10 s job 894 pending | same | 0.015 on a quiet box (job 888) | measured | in flight: #864, code-complete at 1cdb067a3e4. Under host load the join goes 3.98 to 0.15 s; about 0.5 s a served request | inside VAE decode | #864 run 3211 |
| Set-up and AdaLN tables | - | - | 0 on a steady clip | 0 | 0 | estimated | in flight: #865 (job 891 failed, nothing measured). 0.6-1.0 s on a request after a schedule switch (55 of 506 served) | - | #865 |
| Preamble, text, audio, gaps | - | 1 | today 0.45 s; cut about 0.1 (#775 guess) | same | same | estimated | sized only | - | #832 job 241550, #775 |
| Warm-up | - | - | 0 on a steady clip (the first clip compiles for about 60 s) | 0 | 0 | measured | - | - | #832 |

## 3. Ranked by seconds per clip on T1 (10 s, 8 forwards, from the 13.15 s Sol row)

| Rank | Cut | Seconds | Kind | State |
|---|---|---|---|---|
| 1 | 4 forwards instead of 8 | 5.7 | measured | runs today; quality of 4 against 8 forwards not on record |
| 2 | Low-res first steps at 896x512 | 1.4 (first 2), 3.0 (first 4) | measured | landed, off; 10 s verdict waits on #875 |
| 3 | Non-attention matmuls (#769) | 1.2-1.4 | measured on dense steps | landing (#857) |
| 4 | Planning cuts: plan cache + C + D's K/Q part | ≤1.13 | ceilings | #873, #874 open |
| 5 | 10% kept, Sol thinned or VSA (one of them) | 1.0 | measured a call | switch landed (Sol); VSA open (#869); quality: narrow miss at 8 forwards |
| 6 | VAE decode down to NVIDIA's 0.36 s | 1.0 (0.3 sized) | gap, not a cut | no task |
| 7 | E, first stage of each step | ≤0.72 | estimate | blocked on L1 |
| 8 | B, even out cores and chips | ≤0.67 | ceiling | #874 open; overlaps D |
| 9 | A + A2 | 0.64 | measured | landing (#871) |
| 10 | to_out by rows | 0.24 | measured | on its branch, not landed |
| 11 | F 0.10; preamble 0.1; clip join 0.02; set-up 0; mask reuse 0 | ≤0.2 together | mixed | - |
| - | Step cache | open | - | #774 |

The card's dense start and #863's audio preset go the other way: +0.9 to +1.4 s at 8 forwards.

## 4. The stack, no double counting

Model: clip = stages + full-res steps x step + low-res steps x 0.44 x step + 0.21 s for the switch. It
reproduces the four measured rows within 0.05 s. A low-res step keeps 0.44 of each per-step cut (896x512 has
0.44 of the tokens; measured 623 against 1418 ms).

| Stage | Full-res sparse step | Stages | 8 f | 8 f, first 2 low-res | 4 f | 4 f, first 2 low-res |
|---|---|---|---|---|---|---|
| Landed today (switches on ltx-rt, off by default) | 1414 ms | 1.83 s | 13.15 measured | 11.80 measured | 7.50 measured | 6.13 measured |
| + in flight: A + A2 (80), matmuls #769 (154), to_out rows (30) | 1150 ms | 1.83 s | 11.0 | 10.0 | 6.4 | 5.4 |
| + sized only, every ceiling in full: plan cache + C + D (150), F (12), 10% kept (126), VAE 0.3 s | 862 ms | 1.53 s | 8.4 | 7.7 | 5.0 | 4.2 |
| + B and E in full (175; E is blocked, B overlaps D) | 687 ms | 1.53 s | 7.0 | 6.5 | 4.3 | 3.7 |

- Rows 2-4 are estimates. Row 3 and 4 are best cases: ceilings, summed.
- 8 forwards with the first 4 low-res: 10.24 s measured today (flagged at 10 s); about 8.7 s on row 2, 6.7 s on
  row 3, 5.7 s on row 4.
- Against the 1.55x bar (message id 999), 10 s: today 1886 / 1414 = 1.33x. After A + A2: 1.41x. With the
  planning cuts in full: 1.59x (#872). The matmul cut speeds the dense step too, so it does not move this ratio much.

## 5. The gap left, and what would have to be true

3.7 s = stages + steps. Per-step budget for a full-res sparse step:

| Setting | Stages | Budget at 4 forwards | Budget at 8 forwards | Our step |
|---|---|---|---|---|
| Stages as today | 1.83 s | 467 ms | 234 ms | 1414 today, 1150 in flight, 862 at best |
| VAE at NVIDIA's 0.36 s | 0.81 s | 722 ms | 361 ms | same |
| First half of the forwards at 896x512, stages as today | 2.04 s | 576 ms | 288 ms | same |
| First half at 896x512, VAE 0.3 s faster | 1.74 s | 681 ms | 340 ms | same |
| First half at 896x512, VAE at 0.36 s | 1.02 s | 931 ms | 465 ms | same |

- **At 8 forwards no stack on record reaches 3.7 s.** The best case is 7.7 s with the first 2 forwards low-res
  and 6.7 s with the first 4 (5.7 s if B and E also came in full). The step would have to be 234-465 ms; our
  best case is 687-862 ms.
- **At 4 forwards it closes only if all of this holds:** low-res first 2 forwards pass at 10 s (#875), the
  kernel ceilings come in nearly in full with 10% kept (step near 0.9 s), and the VAE decode drops from 1.35
  to about 0.4 s. With those: 1.02 + 2.88 x 0.862 = 3.5 s. With today's VAE it ends at 4.2-4.5 s.
- A 4-forward run also needs a checkpoint that holds quality at 4 forwards. NVIDIA used one trained for it.
- How NVIDIA's 3.73 s splits into steps and stages: no cite on record. If its VAE took the 0.36 s of
  section 3.6, its 4 forwards averaged under about 0.8 s. That is an assumption and sets no target.

## 6. The three cuts to do next

1. **Settle 4 forwards.** It is the largest cut (5.7 s) and it is what NVIDIA's number uses. Needed: a
   quality verdict of 10Eros-Max at 4 forwards against 8, or a 4-step checkpoint as the served model (FastH3
   Preview 8.87 s and LightX2V 9.85 s with Sol today; their steps are 1567-1586 ms, slower than 10Eros-Max's
   1414, reason not on record).
2. **Low-res first steps on by default** once #875's 5-seed check at 10 s is in: 1.4 s at 4 or 8 forwards,
   3.0 s with 4 low-res forwards of 8. It is landed and measured; only the verdict is missing.
3. **Finish the two landings: matmuls (#857) and A + A2 (#871).** Together 1.9-2.0 s at 8 forwards, about 1.0 s at
   4. Both are measured and reviewed.

After those the two largest pieces are the VAE decode (1.0 s from NVIDIA's, no task) and the planning cuts
(≤1.13 s at 8 forwards, #873 and #874 sizing now).

## 7. Where each model stands against 1.55x a sparse step (message id 999)

| Model, clip | Dense ms a step | Sol ms a step | Step ratio | Source |
|---|---|---|---|---|
| 10Eros-Max, 10 s | 1886 | 1414 | 1.33x | #764 job 685 |
| 10Eros-Max, 6 s | 1043 | 762 | 1.37x | #764 job 690 |
| 10Eros-Max v1.0, 6 s, card arms | 1049 | 699-772 | 1.36-1.50x | #807 |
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

Cites are as this project's records hold them (`tt-project/t775/NOTES.md`, #766 run 2942, t803, t790).

| Claim | Source |
|---|---|
| 3.732 s on 8 B300 GPUs for a 10 s, 1344x768, 243-frame, 24 fps t2v clip with stereo audio; 3.350 s on 8 GB200 | Sol-H3 page, Table 1 and its note; paper |
| That run: H3 with the FastH3 Preview v1 4-step adapter, trained with VSA at 90% sparsity; 4 DiT forwards, one stage at full resolution | Sol-H3 Table 1 note; HF card FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree |
| 4 GPUs: 6.99 s / 6.21 s. Dense on 1 B300: 28.18 s | Sol-H3 Table 1 |
| Timed: text encode, denoise, video and audio VAE decode. Not timed: load, compile, MP4 encode | Sol-H3 Table 1 note |
| MXFP8 GEMMs in blocks 2-46; INT8 QKV, FP8 transport | Sol-H3 |
| VAE decode 1.16 to 0.60 to 0.36 s compiled | Sol-H3 section 3.6 |
| Sol-H3: tau 1.0 / 1.25 / 1.5; text and audio queries dense; first two layers dense; 1 GB200, 10 s clip 24.3 to 14.9 s | arXiv 2609.35110 |
| HyperFlow with Sol: 7.8 to 4.9 s a step on 1 H200 (1.59x), 2.15 to 1.4 s on 4 H200 (1.54x); PSNR about 23 dB; e2e 7-13% faster; ring attention not supported | HyperFlow README |
| Kept share about 16% at tau 1.0; 18.04% density on H3 | Sol-Attn 2607.24027; Sol-Engine H3 page |
| FastH3 with Sol: 74.8% sparsity, attention 2.64x, e2e 1.48x; "full attention in the first step" | Sol3 Table A1, Appendix B |
| VSA: (4,4,4) cubes of 64 tokens, top-K cubes a row from pooled attention | FastVideo code and card (t790) |

Assumptions (no cite, set no target): whether Table 1's run keeps a dense first forward; NVIDIA's per-step and
per-stage times; guidance settings on the cards.

So the 3.7 s is not 10Eros-Max at 8 steps. It is the same clip shape with a 4-step checkpoint trained for 90%
sparsity, on 8 GPUs.

## 9. Card settings beside what we run

| Model | Card says | We run | Difference is |
|---|---|---|---|
| 10Eros-Max | 8-12 steps | 8 (served); 4 as a speed arm | an arm, outside the card |
| 10Eros-Max | 10% VSA sparsity or 13% SLA sparsity on all blocks, start at 0.2 | dense (served); arms d1, card13, 13%, 10%, wf10 | arms: #807; VSA kernel #869 |
| 10Eros-Max | first pass at 0.4-0.6 MP | one pass at 1344x768 (1.03 MP); arm with first steps at 896x512 (0.46 MP) | an arm: #832 |
| 10Eros-Max | shift 12/3, 8-step Euler/Simple | shift 12, one pass | the second shift belongs to the two-pass arm |
| Standard H3 | 768 short side, 24 fps, 50 steps, full attention | the same; Sol and step cache as arms | arms: #793, #774 |
| LightX2V | v1.0: 4-step 768p LoRA, shifts 6/3 | v1.3, 4 steps | the served version is v1.3; the card on record is v1.0's |
| HyperFlow | 8 forwards, shifts 12/3, Sol off by default (dense_steps=2, dense_layers=(0,1), tau=1.0) | 8 forwards; Sol as an arm | an arm: #772 |
| FastH3 Preview | 4 forwards, DMD2, VSA-H3 at 90% | dense-datafree checkpoint, dense and Sol | reason: the VSA checkpoint needs a VSA path (#869) |
| NVIDIA's 3.7 s run | FastH3 Preview VSA, 4 forwards, 8 B300 | 10Eros-Max, 8 forwards, dense, 32 Blackhole chips | arms: 4 forwards, sparsity, VSA; the box is the target's |

## Files

- This table: `tt-project/t879/GAP.md`; HTML copy `/home/smarton/fasth3/private/gap-table/index.html`.
- Checks: `tt-project/t879/reconcile.txt`.
