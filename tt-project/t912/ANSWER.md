# t912: the K/Q wait of the sparse op, split by step and by wait

Op `ttnn.transformer.sparse_ring_sdpa`, 10 s shape (9600 rows), 32 chips, 110 compute cores a chip (14 of them
producers of a K/V stream). One exabox job (Slurm 242395, bh-glx-120-a06u08, 19:14-19:24 PST 11-27), three masks,
profiled and unprofiled, on ltx-rt (d7b4928b5ca) and main. Marks only; nothing lands. Clip figures use 350 sparse
calls a 10 s clip (7 sparse steps of 50 calls); the gap table's 0.39 s for this wait used 400.

## 1. Answer

The K/Q wait is almost all K wait in the middle of a ring iteration. On the real Sol mask (sol:s5l24), ltx-rt:

| part of the K/Q wait | ms a call, mean core | each chip's heaviest core | a step (x50) | a clip (x350) |
|---|---|---|---|---|
| before a core's first step of the call | 0.014 | 0.011 | 0.7 ms | 0.005 s |
| first step of the 15 later ring iterations | 0.250 | 0.141 | 12.5 ms | 0.09 s |
| every other step (347 a call), K | 0.768 | 0.500 | 38.4 ms | 0.27 s |
| every other step, Q | 0.006 | 0.006 | 0.3 ms | 0.002 s |
| extra clock reads of the split, inside the wait | 0.027 | 0.030 | profiler | - |
| whole K/Q wait (slot 20) | 1.064 | 0.689 | 53.2 ms | 0.37 s |

#892's three questions:

1. **Before a core's first step: 0.014 ms a call** (0.013 on main), all of it K wait; the Q wait there is 0.000.
   This is all that cut D (start each core on its home rows before the swap lands) could reach: 0.7 ms a step,
   0.005 s a clip, 14 times under the 0.2 ms bar. No cut.
2. **Ring shard arrival: none.** The reader's wait for a ring shard is 0.002 ms a call on Sol (1.26 on kept:diag,
   where nothing else takes time). What shows at an iteration's start, 0.250 ms a call (15 x 16.7 µs; the call's
   first start costs the same 14 µs), is the K stream starting after the plan: the first K piece is fetched and
   sent only once the iteration's mask is read and its steps planned, and one piece takes the producer 11 µs
   (section 3). Ceiling of a cut 0.25 ms a call mean, 0.14 on the cores that end a chip's call: under the bar
   alone. Sized only (section 4).
3. **Pacing inside an iteration: 0.77 ms a call**, 2.2 µs a step on 347 steps. It is real waiting, not the cost
   of entering the wait: on rand0.4 the same 450 entries cost 0.26 µs each on the mean core and 0.02 µs on the
   heaviest. A head group's cores take each K/V piece in lock step, one piece ahead at most, so a core with
   little work on a piece waits for the group's slowest core on it. Each chip's heaviest core still waits
   0.50 ms a call (0.27 on main). This is the time cut B2 (#905, running: deal a head's work evenly per K/V
   piece) aims at; it is counted there, not as a new row.

Scratch reserve, the spec's third wait: not in this wait at all. `reserve_back` runs on the PACK thread and the
marks on UNPACK; slot 20 never held it.

**Proposal for the user, not a close:** gap-table row D ("start each core on its home rows before the swap lands",
≤0.11 ms a call, ≤0.04 s) is now measured at ≤0.014 ms a call, ≤0.005 s a clip. The numbers say drop it. The
row "No cut on record: K/Q wait (0.97 ms a call), 0.39 s" becomes: 0.27 s inside B2's row (#905), ≤0.09 s at
iteration starts (sized only), 0.005 s before the first step.

## 2. The split

Slots (commit c076546c5a2): 20 the whole wait; 50/51 K/Q wait of the first step of the call's first ring iteration;
52/53 of the first step of a later iteration (15 a call: 2 Q passes of 8 iterations); 54/55 of every other step.
ms a call. q1-q4: a chip's cores by math time, q1 lightest. Heaviest: each chip's core with the most math (32
cores). Chip classes are #891's (import 0/4/8/12 and 16/20/24/28; static exit 17/21/25/29).

sol:s5l24, ltx-rt (profiled 13.524, unprofiled 13.221):

| | all | producers | consumers | q1 | q2 | q3 | q4 | heaviest | import | static exit | other chips |
|---|---|---|---|---|---|---|---|---|---|---|---|
| whole K/Q wait (20) | 1.064 | 1.202 | 1.043 | 1.367 | 1.138 | 0.936 | 0.819 | 0.689 | 1.187 | 1.745 | 0.878 |
| call's first step, K (50) | 0.014 | 0.014 | 0.014 | 0.015 | 0.014 | 0.014 | 0.012 | 0.011 | 0.014 | 0.014 | 0.013 |
| later iteration's first step, K (52) | 0.250 | 0.210 | 0.255 | 0.315 | 0.265 | 0.236 | 0.184 | 0.141 | 0.353 | 0.225 | 0.213 |
| other steps, K (54) | 0.768 | 0.948 | 0.742 | 1.008 | 0.828 | 0.654 | 0.587 | 0.500 | 0.788 | 1.476 | 0.619 |
| other steps, Q (55) | 0.006 | 0.005 | 0.006 | 0.005 | 0.005 | 0.005 | 0.006 | 0.006 | 0.006 | 0.005 | 0.006 |
| first steps, Q (51, 53) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 6 parts summed | 1.037 | 1.178 | 1.017 | 1.344 | - | - | 0.789 | 0.659 | 1.160 | 1.720 | 0.852 |
| times entered | 362.9 | 341.9 | 365.9 | 325.8 | 348.0 | 358.3 | 417.9 | 416.0 | 362.3 | 347.9 | 366.1 |
| math (21-26) | 7.511 | 7.465 | 7.517 | 7.038 | 7.373 | 7.578 | 8.039 | 8.627 | 7.418 | 7.456 | 7.559 |
| pop K/V (17) | 0.252 | 0.269 | 0.249 | 0.520 | 0.171 | 0.182 | 0.142 | 0.127 | 0.214 | 0.489 | 0.220 |

The other cases and main (all / producers / consumers / q1 / q4 / heaviest):

| case, tree | whole (20) | call's first K | later first K | other steps K | other steps Q | entered | math | pop K/V |
|---|---|---|---|---|---|---|---|---|
| sol:s5l24, main | 1.000 / 1.107 / 0.984 / 1.277 / 0.781 / 0.426 | 0.013 (heaviest 0.008) | 0.203 / 0.175 / 0.208 / 0.240 / 0.164 / 0.103 | 0.752 / 0.889 / 0.732 / 0.995 / 0.569 / 0.269 | 0.006 | 362.9 | 6.086 | 0.246 |
| rand0.4, ltx-rt | 0.301 / 0.256 / 0.307 / 0.384 / 0.190 / 0.117 | 0.013 (0.006) | 0.132 / 0.100 / 0.136 / 0.168 / 0.072 / 0.026 | 0.115 / 0.107 / 0.116 / 0.164 / 0.056 / 0.014 | 0.007 | 466.2 | 12.036 | 0.059 |
| rand0.4, main | 0.291 (heaviest 0.109) | 0.013 (0.006) | 0.121 (0.022) | 0.116 (0.012) | 0.008 | 466.2 | 10.665 | 0.058 |
| kept:diag, ltx-rt | 0.030 (0.017) | 0.012 | 0.011 | 0.007 | 0.000 | 4.1 | 0.034 | 3.352 |
| kept:diag, main | 0.029 (0.017) | 0.012 | 0.011 | 0.006 | 0.000 | 4.1 | 0.034 | 3.242 |

- Producers wait more than consumers in mid-iteration steps (0.948 against 0.742): a producer's own compute core
  waits while its reader fetches and sends.
- Lighter cores wait more (q1 1.008, q4 0.587, heaviest 0.500 in mid-iteration steps), as #891 found for the
  whole wait. The balance on ltx-rt evens a core's total, not its work on each piece: its heaviest cores wait
  more than main's (0.689 against 0.426).
- Static-exit chips wait most (1.476 in mid-iteration steps): they have less work on the same stream.
- kept:diag has almost no step to wait for (4 entries a call). Its cores wait in `pop_kv` instead, 3.35 ms a
  call: `pop_kv` (`sparse_ring_streaming.hpp:1304-1310`) also waits for the piece it drops, and every piece is
  streamed whatever the mask (producer's DRAM fetch 3.03 ms on diag, 3.07 on Sol). That is row F of the gap table.

## 3. What the K wait waits on

The compute's K buffer is its reader's K/V stream. Reader marks of the same cores, sol:s5l24, ltx-rt, ms a call:

| reader | all | producers | consumers | times a call |
|---|---|---|---|---|
| wait for the ring shard (16) | 0.002 | 0.002 | 0.002 | 16 |
| unit-table wait (29) | 1.109 | - | - | 1 |
| Q push (17) | 0.091 | - | - | 16 marks, 2 pushes |
| mask read + step plan (19, 20) | 0.565 | - | - | 16 iterations |
| K/V stream, whole (21) | 7.824 | 8.001 | 7.798 | 16 |
| producer: DRAM fetch of a piece (23) | - | 3.068 | - | 582 (5.3 µs a piece) |
| producer: waits for every receiver's credit (24) | - | 1.956 | - | 582 (3.4 µs) |
| producer: multicast of K and V (25) | - | 1.328 | - | 582 (2.3 µs) |
| page reserve + grant (22, 31) | 0.239 | 1.289 | 0.086 | 582 / 503 |
| consumer: waits for delivery (26) | - | - | 6.529 | 503 (13.0 µs) |

- A producer streams 582 pieces a call, 36 a ring iteration, and is busy the whole stream: fetch, credit wait,
  multicast and page reserve are 7.64 of its 8.00 ms. Its own serial work on a piece (fetch + multicast) is
  7.6 µs, 4.4 ms a call; waiting for the slowest receiver's credit is 3.4 µs a piece, 1.96 ms a call.
- Iteration start: the reader's order in an iteration is ring wait, Q push (once a pass), mask read, step plan,
  then the K/V stream. The compute gets its plan (its own slot 16, not in the K/Q wait) before the first piece is
  fetched, so its first step waits one piece: 11 µs on the producer's side (5.3 + 3.4 + 2.3), 9-17 µs measured
  (heaviest core 9.4, mean 16.7; main 6.9 and 13.5). Lighter cores wait longer (q1 21 µs): the first piece needs
  every receiver's credit, and a receiver credits only after its own plan.
- Mid-iteration: credits run one piece ahead by design (comment at `sparse_ring_reader.cpp:867`: with a deeper
  lookahead a fast receiver's credits stand in for a slow one's and the multicast overwrites a page the slow core
  has not popped). So a group advances a piece at the pace of its slowest core on that piece, and never faster
  than the producer's 7.6 µs.
- rand0.4 is bound by compute (math 12.0 ms): K is nearly always there (0.26 µs a mid-iteration entry), and the
  heaviest core's iteration start waits 1.7 µs. The producer's credit wait rises to 3.31 ms.

## 4. Cuts

| part | cut | ms a call | a step | a clip | kind | owner |
|---|---|---|---|---|---|---|
| before the first step | D: home rows before the swap lands | ≤0.014 | ≤0.7 ms | ≤0.005 s | measured ceiling | none: proposal to drop (section 1) |
| iteration starts | fetch and send an iteration's first K/V piece before the mask read and plan | ≤0.25 mean, ≤0.14 on a chip's heaviest core | ≤7-12.5 ms | ≤0.05-0.09 s | estimated ceiling from measured parts | none: under the 0.2 ms bar alone |
| mid-iteration lock step | B2: deal a head's work evenly per K/V piece | 0.77 mean, 0.50 on a chip's heaviest core (0.27 on main) | 25-38 ms | 0.18-0.27 s | measured bucket; the saving is #905's to measure | #905 (running) |
| mid-iteration lock step | receivers more than one piece ahead (credits per receiver) | same time as B2: ≤0.50 on a chip's heaviest core | ≤25 ms | ≤0.18 s | estimated ceiling | follow-up, only if B2 leaves 0.2 ms or more |
| Q wait | - | 0.006 | 0.3 ms | 0.002 s | measured | none |

- A wait on a core that is not its chip's last saves no op time when removed; the heaviest-core column is the
  better guide. #874 fitted B2 at 0.26 ms a call median (0.76 mean, bound 0.97) on a CPU model; the heaviest
  cores' 0.50 ms measured here is inside that range.
- The iteration-start cut and the deeper lookahead both rewrite the reader's K/V stream loop; if one is built,
  build both. The lookahead needs more K/V pages a core, and #820/#837's L1 budget is already short.

## 5. Beside #873 and #891

| ms a call, sol:s5l24 | #873 main (242186) | #891 ltx-rt / main (242320) | here ltx-rt / main (242395) |
|---|---|---|---|
| unprofiled total | 11.65 | 13.211 / 11.770 | 13.221 / 11.778 |
| profiler cost | 0.37 | 0.307 / 0.228 | 0.303 / 0.258 |
| K/Q wait (slot 20) | 0.973 (0.974 swap off) | 1.039 / 0.972 | 1.064 / 1.000; 6 parts 1.037 / 0.974 |
| math quarters of the wait, q1-q4 | - | 1.35 / 1.12 / 0.91 / 0.79 | 1.367 / 1.138 / 0.936 / 0.819 |
| unit-table wait (reader slot 29) | 1.01 | - | 1.109 / 1.108 |

- Slot 20 here is 0.025 higher than #891's on both trees: the split's extra clock reads inside the wait. The six
  parts sum to #891's slot 20 (1.037 against 1.039; 0.974 against 0.972).
- #891's floor of 0.79 ms (the heaviest quarter) splits into 0.012 before the first step, 0.184 at iteration
  starts and 0.593 in mid-iteration steps. #891's "about 0.25 ms is cores idling behind slower cores" was the
  spread between quarters; the split shows the heaviest cores idle behind slower cores too, piece by piece.
- Other unprofiled totals here: rand0.4 16.009 ltx-rt / 14.735 main (#840 main 14.374); kept:diag 7.331 / 7.268.

Buckets of the profiled call, ltx-rt, ms (sol:s5l24 / rand0.4 / kept:diag); they sum to the profiled total:

| bucket | sol | rand0.4 | diag |
|---|---|---|---|
| compute on kept tiles | 7.536 | 12.062 | 0.059 |
| ring K/V transfer | 0.002 | 0.001 | 1.255 |
| balance pre-pass (compute waits for the unit table) | 1.121 | 0.444 | 0.409 |
| mask read + step plan (compute waits) | 0.421 | 0.226 | 0.634 |
| member tables | 0.785 | 0.882 | 0.640 |
| compute waits for K/Q | 1.064 | 0.301 | 0.030 |
| popping K/V | 0.252 | 0.059 | 3.352 |
| waits for V | 0.007 | 0.009 | 0.000 |
| chip's last core minus mean core | 1.062 | 1.448 | 0.798 |
| slowest chip minus mean chip | 0.571 | 0.133 | 0.073 |
| loop code + profiler clock reads | 0.488 | 0.879 | 0.102 |
| launch and finish | 0.215 | 0.323 | 0.082 |
| profiled total | 13.524 | 16.767 | 7.434 |
| unprofiled total | 13.221 | 16.009 | 7.331 |
| profiler cost (inside "loop code + clock reads") | 0.303 | 0.758 | 0.103 |

## 6. Checks

- ab-check, K/Q wait (the compute's 363 per-step waits for K and Q, slot 20): 1.064 ms x 50 = 53.2 ms a step.
  No A/B on record removes this wait. The nearest, #873's swap-off arm, saved 0 ms of it (0.973 on, 0.974 off);
  `fasth3-reconcile bucket` flags that pair (53.2 ms gap). Reconciled: that A/B removed the row swap, not the
  wait, and the split agrees with it: the part a swap could delay (before the first step) is 0.014 ms.
  #905's device A/B of B2 is the first that removes part of it.
- ab-check, before the first step: 0.014 ms x 50 = 0.7 ms a step against #873's 0 ms: passes.
- ab-check, mid-iteration K wait on a chip's heaviest core: 0.500 ms x 50 = 25 ms a step against #874's B2 model
  (median 0.26 ms a call = 13 ms a step; a model, not an A/B): passes (12 ms apart).
- ab-check, iteration-start K wait (0.250 ms x 50 = 12.5 ms a step): no A/B or ablation on record.
- Profiler cost as a bucket: 0.303 ms (ltx-rt Sol), 0.258 (main Sol), 0.758 / 0.564 (rand0.4), 0.103 / 0.010
  (diag); of it 0.027 / 0.026 is inside the K/Q wait.
- reconcile (#873's line, nothing lands here): clip 13.15 s = 0.1 + 1.4 + 7 x 1.414 + 1.35 + 0.35, residue
  0.05 s.
- gap: 10 s clip 13.15 s against 3.7 s, 9.45 s open. This task cuts nothing. Open cuts, seconds a clip at 8
  forwards (gap table, `/home/smarton/fasth3/private/gap-table/index.html`): 4 forwards 5.7 (measured, #893);
  low-res first steps 1.4-3.0 (measured, #875, #884); non-attention matmuls 1.2-1.4 (measured, #857); 10% kept
  1.0 (measured a call, #900); plan cache ≤0.53 (#901); member tables 0.08-0.16 (#904); E ≤0.72 (estimate); VAE
  0.6 (#894, #903); A + A2 0.64 (measured, #871); B2 0.10-0.31 (model, #905; the 0.18-0.27 s measured here is the
  same time); to_out by rows 0.24 (#809); F ≤0.10; D ≤0.04, measured here at ≤0.005; iteration starts ≤0.05-0.09
  (estimated here, no owner). No cut on record: 4.6 s of non-attention work.

## 7. Record

- Exabox: Slurm 242395 on bh-glx-120-a06u08, 19:14:25-19:24:50 PST 11-27, COMPLETED, rc 0, 10.4 box-minutes of
  a 15-minute limit; four arms (ltx-rt and main, profiled and not), 3 rows each. Nothing of this task is left in
  Slurm. The spec's one job; no second job ran.
- Data: `/home/smarton/fasth3/data/exabox/t912-kqsplit-1128T031348/` (`out_rtprofb`, `out_mprofb`: `kq.txt`,
  `table.txt`, `balance.txt`; `out_rt`, `out_base`: no profiler).
- Marks: local branch `ttp/t912-continue-per-step-marks-for-the-k-q-wait` (c076546c5a2, on #891's ab241af9c05),
  not pushed; `marks912.diff` beside this file. Scripts: `kq912.py` (the tables), `kq2.sh` (rerun it on a fetched
  run), `mkpack912.sh`, `finish912.sh`, `wait912.sh`; job script `tt-project/t891/exa891.sh`.
