# t891: what the 1.13 ms balance pre-pass is (o93; follow-up of #872)

Op `ttnn.transformer.sparse_ring_sdpa`, 10 s shape, 32 chips, 110 SDPA cores a chip. Mask cases `sol:s5l24`
(Sol mask step 5 layer 24, 21.8% kept) and `kept:diag`. One exabox profile job (Slurm 242320, node
bh-glx-120-a06u08, 18:26-18:35 PST 11-27), marks inside `sparse_ring_balance.cpp` on top of #840's marks, on
ltx-rt (d7b4928b5cae) and on main (ce7d111b5cdd); the same job measured both without the profiler.

## 1. Answer

**It is planning.** Of the 1.12 ms a call, 0.88 ms is the balance kernel computing on one core a chip, and 0.72 ms
of that is `plan_unit_tables` alone. Waiting for the SDPA cores to read their mask rows and post costs is 0.21 ms.
The cost exchange between the chips of a ring is 0.012 ms. Writing and releasing the tables is 0.011 ms.
**There is no contention with the swap's sends**: the tables are released before the kernel waits for any
swapped row (that wait is 0.000 ms at the release).

**Why the table is 0.77 ms later on 28 chips:** #872's labels were wrong. Only 8 chips import rows (0, 4, ...,
28), not 28. The difference is `plan_unit_tables`: it runs in full on 28 chips (0.80-0.82 ms from the swaps
placed to the plan done) and leaves early on 4 chips (17, 21, 25, 29; 0.046 ms), where the fixed split is already
within 20% of the bound (`kStaticSlack`, `sparse_ring_balance_plan.hpp`). The same exit is taken on every chip
with the diag mask (0.043 ms). The exit has no mark of its own: this is the code read beside matching times.

Those 4 chips do not finish sooner. Their cores wait 0.86 ms longer for K/Q and 0.27 ms longer popping K/V, and
their mean core ends at 11.85 ms against 11.64 on the 20 others. They are not the op's slowest chips either
(chips 1, 13, 9, 5 are, at 13.26-13.31 ms; the 4 end at 12.90-12.93).

## 2. What a plan cache could skip (calls that reuse a held mask)

| | ms a call | ms a sparse step (50 calls) | s a 10 s clip (350 calls) |
|---|---|---|---|
| Ceiling: planning 0.88 + cost reads 0.21 + exchange 0.012 | 1.10 | 55 | 0.385 |
| Estimated net (not measured) | about 0.73 | about 36 | about 0.26 |
| Stays: writing and releasing the tables | 0.011 | 0.6 | 0.004 |

Why the net is lower: the first K/V slices from other chips land at 2.23-2.28 ms whatever the mask (ring
reader marks: 1.36, 2.23-2.28, 3.10-3.19, 3.56-3.69 ms on Sol; 1.37, 2.25, 3.14, 3.60 on diag). Today ring
iteration 1 starts at 2.98-3.00 ms on 28 chips. With the pre-pass gone, compute would reach the first slice from
another chip at about 1.9 ms and wait about 0.37 ms for the ring. This is an estimate from the marks; an A/B of
the cache would measure it.

Beside #872's figure (up to 1.52 ms a call, 76 ms a step, 0.53 s a clip): that is this pre-pass (1.13) plus the
mask read and step plan on the SDPA cores (0.39), which this task did not profile further. With the same ring
limit its net is about 1.1 ms a call (57 ms a step, 0.40 s a clip), also an estimate.

Calls that cannot reuse a mask (the first 50 of a clip): `plan_unit_tables` plans each head by itself ("a head's
units stay on its static-split cores"), so the heads could be planned in parallel on their own cores instead of
one after another on the balance core. Not sized.

## 3. Balance kernel, mark by mark (sol:s5l24, ms a call)

Both arms agree within 0.002 ms; where two values are given they are ltx-rt / main.

| Interval | 8 chips that import | 24 that do not | all 32 | part |
|---|---|---|---|---|
| set-up | 0.002 | 0.002 | 0.002 | other |
| WAIT every SDPA core's unit costs | 0.209 | 0.209 | 0.209 | cost reads |
| read own cost page | 0.001 | 0.001 | 0.001 | exchange |
| copy costs, row sums | 0.031 | 0.031 | 0.031 | planning |
| write row costs to own page, signal | 0.001 | 0.001 | 0.001 | exchange |
| WAIT the 7 other chips' pages | 0.007 | 0.008 | 0.008 | exchange |
| read the 7 pages | 0.002 | 0.002 | 0.002 | exchange |
| chip loads, sort rows | 0.120 | 0.120 | 0.120 | planning |
| `place_swaps` | 0.014 | 0.014 | 0.014 | planning |
| write partner page, signal | 0.002 | 0.002 | 0.002 | swap set-up |
| imported slots take partner costs | 0.005 | 0.001 | 0.002 | planning |
| `plan_unit_tables` | 0.790 | 0.691 | 0.716 | planning |
| write unit tables to SDPA cores | 0.004 | 0.004 | 0.004 | delivery |
| release the tables | 0.006 | 0.006 | 0.006 | delivery |
| **tables released at** | 1.194 | 1.091 | 1.117 | |
| WAIT imports arrive | 0.000 | 0.000 | 0.000 | after the release |
| WAIT outputs of imported rows | 10.541 / 9.029 | 0.000 | 2.635 / 2.257 | after the release |
| WAIT returns arrive | 0.738 / 0.603 | 0.000 | 0.185 / 0.151 | after the release |

Sums over all chips: planning 0.88, cost reads 0.21, exchange 0.012, delivery 0.011, swap set-up 0.003, other
0.002 = 1.12.

By chip class, time since the kernel's start (ms; ltx-rt / main where they differ):

| chips | costs in | pages in | swaps placed | plan done | tables released | K/Q wait of their cores |
|---|---|---|---|---|---|---|
| 8 that import | 0.210 | 0.250 | 0.385 | 1.183 | 1.194 | 1.157 / 1.032 |
| 20 others | 0.210 | 0.252 | 0.387 | 1.211 | 1.222 | 0.856 / 0.804 |
| 4 with the early exit (17, 21, 25, 29) | 0.210 | 0.247 | 0.383 | 0.429 | 0.441 | 1.717 / 1.695 |

kept:diag (no swaps, every chip takes the early exit): tables released at 0.405 = cost reads 0.208 + planning
0.170 (chip loads and sort 0.085, `plan_unit_tables` 0.043, copy 0.031, `place_swaps` 0.010) + exchange 0.012 +
delivery 0.010 + swap set-up 0.003 + other 0.002.

## 4. Beside #840's, #872's and #873's buckets (sol:s5l24, ms a call)

| | #840/#872 main | #873 main | this job, main | this job, ltx-rt |
|---|---|---|---|---|
| whole call, no profiler | 11.78 | 11.65 | 11.770 | 13.211 |
| profiler's own cost | 0.27 | 0.37 | 0.228 | 0.307 |
| mask pass | 2.28 | 2.28 | 2.274 | 2.329 |
| - balance pre-pass | 1.13 | 1.13 | 1.120 | 1.121 |
| - mask read and step plan | 0.39 | | 0.385 | 0.422 |
| - member tables | 0.77 | | 0.769 | 0.786 |
| compute | | 6.12 | 6.118 | 7.563 |
| wait for K/Q | | 0.97 | 0.972 | 1.039 |
| popping K/V | | 0.25 | 0.246 | 0.251 |
| chip's last core after its mean core | | 1.05 | 1.047 | 1.061 |
| slowest chip after the mean chip | | 0.63 | 0.629 | 0.568 |

Main's column is as profiled (sum 11.998 with loop code and clock reads 0.483, launch and finish 0.212, ring
K/V 0.011, V wait 0.006). The ltx-rt column is scaled to the call without the profiler (rest 0.392).
kept:diag without the profiler: 7.317 main, 7.324 ltx-rt.

## 5. The K/Q wait (update of 18:20 PST; beside #873's table)

The update asked for new reader marks between the table receipt and the first K/Q delivery. It reached this task
after the one batch had run, so there are no new reader marks. The marks of this job already answer the first
half:

- **The K/Q wait is not a wait behind the unit table.** The compute kernel enters it 363 times a call, once per
  step; the 0.97 ms (1.04 on ltx-rt) is the sum. #873's text ("then 0.97 ms for its reader's first K/Q") reads it
  as one wait before the first row; that is wrong. From the table's receipt to the compute holding its first plan
  is about 0.08 ms.
- About 0.25 ms of it is lighter cores idling behind slower cores of the same K stream: one producer core per
  head group sends a piece only when every receiver has granted room. Cores sorted by their math time, lightest
  quarter first, wait 1.35 / 1.12 / 0.91 / 0.79 ms (ltx-rt, 3520 cores; slope -0.46 ms of wait per ms of math,
  correlation -0.38). Producers (14 a chip) wait 1.96 ms a call for receivers' credit.
- About 0.79 ms is a floor that even the heaviest quarter pays. These marks cannot split it (first step of each
  of the 16 ring iterations against later steps; K against Q against scratch space).
- It fits #873's cases: 0.03 on diag (4 steps a call), 0.25 on rand0.4 (even loads), 0.97 on Sol (uneven loads),
  and no change with the cross-chip swap off (the swap evens chips, not the cores of one K stream).

For #892: a cut has to aim at the K supply and the pacing of a head group, not at the table. If its source
reading does not decide, the follow-up "per-step marks for the K/Q wait floor" is the second job.

## 6. Checks

- ab-check, balance pre-pass (all of the intervals above up to the release): 1.121 ms x 50 = 56.0 ms a step
  against #773's held mode, 0 ms at 10 s (13 ms at 6 s). `fasth3-reconcile bucket` flags the gap. Reconciled by
  #872: held mode patched the model's `SolPrepass.forward`, not this kernel, and skipped none of it. No A/B on
  record removes the kernel pre-pass alone.
- ab-check, row sort + `place_swaps` + partner page: 0.138 ms x 50 = 6.9 ms a step against #873's swap-off
  profile difference of 0.12 ms a call (6.0 ms a step): passes.
- Profiler cost as a bucket: 0.307 ms (ltx-rt), 0.228 (main).
- reconcile (#873's line, nothing lands here): clip 13.15 s = 0.1 + 1.4 + 7 x 1.414 + 1.35 + 0.35, residue
  0.05 s.
- gap: 10 s clip 13.15 s against 3.7 s, 9.45 s open. This cut: 0.26 s estimated (ceiling 0.385 s). The other open
  cuts are in `/home/smarton/fasth3/private/gap-table/index.html`.

## 7. Record

- Exabox: Slurm 242319 on bh-glx-120-a07u02, 17:57:38-17:57:48 PST 11-27: the wrapper's chip check failed (8 of
  32 chips read 0xffffffff), exit 30, nothing measured. Slurm 242320 on bh-glx-120-a06u08, 18:26:22-18:35:28 PST
  11-27, rc 0, 9.1 box-minutes: the profile job. Nothing of this task is left in Slurm.
- The update's move to a07u02 was not done: 242320 had already run, and `submit.sh nodes` lists a07u02 as unfit.
- Data: `/home/smarton/fasth3/data/exabox/t891-balmarks-1128T015503/` (`out_rtprofb`, `out_mprofb`: `balance.txt`,
  `table.txt`; `out_rt`, `out_base`: no profiler).
- Marks: local branch `ttp/t891-balance-marks` (ab241af9c05), not pushed. Scripts: `prof891.py`, `exa891.sh`,
  `reduce891.py`, `finish891.sh`, `kq891.py` (K/Q wait per core).
