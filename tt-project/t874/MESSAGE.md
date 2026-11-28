# t874: cuts B (balance by steps) and C (member tables) of the sparse ring call, sized on CPU

2026-11-27 PST. CPU only: #840's per-core profile (main ce7d111b5cdd, mask sol:s5l24, 10 s shape) and the 10
served-recipe masks. No device job. Nothing lands. Nothing is closed or dropped.

## Answer

| cut | a call | a sparse step (x50) | 10 s clip (x400) | effort to a first device test | recommend |
|---|---|---|---|---|---|
| B1. step-aware unit cost in today's planner (what the spec asked) | **-0.49 ms** (10-mask mean; 0.00 on the profiled mask; -3.59 to +0.21) | -25 ms | -0.20 s | 0.5 agent-day | no: it saves nothing |
| B2. deal a head's units so its cores are even per K/V piece, not in total | 0.26 ms median, 0.76 mean (0 on 3 masks, 4.7 on step 1 layer 0; 0.22 on the profiled mask); bound 0.97 | 13 to 38 ms | 0.10 to 0.31 s | 3-4 agent-days; its longer pre-pass is not sized | not yet: check the model on step 1 layer 0 first (one timing job) |
| B3. less load on the two-head cores | 0.08 ms (bound; they are last on 3 of 10 masks, by 0.06-0.49) | 4 ms | 0.03 s | with B2 | only with B2 |
| C1. cheaper table build on the compute core (one test for a piece's 4 blocks; or the reader marks member units) | 0.2 to 0.4 ms (estimate) | 10 to 20 ms | 0.08 to 0.16 s | 1 agent-day (+1 with the reader's marks) | yes, first |
| C2. tables built by the reader (ceiling: free for compute) | up to 0.70 ms (0.44-0.92 by mask) | up to 35 ms | up to 0.28 s | 3 agent-days | after C1's A/B confirms the model |

Savings are the model's, scaled to the call without the profiler (x0.978). The spec's x48 / x384 gives 4% less
(#872: 50 sparse layers, 400 calls a clip). B2 and C were not simulated together: at most their sum. B overlaps
D (the swap between chips, #873): do not add them.

**"Build once" has nothing to remove.** Within a call no table is built twice: each of a core's 316-332 builds
(308 on a one-head core = 154 steps x 2 passes) has its own units and pieces. Only the block-count part repeats
(154 distinct, built 308 times: about 0.03 ms). Across layers the masks differ. Across forwards a layer's mask
changes by 4.4-11.3% of all bits between step 1 and step 5 (about 21% are kept), so tables cannot be kept
without held masks (#773, #872). The time is the scan: every build visits every unit of the pass for every piece
(5,405 unit-piece visits a core a call, 4 bit tests each); 1,566 unit visits end as a member and 42 of 308
builds find no member at all.

## Why B1 saves nothing

- The one-head cores of a head form a chain on one K/V stream and run in lock step: a chain's cores end within
  0.02 ms of each other. So the profile's 1.05 ms "last core - mean core" is a spread between head chains and
  the two-head cores (which end 1.2 ms earlier on average), not uneven totals inside a chain.
- A chain pays, per K/V piece, for its slowest core. Evening the totals does not even the pieces: on the
  critical chip the cores wait 1.8 ms a call for the slowest core of each step (2.9 ms against their own totals).
- With the fitted cost a unit's fixed part is about 175 blocks' worth against today's 54, loads look more even,
  so the planner swaps less (10-14 swapped row blocks down to 8-10) and more chips keep the static split. On
  the model that costs more than it gains.

## Model and check against the profile (step 1 of the spec)

- `replay874.py`: Python port of the balance plan (`sparse_ring_balance_plan.hpp`) and of the compute kernel's
  step structure. Against #840's per-core counts on sol:s5l24: calls (308) and pops (592) exact on one-head
  cores, pops exact on 6 of 8 ring positions, steps within 0.7% a core.
- `fit874.py`: core work = linear in step groups, members, tiles, pooled steps, units, calls, pops (R2 0.968,
  RMS 0.08 ms of 6.93); member tables = 0.19 us a build + 0.116 us a unit-piece visit + 0.008 us a tile
  (R2 0.971; 0.63 of the 0.77 ms is visits). Chain simulation: 4-piece K/V buffer, measured DRAM fetch
  (2.94 ms a call) and per-head multicast time (0.71-2.09 ms a call, the same on every chip).
- Predicted against measured on sol:s5l24 (profiled ms): chain end times r 0.974, RMS 0.16 ms (448 chains);
  two-head cores r 0.968, RMS 0.17 ms; last core of the slowest chip 11.77 against 11.80; last core - mean core
  1.09 against 1.05; slowest chip - mean chip 0.47 against 0.63 (0.16 ms not modelled).
- Predicted on the 10 masks: call 11.8-12.9 ms (16.9 on step 1 layer 0), last core - mean core 0.87-2.28
  (mean 1.46), slowest chip - mean chip 0.27-0.69 (4.14 on step 1 layer 0).

Per mask, profiled ms a call (saving = base - variant; data `fit874.json`):

| mask | kept | base call | B1 | B2 | B2 bound | tables free | tables at 1/3 | swap off | two-head last |
|---|---|---|---|---|---|---|---|---|---|
| s1 l0 | 22.3% | 16.91 | -0.51 | +4.83 | +5.36 | +0.73 | +0.49 | 0.00 | 11.21 |
| s1 l12 | 21.3% | 12.27 | 0.00 | +1.21 | +1.49 | +0.61 | +0.41 | -0.69 | 10.78 |
| s1 l24 | 21.3% | 12.18 | 0.00 | +0.60 | +0.95 | +0.59 | +0.42 | -0.63 | 10.50 |
| s1 l36 | 22.3% | 12.04 | -0.42 | 0.00 | 0.00 | +0.85 | +0.57 | -1.72 | 12.04 |
| s1 l48 | 21.1% | 12.85 | +0.21 | 0.00 | 0.00 | +0.95 | +0.63 | -1.18 | 12.85 |
| s5 l0 | 21.8% | 12.10 | -3.67 | +0.16 | +0.44 | +0.49 | +0.33 | -1.00 | 10.45 |
| s5 l12 | 21.8% | 12.04 | -0.14 | +0.47 | +0.83 | +0.75 | +0.50 | -0.74 | 11.21 |
| s5 l24 (profiled) | 20.8% | 11.77 | 0.00 | +0.23 | +0.58 | +0.45 | +0.30 | -0.95 | 10.07 |
| s5 l36 | 22.8% | 12.32 | +0.10 | +0.30 | +0.33 | +0.84 | +0.56 | -0.99 | 11.99 |
| s5 l48 | 20.2% | 12.63 | -0.59 | 0.00 | 0.00 | +0.91 | +0.64 | -1.35 | 12.63 |
| mean | | 12.71 | -0.50 | +0.78 | +1.00 | +0.71 | +0.48 | -0.92 | |

Other bounds (10-mask mean, profiled): every chain at its chip's mean chain end 1.67 ms (moving work between
heads: needs the factory's fixed head-to-core split to follow the mask; not sized as a cut); every head's
multicast as fast as the fastest head's 0.12 ms; dealing units in plain Q-block order instead of today's deal
-0.73 ms (today's deal already helps).

## ab-check (correction #1221)

- Member tables (`step_pieces` builds + block counts + key-bias wait; one of three threads timed), 0.77 ms a
  call profiled: **no A/B on record**. #773's A/B (0 ms at 10 s) skipped the mask computation outside the op,
  not this (#872). The C1 device A/B settles it.
- Last core - mean core 1.05 and slowest chip - mean chip 0.63: the only A/B of the balance at this shape is
  #873's swap off against on: +0.651 ms a call (31 ms a step at 48 calls) on sol:s5l24, unprofiled. The model
  says the swap shortens the last core by 0.93 ms (unprofiled). The 0.28 ms between them (13 ms a step,
  `fasth3-reconcile bucket` passes) fits what the swap costs in pre-pass and K/Q wait (#840 bounds that at
  1.40 ms); #873's exabox arms measure both sides. #764's A/B of the whole load balance (10.4 to 7.6 ms a call)
  was at 6 s and is not comparable.
- Profiler overhead: 0.27 ms a call (12.05 profiled, 11.78 without), 2.3%; savings above are x0.978.

## Reconcile and what is left of the gap

- Call: predicted last core 11.77 + launch and finish 0.26 = 12.03 ms against 12.05 profiled; residue 0.02.
- Step (on record): 1414 ms = 50 x 14.2 (attention with its host pre-pass) + 50 x 14.0 (rest of a layer),
  residue 4 ms. Clip (#764): 13.15 s = preamble 0.1 + first step 1.4 + 7 x 1.414 + VAE 1.35 + other 0.35,
  residue 0.05 s.
- 1.55x target: dense step 1886 ms, 1217 needed, 1414 today, about 1337 with #66705 and the row-max cut.
  C1 brings 1317-1327 ms (1.42-1.43x). C1 and B2 together, at best, 1279-1314 ms (1.44-1.47x). **62 to 97 ms a
  step (1.2-1.9 ms a call) is still missing**; it has to come from D, E or the non-attention half.
- NVIDIA 3.7 s: 13.15 s today, about 12.5 s with #66705 and the row-max cut. B2 and C1 take 0.18-0.47 s more:
  about 12.0-12.3 s. **8.3-8.6 s of the gap stays**; B and C close 2-5% of today's 9.45 s.

## Assumptions

- The time model is fitted and checked on one mask (sol:s5l24). The other nine are predictions. Step 1 layer 0
  (16.9 ms, 4.1 ms slower chip) is far outside the fitted range and carries most of B2's mean.
- Chains in lock step with a 4-piece buffer; linear times; step counts within 0.7%; on ring positions 0 and 7
  the replay's swap choice differs from the device's by 19-70 pops a chip.
- B2's deal needs a cost per unit per K region on the balance core; its extra pre-pass time (the pre-pass is
  1.13 ms on the critical path) is not counted. B2 as simulated is one greedy deal, not a tuned one.
- C1's 0.2-0.4 ms: non-member visits cost a quarter (one test for 4 blocks), 42-71% of visits are non-member,
  and the fit's split of the table time (visits 0.63, tiles 0.08, per build 0.06) holds; these regressors are
  correlated. C2 assumes the reader's time is free and the plan read does not grow.
- All three TRISC threads build the tables; the profile times one.

## Proposed tasks

1. **C1 (1 agent-day to a device A/B):** in `step_pieces` (`compute/sparse_ring_streaming.hpp:1351-1403`) read
   a piece's 4 kept bits at once (a nibble form of `block_kept`) and skip the unit when it is 0; build
   `blk_tiles` / `bias_cols` once for both passes. Output stays bit-identical. Unprofiled A/B on sol:s5l24 and
   sol:s1l48 by #873's pack method. Expected 0.2-0.3 ms a call; a second arm with the reader marking member
   units per piece (`dataflow/sparse_ring_reader.cpp:608-698`) up to 0.4.
2. **Model check (one timing job, no code):** unprofiled call time on masks s1l0, s1l48 and s5l24. The model
   says 16.8, 12.8 and 11.76 ms. If s1l0 is that slow, B2 is worth 4.7 ms a call on such layers and moves up.
3. **B2 (3-4 agent-days, after 2):** reader posts unit costs per K region (`sparse_ring_reader.cpp:468-480`);
   `deal` / `improve` / `plan_unit_tables` (`sparse_ring_balance_plan.hpp:381-424`) place the heaviest unit
   where it adds least to the chain's per-region peak; `sparse_ring_balance.cpp` page format.
4. **C2 (3 agent-days, after 1):** the reader writes each step's member lists into the plan pages.

## Files

- Scripts: `tt-project/t874/replay874.py`, `check874.py`, `fit874.py`, `twohead874.py`, `percore874.py`.
- Data: `/home/smarton/fasth3/data/t874/fit874.json` (fit, check, 10 masks x 8 variants), `twohead874.jsonl`,
  `percore_mprofg.json` (#840's per-core rows). Masks: `/home/smarton/fasth3/data/t764/masks/f243/`.
- Run: `tt-project/harness/bin/fasth3-cpu python_env/bin/python3 tt-project/t874/fit874.py <percore.json>
  <profiled mask> <out.json> <masks...>` (about 1 min a mask).
