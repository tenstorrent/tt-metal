# t820: sparse_ring_sdpa at 10 s, redesign of the fixed part: design budget and verdict

Run 3121, 2026-11-27 07:11-07:50 PST. Branch `ttp/t820-sparse-ring-sdpa-at-10-s-redesign-to-rem`, head 43c58ec30684
(#767's cut on origin/main ce7d111b5cdd). No code change, no build, no device job.
Corrected in run 3149 (task #837, 2026-11-27 08:20-08:40 PST) after review #831: the L1 table counted the shared step
scratch at half its size and for too few members, and the model had the K shards in the wrong ring order. The L1
table, every model row, the gate result and the half-precision bullet below are the corrected ones. The verdict
stands and is firmer: no one-pass layout that fits is faster than today.

**Verdict: stop (spec step 2). Neither option reaches 2 ms per call on the Sol tau 1.0 mask at 10 s with identical
output. Nothing was built.**

Shape: 10Eros H3 10 s, 9600 rows per device, 14 heads, block 64, q_chunk 64, k_chunk 256, ring 8 on 4x8, LoFi.
Mask: `/home/smarton/fasth3/data/t764/masks/f243/mask_sol_step5_layer24.npz` (Sol tau 1.0, density 0.208), shard 1.
Measured starting point (#767, not re-measured): 11.7 ms per call traced; dense 23.5.

## Why the "fixed floor" is not there on the Sol mask

#767's fit (6.0 ms + 21.5 ms x density) has its 6.0 ms from near-empty masks, where the cores idle: there the K/V ring
gather (3.9 ms) and the second K/V pass (2.3 ms, producer-bound) are what the op waits on. On Sol tau 1.0 the cores
are busy the whole time (#767's profile: compute kernel 10.1 ms mean, 11.7 max; K/Q wait 0.97 ms mean), so the gather
and the stream hide behind compute. The stream model puts the bound of everything on the stream side (an instant
producer with an endless buffer) at 0.8 ms per call.

## Option (i): one pass at 10 s

10 s has 150 Q blocks x 14 heads = 2100 units on 110 cores: 19 per core on 100 cores, 20 on 10. Today 2 passes of 10.

L1 budget (`l1budget820.py`; Blackhole L1 1,536 KB, CB base 112,576, H3 opens the mesh with l1_small 65,536 so
1,390,656 B usable; fixed small buffers 70,676):

The step scratch: the kernel keeps two scratch buffers per member of a step alive from S2b to S4 (`cb_max_scratch`
and `cb_exp_max_diff`, 2 tiles of 2,048 B each: 8,192 B per member). Today they sit in each unit's slot. Shared, they
must hold every member of the largest step, and a step is not capped at g members: `res_run_groups`
(`sparse_ring_streaming.hpp:107`) packs members until kQkCap tiles are full, and a member can be as narrow as 4
tiles, so a step holds up to g x 4 members (g x 8 with pair steps), in the end every resident unit. The table gives
both sizes: as the kernel packs steps today, and with steps capped at g members, which is a kernel change that adds
kernel steps (its cost is in the second table below).

| per-unit state | K/V buffer and step layout | fixed B, without the step scratch | as packed today: scratch B, units that fit, short for 20 by | steps capped at g members: scratch B, units that fit, short for 20 by |
|---|---|---|---|---|
| today 69,632 B (scratch in the slot) | 4 pages, pair steps, group 4 (today's 10 s layout) | 611,348 | 0; 11; 613,332 B | |
| today 69,632 B | 2 pages, single steps, group 2 | 275,476 | 0; 16; 277,460 B | |
| 61,440 B (the two step scratch buffers shared) | 4 pages, pair steps, group 4 | 611,348 | 163,840; 11; 613,332 B | 32,768; 12; 482,260 B |
| 61,440 B | 3 pages, single steps, group 4 | 410,644 | 131,072; 14; 379,860 B | 32,768; 15; 281,556 B |
| 61,440 B | 2 pages, single steps, group 2 | 275,476 | 65,536; 17; 179,156 B | 16,384; 17; 130,004 B |
| 61,440 B | 2 pages, single steps, group 1 | 242,708 | 32,768; 18; 113,620 B | 8,192; 18; 89,044 B |
| 61,440 B | 1 page, single steps, group 1 | 173,076 | 32,768; 19; 43,988 B | 8,192; 19; 19,412 B |
| 49,152 B + 16,384 shared (row sums and maxima packed as columns; no kernel does this) | 4 pages, pair steps, group 4 | 627,732 | 163,840; 13; 383,956 B | 32,768; 14; 252,884 B |
| 49,152 B + 16,384 shared | 3 pages, pair steps, group 4 | 558,100 | 163,840; 14; 314,324 B | 32,768; 16; 183,252 B |
| 49,152 B + 16,384 shared | 2 pages, pair steps, group 4 | 488,468 | 163,840; 15; 244,692 B | 32,768; 17; 113,620 B |
| 49,152 B + 16,384 shared | 2 pages, pair steps, group 2 | 357,396 | 131,072; 18; 80,852 B | 16,384; 20; fits, 33,836 B spare |

Per-unit state today: Q 16,384 + output Float32 32,768 + row sum Float32 8,192 + row max 4,096 + two scratch 8,192.
Float32 state stays (identical output). Whole grid: the state of 2100 units is 129.0 MB of the 153.0 MB of L1 on 110
cores, which leaves 217,710 B per core for K/V, work, scratch and small buffers; pair steps need 611,348.

Does any one-pass layout fit? As the kernel packs steps today: none at l1_small 65,536 (with group 4 and pair steps
sharing the scratch saves nothing, since every unit can be a member of one step; with smaller groups it saves up to
98,304 B, not enough). With two kernel changes that do not exist (packed state, and
steps capped at 2 members) one fits: 2 pages, pair steps, group 2, 33,836 B spare. The model puts it at 10.85 ms of
pass time against today's 6.81: slower. With l1_small 0 (H3 opens the mesh with 65,536) the 1-page single-step
layout also fits, as packed today, with 21,548 B spare: 10.29 ms, slower.

Time, stream model (`sim820.py`, ms of pass time per call, mean over head groups; the model reads about 1 ms per pass
under the device, so compare rows, not absolute values):

| layout (steps as packed today) | pass time | against today |
|---|---|---|
| today: 2 passes, pair steps, 4 pages | 3.33 + 3.48 = 6.81 | |
| 1 pass, single steps, 2 pages (17 units fit; 20 are 179,156 B short) | 7.24 | +0.43, less 0.85 ms of one pass's fixed work = about 0.4 ms saved if it fit |
| 1 pass, single steps, 1 page (19 units fit; 20 are 43,988 B short) | 10.29 | slower |
| 1 pass, pair steps, 2 pages (packed state: 80,852 B short) | 8.27 | slower |
| 1 pass, pair steps, 3 pages | 7.22 | slower |
| 1 pass, pair steps, 4 pages (613,332 B short) | 5.68 | -1.13, with 0.85 fixed = about 2.0 ms saved |
| 2 passes, single steps, 2 pages | 4.39 + 4.57 = 8.96 | pair steps on the 4-page buffer are worth 2.2 ms together |
| 2 passes, pair steps, 2 pages | 5.56 + 5.77 = 11.33 | with pair steps the 4-page buffer is worth 4.5 ms; on 2 pages pair steps lose to single steps |

The same layouts with steps capped at g members (`cap820.sh`; each kernel step the cap adds is counted at one sync
and one table, 4.7 us):

| layout, steps capped at g members | pass time | as packed today | kernel steps added per step with a kept block |
|---|---|---|---|
| 1 pass, single steps, 2 pages, 2 members (130,004 B short) | 9.49 | 7.24 | 1.62 |
| 1 pass, single steps, 1 page, 1 member (19,412 B short) | 15.87 | 10.29 | 3.25 |
| 1 pass, pair steps, 2 pages, 2 members (packed state: fits, 33,836 B spare) | 10.85 | 8.27 | 3.41 |
| 1 pass, pair steps, 3 pages, 4 members | 8.48 | 7.22 | 1.67 |
| 1 pass, pair steps, 4 pages, 4 members (482,260 B short) | 6.81 | 5.68 | 1.67 |
| today's 2 passes, 4 members | 3.84 + 4.04 = 7.88 | 6.81 | 0.76 |

The model charges one kernel step per stream step when there is no cap, so for the group 1 and 2 layouts it leaves
out the steps today's packing by tiles would itself add: those rows, capped or not, read faster than they would run.

So the cap costs more than the second pass does: the layout these notes first called nearest (single steps, 2 pages) is
2.7 ms slower than today with it, and still 130,004 B short.

Other ways to one pass:
- Slot reuse inside a pass: units alive at once per core (first to last kept piece) are 17 to 20 of 19-20, mean 19.1.
  Nothing to reuse.
- Idle cores: the SDPA grid is 11 x 10; the 12th column is the gather's. H3 uses 2 links, so the gather takes 4 cores
  plus one balance core: 5 idle per device. 115 cores still means 19 units on 30 cores; with the 61,440 B slot a
  2-page layout holds 17 (18 with group 1), and 19 fit only on a 1-page buffer with single steps, which the model
  puts at 10.29 ms of pass time (`one820.sh`), 3.5 ms slower than today. Packed state with the 2-member step cap
  holds 20 on 2 pages without the idle cores, at 10.85 ms.
- K/V kept on core between passes: one head's K/V is 20.9 MB against 1.39 MB of L1 per core. A free K/V source in
  pass 2 is worth at most about 0.4 ms (half of the 0.8 ms stream bound).
- Wider steps (4 pieces, 8 pages): -1.29 ms in the model, needs 557 KB of K/V pages and 524 KB of work buffers:
  no L1 at 10 s. 3 passes with steps 3 wide: 7.23 plus another pass's fixed work: worse.

Result: does not fit. The layouts that come near fitting give up pair steps on the 4-page buffer, which are worth
more (2.2 ms together) than the second pass costs; the one that fits also needs the step cap, which costs more again. With free
L1 the best case is about 2.0 ms, under half the 4.2 ms goal.

## Option (ii): attention starts while the gather still delivers

The op already follows the gather shard by shard: pass 1 takes the device's own shard first and each neighbour's as
the ring hands it over. Model with the gather's schedule (3.9 ms, shard i of the ring order at 3.9 x ceil(i/2)/4):

| | pass 1 |
|---|---|
| no gate (all K/V present when pass 1 starts at 1.19 ms) | 3.33 |
| gate, pass 1 starts at 1.19 ms as today | 3.33 (+0.00) |
| gate, pass 1 starts at 0.48 ms | 3.80 (+0.47) |

Result: removing the gate entirely is worth 0.00 ms on Sol tau 1.0 as the op starts today. (The earlier 0.10 ms came
from the model laying the K shards out as own, +1, +2, ...; the op streams own, +1, -1, +2, ...
(`kernels/ring_id_sequencer.hpp`), so the near shards come first and are there in time.) A shorter pre-pass gains
part of its time: starting 0.71 ms earlier ends pass 1 0.24 ms earlier, because the far shards have not arrived.
The 3.9 ms gate binds only on near-empty masks.

No NoC budget and no L1 budget were written for option (ii): there is no layout to budget. The op already takes each
shard as the gather hands it over, the gate costs 0.00 ms on this mask, and everything on the stream side together
(an instant producer with an endless buffer: 6.03 against 6.81) is bounded at 0.8 ms, under the 2 ms minimum.

## What this means for the 1.55x goal (o93)

4.2 ms per call (1414 -> 1213 ms per sparse step) cannot come from the second pass or the gather gate with identical
output. Where a Sol tau 1.0 call at 10 s goes (cost model, about 11.9 ms): kept-block math 3.3-3.4, per-unit step
overhead 3.0, step syncs and tables 1.4-2.2, pre-pass and plan 1.6, waits 1.2, pooled part and tail 0.9.
Identical-output levers left, all from #767's table: unit tables built during the wait (at most 0.8 ms), pipelined
producer (0.3), plan earlier and cheaper pre-pass (0.4 + 0.7 on paper, about 0.2 with the gather gate in the way).
Together about 1.3 ms at their upper bounds: under the 2 ms minimum.

Grouping of the kept blocks (user msg #971: "maybe group data better into 32x32 tiles"), same density 0.208, today's
op, model pass time per call (`group820.sh`): scattered at random 7.34, Sol's own mask 6.81, every Q block's kept
blocks in one contiguous run 5.19. So perfect grouping is worth at most about 1.6 ms per call (2.4 ms of core work,
part of it lost to the producer), and a real mask gets a fraction of that. It needs another token or block order, so
another mask: not identical output.

What would be bigger needs a decision outside "identical output":
- Half-precision (bfloat16) running state: 40,960 B per unit plus the step scratch. As the kernel packs steps today,
  one pass with pair steps fits nowhere at l1_small 65,536 (2 pages 64,468 B short, 3 pages 134,100, 4 pages
  203,732) and only on 2 pages with l1_small 0 (1,068 B spare; 8.27 ms in the model, slower than today). With steps
  capped at 4 members it fits on 2 pages (66,604 B spare) and, with l1_small 0, on 3 pages (62,508 B spare; 8.48 ms
  with the cap, slower than today). 3 pages at l1_small 65,536 are 3,028 B short; 4 pages are 7,124 B short even
  with the cap and l1_small 0. The earlier rows (3 pages, 13,356 B spare, 0.5 ms; 4 pages, 9,260 B spare, 2.0 ms)
  are withdrawn: this route saves no time by the model. It also changes the output (needs the VBench and eyes gate).
- Lower density: the Sol tau 100 mask runs at 8.23 ms per call (#767), 3.5 ms under tau 1.0: a quality choice
  (VBench and the user's side-by-side sheet, user msg #1143), not an op change. k_chunk 512: -4% on Sol, not bitwise.
- Outside this op: the Sol pre-pass (about 1.3 ms per layer call, 62 ms per step) and the 852 ms of each sparse
  step that is not this op.

Coordinator update 07:33 PST (user msg #1143): Sol is judged on all four models (10Eros-Max, HyperFlow, standard H3,
LightX2V) by VBench and the user's side-by-side sheet, so the op's time counts on all four. LightX2V is a LoRA on
the same transformer on ltx-rt (`models/tt_dit/experimental/lora/`), so its 10 s op shape is this one; it was not
measured separately.

## ltx-rt state (correction to the spec's context)

origin/ltx-rt (db64696263a9) already has two of main's three follow-ups: #65585 as f5a3c0431f34 and #66708 as
f0a9f55546a8. It lacks #66705 (72f1222b6c44, faster pooled-entry bias) and #767's two commits (d149eaae9a9c,
43c58ec30684). Coordinator update 07:33 PST: a landing branch starts from origin/ltx-rt; nothing is published onto
the #767 branch. Coordinator 08:06 PST: no landing task for this leftover (about 6 ms a step, 0.02 s a clip); #767's
commits stay on their branch.

## Files

- `sim820.py`: #767's stream model with `passes=`, `gate=`, `t0=`, `live=1`, `capg=` and the `band:<density>` mask.
- `model820.sh`, `more820.sh`, `tight820.sh`, `group820.sh`, `one820.sh`, `cap820.sh`: the rows above
  (`tt-project/harness/bin/fasth3-cpu ./model820.sh <mask npz> 1`).
- `l1budget820.py`: the L1 table, both scratch sizes, l1_small 65,536 and 0 (`python_env/bin/python3 l1budget820.py`).
