# t820: sparse_ring_sdpa at 10 s, redesign of the fixed part: design budget and verdict

Run 3121, 2026-11-27 07:11-07:50 PST. Branch `ttp/t820-sparse-ring-sdpa-at-10-s-redesign-to-rem`, head 43c58ec30684
(#767's cut on origin/main ce7d111b5cdd). No code change, no build, no device job.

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

| per-unit state | K/V buffer and step layout | fixed B | units that fit | short for 20 by |
|---|---|---|---|---|
| today 69,632 B | 4 pages, pair steps (today's 10 s layout) | 611,348 | 11 | 613,332 B |
| today 69,632 B | 2 pages, single steps, group 2 | 275,476 | 16 | 277,460 B |
| 61,440 B (the two per-step scratch buffers shared, lossless) | 4 pages, pair steps | 627,732 | 12 | 465,876 B |
| 61,440 B | 3 pages, single steps, group 4 | 427,028 | 15 | 265,172 B |
| 61,440 B | 2 pages, single steps, group 2 | 283,668 | 18 | 121,812 B |
| 61,440 B | 1 page, single steps, group 1 | 177,172 | 19 | 15,316 B |
| 49,152 B + 16,384 shared (row sums and maxima packed as columns; no kernel does this) | 2 pages, pair steps, group 4 | 504,852 | 18 | 97,236 B |
| 49,152 B + 16,384 shared | 2 pages, pair steps, group 2 | 365,588 | 20 | fits, 42,028 B spare |

Per-unit state today: Q 16,384 + output Float32 32,768 + row sum Float32 8,192 + row max 4,096 + two scratch 8,192.
Float32 state stays (identical output). Whole grid: the state of 2100 units is 129.0 MB of the 153.0 MB of L1 on 110
cores, which leaves 217,710 B per core for K/V, work and small buffers; pair steps need 611,348.

Time, stream model (`sim820.py`, ms of pass time per call, mean over head groups; the model reads about 1 ms per pass
under the device, so compare rows, not absolute values):

| layout | pass time | against today |
|---|---|---|
| today: 2 passes, pair steps, 4 pages | 3.35 + 3.49 = 6.84 | |
| 1 pass, single steps, 2 pages (nearest to fitting: 121,812 B short) | 7.28 | +0.44, less 0.85 ms of one pass's fixed work = about 0.4 ms saved |
| 1 pass, single steps, 1 page (the only layout that holds 19; 20 are 15,316 B short) | 10.31 | slower |
| 1 pass, pair steps, 2 pages (packed state, the only pair-step layout that fits) | 8.28 | slower |
| 1 pass, pair steps, 3 pages | 7.23 | slower |
| 1 pass, pair steps, 4 pages (465,876 B short even with the smaller state) | 5.70 | -1.14, with 0.85 fixed = about 2.0 ms saved |
| 2 passes, single steps, 2 pages | 4.41 + 4.59 = 9.00 | pair steps are worth 2.2 ms |
| 2 passes, pair steps, 2 pages | 5.58 + 5.76 = 11.34 | the 4-page buffer is worth 4.5 ms |

Other ways to one pass:
- Slot reuse inside a pass: units alive at once per core (first to last kept piece) are 17 to 20 of 19-20, mean 19.1.
  Nothing to reuse.
- Idle cores: the SDPA grid is 11 x 10; the 12th column is the gather's. H3 uses 2 links, so the gather takes 4 cores
  plus one balance core: 5 idle per device. 115 cores still means 19 units on 30 cores; 18 is the most a 2-page
  layout holds, and 19 or 20 fit only on a 1-page buffer with single steps, which the model puts at 10.31 ms of
  pass time (`one820.sh`), 3.5 ms slower than today.
- K/V kept on core between passes: one head's K/V is 20.9 MB against 1.39 MB of L1 per core. A free K/V source in
  pass 2 is worth at most about 0.4 ms (half of the 0.8 ms stream bound).
- Wider steps (4 pieces, 8 pages): -1.29 ms in the model, needs 557 KB of K/V pages and 524 KB of work buffers:
  no L1 at 10 s. 3 passes with steps 3 wide: 7.25 plus another pass's fixed work: worse.

Result: does not fit. The layouts that come near fitting give up pair steps or the 4-page buffer, and each of those is
worth more than the second pass costs. With free L1 the best case is about 2.0 ms, under half the 4.2 ms goal.

## Option (ii): attention starts while the gather still delivers

The op already follows the gather shard by shard: pass 1 takes the device's own shard first and each neighbour's as
the ring hands it over. Model with the gather's schedule (3.9 ms, shard i of the ring order at 3.9 x ceil(i/2)/4):

| | pass 1 |
|---|---|
| no gate (all K/V present when pass 1 starts at 1.19 ms) | 3.35 |
| gate, pass 1 starts at 1.19 ms as today | 3.45 (+0.10) |
| gate, pass 1 starts at 0.48 ms | 4.07 (+0.72) |

Result: removing the gate entirely is worth 0.10 ms on Sol tau 1.0. It also shows that a shorter pre-pass gains
almost nothing by itself: starting 0.71 ms earlier ends pass 1 only 0.09 ms earlier, because the far shards have not
arrived. The 3.9 ms gate binds only on near-empty masks.

## What this means for the 1.55x goal (o93)

4.2 ms per call (1414 -> 1213 ms per sparse step) cannot come from the second pass or the gather gate with identical
output. Where a Sol tau 1.0 call at 10 s goes (cost model, about 11.9 ms): kept-block math 3.3-3.4, per-unit step
overhead 3.0, step syncs and tables 1.4-2.2, pre-pass and plan 1.6, waits 1.2, pooled part and tail 0.9.
Identical-output levers left, all from #767's table: unit tables built during the wait (at most 0.8 ms), pipelined
producer (0.3), plan earlier and cheaper pre-pass (0.4 + 0.7 on paper, about 0.1 with the gather gate in the way).
Together about 1.2 ms at their upper bounds: under the 2 ms minimum.

Grouping of the kept blocks (user msg #971: "maybe group data better into 32x32 tiles"), same density 0.208, today's
op, model pass time per call (`group820.sh`): scattered at random 7.34, Sol's own mask 6.84, every Q block's kept
blocks in one contiguous run 5.18. So perfect grouping is worth at most about 1.7 ms per call (2.4 ms of core work,
part of it lost to the producer), and a real mask gets a fraction of that. It needs another token or block order, so
another mask: not identical output.

What would be bigger needs a decision outside "identical output":
- Half-precision (bfloat16) running state: 40,960 B per unit. One pass with pair steps then fits on a 3-page buffer
  (13,356 B spare; about 0.5 ms saved by the model), and on the 4-page buffer only if H3 also opened the mesh with
  l1_small 0 (9,260 B spare; about 2.0 ms). It changes the output (needs the VBench and eyes gate).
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
the #767 branch.

## Files

- `sim820.py`: #767's stream model with `passes=`, `gate=`, `t0=`, `live=1` and the `band:<density>` mask.
- `model820.sh`, `more820.sh`, `tight820.sh`, `group820.sh`, `one820.sh`: the rows above
  (`tt-project/harness/bin/fasth3-cpu ./model820.sh <mask npz> 1`).
- `l1budget820.py`: the L1 table (`python_env/bin/python3 l1budget820.py`).
