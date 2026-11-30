# x snake delivery - worklog

Goal: faster x delivery along the gate/up snakes (`gate_up_x_forwarder.cpp`, NCRISC). Branch
`mstaletovic/flat-galaxy-features`. Measured on one Blackhole p150a (single chip, flat expert alone).
Newest entry last. Every number here is from one run set unless it says otherwise.

## 2026-11-30 - baseline model (before any change)

Case: `glm53-8x4-10240-uniform`, op 568 us (5-run median 570-574).

Structure: 64 gate/up cores in two store-and-forward unicast snakes (40 cores: x 3..6 / rows 2..11; 24 cores: x 13..15 /
rows 2..9). Each core receives all x: 83 row tiles x 192 K tiles x 1088 B = 17.34 MB, as 1992 pieces of 8704 B (1 row
tile x 8 K tiles, `x_chain_pieces` 1). Forwarder: up to 6 pieces in flight (3 for experts of < 6 row tiles), writes on
VC 3, then waits for each write's ack and only then bumps the successor's XARR.

How it was measured (scratch, not committed): `DeviceZoneScopedN` zones in `gate_up_x_forwarder.cpp` - `XF-ALL` (whole
loop), `XF-RECV-FIRST` / `XF-RECV-LAST` (first / last piece arriving here), `XF-P` (every 128 pieces arriving) - run with
`TT_METAL_DEVICE_PROFILER=1` and `MOE_PERF_RUNS=1`; read `generated/profiler/.logs/profile_log_device.csv`, the last
run host id, 1350 MHz. (Piece count per core is 1992, so 128-piece windows give ~15 markers a core.)

Results:
- Link ceiling: `NOC_DATA_WIDTH` 512 bit = 64 B/cycle; x 1.35 GHz = 86.4 GB/s per direction (assumes NoC clock = chip
  clock; not checked).
- Needed to finish in the op time: 17.34 MB / 568 us = 30.5 GB/s per hop (35% of the ceiling).
- Achieved per hop (128-piece windows): median ~40 GB/s (47%), best window ~56 GB/s (65%), worst ~22 GB/s. In place, with
  weight reads and h writes on the NoC and the 28-block ring throttling the sender, so a lower bound on capability.
- First piece, hop latency: head at 8.3-9 us, tail at 21 us (24-core snake) / 30 us (40-core snake): ~0.53 us a hop.
  Wire time of one piece at the ceiling is 0.10 us; steady state one piece per ~0.22 us.
- Last piece arrives at the tail cores 30-35 us after the heads (480 vs 515 us): the snake's skew, ~5-6% of the op.

Conclusion: bandwidth is not what binds; the per-hop latency (store-and-forward + the ack round trip before XARR) is,
through the fill and the tail skew.

Ideas, in the order to try: (1) announce a piece (bump the successor's XARR) right after the write is issued, on the
writes' own VC so it arrives behind the data, instead of after the ack; (2) smaller first pieces; (3) shorter chains
(more relays - ruled out by the user: no more cores).

Files next to this log: `x_snake_probe.patch` (the probe zones; apply to the clean tree) + `x_snake_probe.py` (reads the
device log); `x_early_announce.patch` (experiment 1 below; adds the `xann` switch, off by default).
Run the probe: `git apply x_snake_probe.patch`, build is not needed (kernels JIT), then
`TT_METAL_DEVICE_PROFILER=1 MOE_PERF_RUNS=1 scripts/run_safe_pytest.sh --run-all <checks test> -k 'perf and <case>'` and
`python3 -I x_snake_probe.py`. Remove the patch (`git apply -R`) before timing anything: the zones cost time.

## 2026-11-30 - experiment 1: announce on issue, not on ack (`FLAT_FEATURES=xann`) - NO GAIN, reverted

Change (`x_early_announce.patch`): the forwarder bumps the successor's XARR right after a piece's write is issued and the
write command buffer has drained, with the increment on the write's own VC (3, `flat_options::x_vc`) so it should arrive
behind the data; the write's ack is still waited for, but only to free the predecessor's slot and the transaction id.

Correctness: accuracy + determinism, 53/53, with the watcher + LLK / lightweight asserts. (Not stress-tested: this
relies on in-order delivery of a data write and an atomic on one VC; only 53 tests ran.)

Op time (5-run median, us), none -> xann: glm53-8x4-10240-uniform 574.2 -> 572.9; glm53-8x4-5120-uniform 472.5 -> 474.9;
glm53-8x4-5120-hot 1188.1 -> 1190.5; glm53-4x4-7680-uniform 966.6 -> 967.4; glm53-4x4-10240-zipf 1258.8 -> 1263.1;
k3-8x4-5120-uniform 1194.3 -> 1198.3; dsv41_flash-8x4-5120-hot 1344.5 -> 1346.5; m3-8x4-5120-uniform 369.7 -> 370.6.
All within about +-0.5%; none better.

Snake probe, glm53-8x4-10240-uniform, two runs each (first-piece spread = latest minus earliest core; skew = same for the
last piece):

| | first-piece spread | last-piece skew | window rate median |
|---|---|---|---|
| none | 19.8 / 21.0 / 18.9 us | 34.7 / 34.4 / 29.3 us | 40.6 GB/s |
| xann | 32.9 / 32.7 / 32.7 us | 33.7 / 30.3 / 33.6 us | 40.6 GB/s |

So announcing early made the FILL slower (about +12 us over the 40-core snake, reproducible), and left the skew, the rate
and the op time where they were. Not understood: I expected the opposite. Untested guesses: the increment queued behind
up to 6 pieces of data on VC 3 means the successor sees nothing earlier than before for the pieces after the first; or
the command-buffer-ready wait in the forwarder loop delays its next forward. The ack round trip is therefore not what
sets the hop latency (~0.53 us).

Next candidates: a smaller first piece / first block (store-and-forward time per hop); find what the 0.53 us a hop is
made of (it is 5x the wire time) with a finer probe - the forwarder's own issue-to-ack time per piece, and the time from
a piece being announced to it being issued here.

## 2026-11-30 - probes 2 and 3: what a hop is made of (no code change)

Files: `x_snake_hop_probe.patch` / `.py` (per piece: noticed-as-arrived A, write issued I, ack seen K, for pieces 0-23 and
1000-1023), `x_loop_probe.patch` / `.py` (wall-clock cycles of the forwarder loop: iterations, time in `gr.step()` and in
the x-forward section). Same case, glm53-8x4-10240-uniform. Both probes perturb the run (hop probe: op 583 us).

Loop probe (the forwarder is not slow to come around): 1936 iterations a core, loop period 270 ns (median over cores);
17% of the loop in `gr.step()` (the weight reads; min 15%, max 43%), 66% in the x-forward section; longest single
`gr.step()` call 0.19 us (median), 0.77 us worst. So polling latency is not the 0.53 us a hop.

Hop probe: the "noticed -> issue" times came out negative (the probe's own zones delay the A events), so only
issue -> ack is usable: 0.51-0.53 us a piece (write + ack of 8704 B), in both fill and steady state and on both snakes.
"Ack -> successor noticed" read 1.5 us, which is probe overhead, not transit (the loop period is 0.27 us).

Budget of one hop, first piece, from these: poll ~0.14 us (half a loop period) + issue ~0.1 + transfer of 8.7 KB at the
achieved ~40 GB/s ~0.2 + ack ~0.15 + atomic ~0.05 = ~0.64 us vs the measured 0.53 (derived from head-to-tail latency).
The piece's own transfer time is the largest single term, and it is paid at EVERY hop (store-and-forward), so the fill
scales with piece size x hops. That is why experiment 1 (dropping the ack) did not move the fill: it only removes
~0.15 us of ~0.5 and, as measured, changed nothing.

Next: experiment 2 - 4 pieces a block (2176 B) so a hop forwards a quarter block at a time (cut-through at piece
granularity). Expected: fill 20 us -> ~8 us if the transfer term dominates; costs 4x the semaphore increments (they are
batched per forwarder pass) and more writes in flight per block.

## 2026-11-30 - experiment 2: pieces a block (`FLAT_X_PIECES`, `x_pieces_override.patch`) - NO GAIN, reverted

Default here is 1 piece a block (8704 B: the factory picks `XR` pieces when the x path is split by row pass, "fewer,
larger pieces so the pieces in flight carry more bytes"). Forwarder depth unchanged (6 deep, 3 for short experts; it cannot
go above 7: the weight reads' transaction ids start at 8).

Op time (5-run median, us), pieces 1 (default) / 2 / 4:

| case | 1 | 2 | 4 |
|---|---|---|---|
| glm53-8x4-10240-uniform | 577.1 | 571.3 | 631.6 (+9%) |
| glm53-8x4-5120-uniform | 471.1 | 471.4 | 469.4 |
| glm53-8x4-5120-hot | 1187.6 | 1187.9 | 1376.1 (+16%) |
| glm53-4x4-7680-uniform | 968.3 | 969.3 | 971.3 |
| glm53-4x4-5120-uniform | 885.7 | 885.7 | 889.2 |
| k3-8x4-5120-uniform | 1200.1 | 1196.6 | 1213.7 |
| dsv41_flash-8x4-5120-uniform | 590.1 | 585.3 | 623.4 (+5.6%) |
| m3-8x4-5120-uniform | 369.8 | 367.7 | 422.7 (+14%) |

4 pieces: accuracy + determinism 53/53 with watcher + asserts (correct, just slower). 2 pieces: within about 1% of the
default everywhere (the best, dsv41 -0.8%, glm 10240 -1%, is at the noise level); not worth a change.

## Summary after three experiments

Three different changes to the snake's latency or granularity (announce on issue; 2 pieces; 4 pieces) moved the op by
less than 1% or made it slower, and the loop probe shows the forwarder is not slow to poll. The snake delivers ~40 GB/s a
hop against ~30 GB/s needed (case above), so on these single-chip shapes x delivery does not look like the critical path:
making it faster did not make the op faster. What remains measured: first-piece fill 20 us over the 40-core snake and a
30-35 us tail skew (5-6% of the op) - but shrinking neither (experiment 1 made the fill worse without moving the op)
changed the op time, so the skew is not directly additive.

Where x could still matter: the low-M cases (M 80-240 on GLM 4x4), where `noc1` (x snakes on NOC1) already gained
0.7-3.4%. Those have the least compute and weight time to hide the fill behind. Not measured here. A direct test of the
x-path's cost would be an ablation: gate/up cores consume x that is already in L1 (no snake) and see how far the op drops;
that bounds what ANY x-delivery change can win. Not done.

## 2026-11-30 - steady state: many experts a chip (`steady_state_sweep.py`)

Why: with 8 experts a chip (and 16 on the 4x4 target) the ramp-up and tail are a large part of the op; steady state shows
what binds once they are amortised. `steady_state_sweep.py` (next to this log; copy it under the test dir to run, it
imports the checks test): GLM-5.3 weights, capacity 10240, the SAME rows for every local expert (32 / 64 / 128 / 256),
experts a chip = 8 / 16 / 32 / 64 (the plan allows at most 64; 128 does not build). Op device time, us, 5-run median:

| experts a chip | rows 32 | rows 64 | rows 128 | rows 256 |
|---|---|---|---|---|
| 8 | 391.3 | 405.5 | 436.7 | 546.4 |
| 16 | 749.3 | 772.2 | 836.7 | 967.0 |
| 32 | 1454.6 | 1500.0 | 1624.3 | 1857.1 |
| 64 | 2869.7 | 2963.9 | 3197.8 | 3637.4 |

Reading it (slope between 32 and 64 experts = the steady-state cost of one expert):
- rows 32: 44.2 us an expert (44.1 between 16 and 32). One expert's weights are 36864 bfp4 tiles x 576 B = 21.2 MB, so the
  op streams weights at ~480 GB/s = ~94% of the 512 GB/s DRAM peak (assumed). At small rows the op IS at its roofline.
- fixed ramp + tail: ~38-43 us (rows 32-128): 10% of the 8-expert op, 5% at 16 experts, 1.3% at 64.
- rows add time on top of the weight stream, not hidden by it: per expert 44.2 / 45.8 / 49.2 / 55.6 us at rows 32 / 64 /
  128 / 256, i.e. ~0.054 us a row, roughly linear. (rows 256 also has a bigger intercept, ~100 us.)

What the extra per-row time is (64 experts a chip, op us):

| FLAT_FEATURES | rows 32 | rows 128 | rows 256 |
|---|---|---|---|
| none | 2868.8 | 3197.8 | 3641.6 |
| cmm (faster gate/up matmul) | 2868.8 | 3198.1 (0.0%) | 3625.7 (-0.4%) |
| noc1 (x on NOC1, relays moved, weights from BRISC) | 2879.0 (+0.4%) | 3147.1 (-1.6%) | 3488.8 (-4.2%) |
| cmm + noc1 | 2883.1 | 3155.1 | 3478.8 (-4.5%) |

So in steady state the gate/up MATMUL is not what binds (cmm: nothing), but the data paths are: noc1 gains 2.4 us an
expert at 256 rows. The extra time scales with rows, i.e. with the traffic that scales with rows: x in (to every gate/up
core), h through the down chains, y out. noc1 changes the x snake, the relay placement and the weight reads together, so it
does not say which of them. Not measured: which of x / h / y it is - that needs ablations (x delivered locally; h not
sent; y not written), each a timing-only kernel edit.

## 2026-11-30 - DRAM and math utilisation vs rows (steady state, GLM-5.3, 64 vs 32 experts a chip)

Time an expert = (op time at 64 experts - at 32) / 32, which drops the ramp and tail. Definitions:
- DRAM % = 21.2 MB of weights an expert (36864 bfp4 tiles x 576 B) / time an expert / 512 GB/s (assumed peak).
- math % = (384 tile matmuls a core per row tile x row tiles x 16 cycles / 1.35 GHz) / time an expert. 384 is the same for
  a gate/up core (192 K tiles x 2 weight tiles) and a down core (64 K tiles x 6 columns). 16 cycles a tile is the ideal
  LoFi rate; the real gate/up matmul measured 18.1 cycles (16.7 with cmm), so the matmul's own busy fraction is ~13% higher
  than the figure below (non-cmm).

| rows an expert | row tiles | us an expert | DRAM GB/s | DRAM % | math % |
|---|---|---|---|---|---|
| 32 | 1 | 44.2 | 480 | 93.8 | 10.3 |
| 64 | 2 | 45.7 | 464 | 90.7 | 19.9 |
| 96 | 3 | 47.4 | 448 | 87.5 | 28.8 |
| 128 | 4 | 49.2 | 432 | 84.3 | 37.0 |
| 160 | 5 | 50.2 | 423 | 82.6 | 45.3 |
| 192 | 6 | 53.9 | 394 | 76.9 | 50.6 |
| 224 | 7 | 53.3 | 398 | 77.8 | 59.8 |
| 256 | 8 | 55.5 | 383 | 74.7 | 65.6 |
| 320 | 10 | 58.6 | 362 | 70.8 | 77.6 |
| 384 | 12 | 65.2 | 326 | 63.6 | 83.8 |

The middle regime (about 224-320 rows) is the awkward one: DRAM ~71-78% and math ~60-78% - neither resource is the
limit, both are well short of full, and they do not overlap perfectly. If they overlapped fully the time would be
max(weights 44 us, math 4.55 us x tiles): at 256 rows 44 us, not the measured 55.5. Fully serial would be 44 + 36 = 80 us.
So the overlap is partial (about 55%: (80 - 55.5) / 36). Non-monotone at 192 vs 224 rows (53.9 vs 53.3): the sub-block
split (4 row tiles a sub-block: 6 = 4+2, 7 = 4+3) - not investigated.

## 2026-11-30 - the same table at 16 experts a chip (the 4x4 stage; M 320 = 10240 chunk, top-8 of 256)

'total' = op time / 16 (ramp and tail included, what the stage sees); 'steady' = (op at 32 experts - op at 16) / 16;
'ramp' = op time at 16 experts - 16 x steady. DRAM / math % as in the table above.

| rows | tiles | op us | total us/exp | DRAM % | math % | steady us/exp | DRAM % | math % | ramp us |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 1 | 749.1 | 46.8 | 88.6 | 9.7 | 44.2 | 93.9 | 10.3 | 42 |
| 64 | 2 | 773.5 | 48.3 | 85.8 | 18.8 | 45.3 | 91.5 | 20.1 | 48 |
| 96 | 3 | 800.1 | 50.0 | 82.9 | 27.3 | 47.7 | 87.0 | 28.6 | 38 |
| 128 | 4 | 836.4 | 52.3 | 79.3 | 34.8 | 49.4 | 84.0 | 36.9 | 46 |
| 160 | 5 | 865.5 | 54.1 | 76.7 | 42.1 | 50.6 | 82.0 | 45.0 | 56 |
| 192 | 6 | 898.8 | 56.2 | 73.8 | 48.6 | 54.7 | 75.8 | 49.9 | 23 |
| 224 | 7 | 927.2 | 58.0 | 71.6 | 55.0 | 53.5 | 77.6 | 59.6 | 72 |
| 256 | 8 | 968.5 | 60.5 | 68.5 | 60.1 | 55.5 | 74.7 | 65.5 | 80 |
| 320 | 10 | 1032.6 | 64.5 | 64.3 | 70.5 | 58.6 | 70.8 | 77.7 | 95 |
| 384 | 12 | 1156.3 | 72.3 | 57.4 | 75.6 | 65.3 | 63.6 | 83.7 | 112 |

At the 4x4 target (M 320): 64% DRAM and 70% math as the stage sees it. The ramp + tail is NOT a fixed cost: it grows with
rows (about 42 us at 32 rows to 95 us at 320, 112 us at 384), 9% of the op at M 320. What scales with rows in a ramp/tail:
the x fill and the last expert's last sub-block through gate/up, the h chain, the down compute and the y write, none of
which has a following expert to hide behind. At 16 experts that is as large a lever as the steady-state gap.

## 2026-11-30 - the ramp, measured (GLM-5.3, 4x4 stage = 16 experts a chip, 320 rows each; op ~1030 us)

Files: `x_ramp_probe.patch` (first-event markers: GU-X0 / GU-W0 / GU-MM0 / GU-H0 on the gate/up cores, DN-H0 / DN-W0 on the
down cores, GU-WK every 4th weight block, GU-XK every x pass), `ramp_roles.py` (core roles as NoC coordinates, needs the
device: `python3 ramp_roles.py` prints a JSON line), `ramp_probe.py roles.json` (kernel start / end per role and RISC from
the profiler's own KERNEL zones, plus the markers and the arrival curves), `steady_state_sweep.py` (the case:
`STEADY_STAGES=4x4 STEADY_ROWS=320 TT_METAL_DEVICE_PROFILER=1 MOE_PERF_RUNS=1`). Compute-side markers use the unpack
thread (TRISC_0) only: the math / pack threads reach them without waiting on the CBs.

Timeline, us from the earliest kernel start (median over cores, with min-max):
- 0 - 1: every kernel starts (all roles, all RISCs).
- ~9 (4.6-15): first gate/up weight block landed.
- ~21 (12.5-32): first x block at the gate/up cores = the snake fill (head 12, tail 32); the first matmul starts at once.
- ~38: first x pass (24 blocks, one row tile) complete; passes 2/3/4 at 50 / 67 / 95, then ~11 us a pass (19 GB/s a hop:
  x is paced by consumption, not by the link).
- ~84 (65-101): first h sent by a gate/up core (the first sub-block's gate/up done).
- ~110 (102-113): first h at the down cores = when down compute can start. (+26 us: the h chain.)
- gate/up compute ends at a median 979 us (933-1027): a 94 us spread across the gate/up cores; down compute ends 1015-1028.
  The op ends ~50 us after the median gate/up core finishes.

Weight blocks landed (9.2 KB each, median over 64 cores): blocks 4 / 8 / 12 / 16 / 20 / 24 at 16 / 25 / 47 / 56 / 63 / 70 us,
then ~1.3 us a block (~7 GB/s a core, ~450 GB/s over 64 cores). The first expert's 24 blocks take 70 us; at the
steady rate they would take ~31 us. Blocks 8 -> 12 take 22 us: the start-up cap (grants capped at 8 landing slots until
the first x row group is in, ~38 us).

So the start is ~110 us until the down cores can begin, against ~45 us if the first expert's 21 MB of weights arrived at
the DRAM peak. About 65 us of excess, ~6% of the op, and it is the first expert's weights arriving slowly, not the x snake
(x is in at 21-32 us and then waits on the weights).

Test of the cap (`FLAT_W_START`, `x_w_start_override.patch`; op us, default 8 / 0 (no cap) / 12 / 16 / 24):
glm53-4x4-10240-uniform 1060.3 / 1066.8 / 1063.3 / 1065.8 / 1067.5; glm53-4x4-5120-uniform 885.4 / 898.4 / 897.4 / 898.2 /
897.5; glm53-4x4-7680-uniform 970.0 / 973.1 / 969.6 / 972.5 / 973.7; glm53-8x4-10240-uniform 571.6 / 569.1 / 565.8 / 567.3 /
568.1; 8x4-5120-uniform 472.9 / 475.5 / 474.2 / 472.6 / 476.5; 8x4-5120-hot 1187.4 / 1190.0 / 1185.2 / 1188.3 / 1188.8;
k3-4x4-2560 2237.7 / 2242.1 / 2244.4 / 2249.3 / 2243.0. The default (8) is the best or within noise everywhere; removing the
cap makes 4x4-5120 +1.5% worse. The cap is not the lever. Reverted.

Open: why the first expert's weights arrive at 2.9 us a block on average (vs 1.3 steady) beyond the 22 us cap stall; the
down cores' own weight reads and the x relays' DRAM reads also run in these first 70 us (not measured). Ideas that follow:
prefetch the first expert's weights before the op's x arrives (the dispatch-overlap idea), or order the experts so the first
one's work is small (small rows do not shorten its weight stream, so this helps little); see the earlier list.

## 2026-11-30 - preload implemented (single chip): first expert loads' weights read ahead into the rings

What: `FLAT_PRELOAD_DESIGN.md` (branch custom-mm-full-in0-wip) only emulated this (timing, garbage data). This is the real
thing, for the flat expert alone on one chip. Two launches of the op on one persistent arena:
1. `op.preload(x, counts, regions, loads=2)`: `FlatLayoutOptions.preload_only` + `preload_loads=n`. Every kernel returns at
   once except the gate/up NCRISC weight reads (limited to the first min(n, ring regions) loads, into their ring slots;
   the BRISC receiver grants exactly those slots and waits for them) and the down weight reader (the first min(n, what its
   ring holds) loads' / entries' blocks, into the ring slots the normal reads would fill). Same schedule code
   (`load_schedule`, from the counts), same addressing, so the same bytes land in the same slots.
2. `op(..., preloaded=n)`: `preload_loads=n`. The receiver grants, pushes to the compute and counts landed the first
   pre blocks at its start (`data_sem = pre`), the NCRISC weight reads start at load `pre` (`iss = done = pre x chunks`),
   the down reader reserves + pushes its pre blocks at its start and reads from block `pre` on. Everything else is the
   normal op.
Plumbing: `FlatLayoutOptions.preload_loads / preload_only` (key / hash / str / nanobind / `flat_layout` / the host test),
an `arena` argument on `flat_routed_expert` and `create_flat_routed_expert_arena(mesh_device, plan)` (the op frees its own
per-launch arena as before when none is given), `FlatRoutedExpert.preload()`, `.arena()`, `preloaded=`. Constants
`preload_gate_up_loads` / `preload_down_loads` in `kernels/flat_options.hpp` (down guarded for cores without a down ring).
Not supported: `FLAT_FEATURES=noc1` (its BRISC does the weight reads; a TT_FATAL says so).

Checked (`preload_check.py`, copy under the tests dir; GLM-5.3, 8 cases incl. hot / zipf / K3 / M3 / DSV4.1-Flash):
- y of a preloaded launch is BIT-IDENTICAL to a normal launch on every active row, twice in a row (a second
  preload + launch), under the watcher + LLK / lightweight asserts. No hang.
- the normal path is unchanged: 62/62 (host + accuracy + determinism, watcher + asserts); default perf 472.2 / 1061.3 /
  1187.5 us (glm53 8x4-5120-uniform / 4x4-10240-uniform / 8x4-5120-hot), as before.

Device time of the preloaded launch vs a normal one, PRE_LOADS=2 (5-run medians, us), and the preload launch itself:

| case | normal | preloaded launch | change | the preload launch |
|---|---|---|---|---|
| glm53-4x4-10240-uniform (16 experts, M 320) | 1060.2 | 1021.2 | -3.7% | 90.0 |
| glm53-4x4-5120-uniform | 893.4 | 833.3 | -6.7% | 90.1 |
| glm53-8x4-10240-zipf | 616.7 | 585.9 | -5.0% | 97.5 |
| glm53-8x4-5120-uniform (8 experts) | 472.9 | 411.2 | -13.1% | 97.7 |
| glm53-8x4-5120-hot | 1188.2 | 1151.2 | -3.1% | 99.1 |
| dsv41_flash-8x4-5120-hot | 1343.2 | 1300.2 | -3.2% | 92.4 |
| k3-4x4-2560-uniform | 2244.8 | 2210.0 | -1.5% | 90.0 |
| m3-8x4-5120-uniform (4 experts) | 370.8 | 253.1 | -31.7% | 140.4 |

The 4x4 M 320 gain (-3.7%) matches the design doc's emulated upper bound for weights only (-4.3%).

CAVEATS - read before counting this as a win:
- The preload launch costs 90-140 us (it is DRAM-bound: the first two loads' gate/up + down weights are ~42 MB), MORE than
  it saves (40-60 us at 16 experts). Run back to back with the op it is a net LOSS. It only pays if it overlaps work that
  does not need the arena or much DRAM: the design doc's plan, prefetch kernels inside `sparse_dispatch_2d`'s program
  (option 1 there), NOT done here - that needs the dispatch op to learn the flat expert's plan, weights and counts.
  On one chip there is no dispatch to overlap with, so this measures the flat expert's side of the mechanism only.
- The persistent arena must not be touched between the two launches (nothing checks it; the MoE head also uses the arena).
  A normal launch allocates its own arena and does not fit next to a persistent one (L1): free it (`op.close()`) first.
- Only the weights are preloaded (x not): the doc's emulation says x adds 1-2.5% on top, and alone gains nothing.

## 2026-11-30 - zipf routing: how close to its bound, and the hot expert's time slicing (pinning)

Context (user): real routing is zipf-like with 1-2 hot experts a chip, not one expert with every token, and those hot
experts are time-sliced (pinned); the stall regime is the rare all-average one. So zipf is the target, not the 'hot' case.

Bounds from the actual per-expert counts of the zipf cases (DRAM = active experts x 21.2 MB / 512 GB/s; math = row
tiles x 4.55 us, the ideal LoFi rate; best bound = the larger):

| case | experts | rows max / min | row tiles | DRAM bound | math bound | measured | bound / measured |
|---|---|---|---|---|---|---|---|
| glm53-4x4-10240-zipf | 16 | 1906 / 68 | 170 | 664 | 774 | 1261 | 61% |
| glm53-8x4-10240-zipf | 8 | 1072 / 88 | 81 | 332 | 369 | 615 | 60% |
| glm53-8x4-5120-zipf | 8 | 530 / 44 | 43 | 332 | 196 | 482 | 69% |

Same total tokens as the uniform case, but 4x4-10240 zipf takes 1261 us against 1063 (+19%), and its bound is only 774.
Counts of that case (rows): 1906 830 510 361 276 222 184 157 136 120 107 97 88 80 74 68.

Pinning (`expert_schedule.hpp::pin_hot_expert`): the hot expert is cut into chunks with the cold experts (<= 2
sub-blocks) between them, ONLY if its sub-blocks >= `kPinMinRatio` (8, in the program factory) x the mean of the others'.
For these zipf cases the ratio is 7.0 (4x4-10240: 15 sub-blocks vs a mean of 2.1), 4.5 and 3.5, so NONE of them is
pinned: the hot expert computes as one load while the DRAM stream idles.

Sweep of the ratio (`FLAT_PIN_RATIO`, `x_pin_ratio_override.patch`, host env; op us, default 8 / 4 / 3 / 2 / 1):
glm53-4x4-10240-zipf 1261.7 / 1181.0 / 1183.8 / 1178.5 / 1188.4 (-6.4% at 4, -6.6% at 2);
glm53-8x4-10240-zipf 617.1 / 611.5 / 611.6 / 611.4 / 612.1; glm53-8x4-5120-zipf 479.9 / 481.3 / 478.2 / 476.9 / 477.5;
k3-8x4-5120-zipf 1291.7 / 1289.1 / 1288.4 / 1287.6 / 1288.9;
dsv41_flash-8x4-5120-zipf 602.1 / 628.2 / 628.4 / 627.3 / 628.1 (+4.3% WORSE at any lower ratio);
uniform (glm53 4x4-10240, 8x4-5120) and hot (glm53, k3, dsv41_flash) cases within ~1%.

So a lower ratio gains 6.6% on the one 16-expert zipf case and loses 4.3% on dsv41_flash zipf. [WRONG - see the CORRECTION at the end: pinned slices do NOT re-read the hot
expert's down weights in the default path.] The threshold wants
a rule that weighs the re-reads against the overlap (or per-model values), and REAL routing counts to tune on - zipf 1.2
is my test's distribution, not the production routing; if real routing is skewed enough to pin, nothing changes.
Not committed as a change; reverted.

## 2026-11-30 - pinning thresholds tuned for Kimi and GLM (layout options `pin_min_ratio`, `pin_cold_sub_blocks`)

Sweep (`pin_sweep.py`, `x_pin_params_override.patch` for the env hooks it used; copy the script under the tests dir):
7 stages (glm53 4x4-10240 / 8x4-10240 / 8x4-5120, glm53_flash 4x4-10240, k3 4x4-2560 / 8x4-5120, k27 4x4-5120), weights
"uninitialized" (timing only), routings = uniform + zipf with exponents 0.8 / 1.0 / 1.2 / 1.5 x seeds 1, 2 (same token
total as uniform), config 'ratio:chunk:cold' = pin_min_ratio : pin (chunk sub-blocks) : pin_cold_sub_blocks. Default 8:1:2.
630 + 504 measurements in two rounds; the repeated configs reproduce between rounds.

Mean % change vs the default over the 8 zipf routings of a stage (round 2; round 1's 4:1:1 column agrees within 0.1):

| stage | 8:1:1 | 6:1:1 | 4:1:1 | 3:1:1 | 2:1:1 | 4:2:1 |
|---|---|---|---|---|---|---|
| glm53-4x4-10240 | -1.5 | -4.6 | -6.3 | -6.4 | -6.4 | -5.5 |
| glm53-8x4-10240 | -0.1 | -0.9 | -4.0 | -4.9 | -4.9 | -4.0 |
| glm53-8x4-5120 | +0.1 | +0.1 | -0.6 | +0.5 | +2.2 | -0.0 |
| glm53_flash-4x4-10240 | -1.7 | -4.2 | -6.4 | -7.1 | -7.1 | -5.4 |
| k27-4x4-5120 | -0.9 | -1.5 | -1.7 | -1.7 | -1.7 | -2.3 |
| k3-4x4-2560 | -1.0 | -1.2 | -1.4 | -1.4 | -1.4 | -1.4 |
| k3-8x4-5120 | -1.5 | -2.5 | -2.7 | -2.7 | -2.7 | -2.8 |
| mean | -0.9 | -2.1 | -3.3 | -3.4 | -3.1 | -3.0 |

Worst single routing (incl. uniform): 4:1:1 never worse than +0.6% (round 2; +1.1% in round 1 on one glm53 4x4 routing);
3:1:1 and 2:1:1 reach +3.6% / +8.3% on glm53-8x4-5120 (small experts: pinning there costs the down re-reads).
Round 1: cold = 2 (the old value) with a lower ratio is worse than cold = 1 (e.g. 4:1:2 -2.7% / 4:1:1 -6.3% on glm53 4x4;
k27 / k3 about +0.3% vs -1.4..-2.8%), and dsv41_flash zipf lost 4.3% at cold = 2 (it does not at cold = 1: +0.2%).
Chunk 2 (4:2:1) is no better than chunk 1.

=> recommended: pin_min_ratio 4, pin_cold_sub_blocks 1, pin 1. Single-case check through the new layout options
(glm53 zipf 1.2 seed 1): 4x4-10240 1259.1 -> 1102.2 (-12.5%), 8x4-10240 616.6 -> 572.9 (-7.1%), k3-8x4-5120 1288.4 -> 1248.3
(-3.1%), dsv41_flash-8x4-5120 599.6 -> 600.8. Accuracy + determinism with 4 / 1: 62/62 under the watcher + asserts (the
suite has the zipf and hot cases). The DEFAULTS in the code are unchanged (8 / 2): pinning also runs in the combine path
(routed_experts_combine composes the flat expert), which cannot be run on one chip - opt in with
`layout=dict(pin_min_ratio=4, pin_cold_sub_blocks=1)` on a Galaxy first. The ratio is a trigger on THIS zipf family; real
per-expert counts would tell if 4 is right (the old 8 may have been tuned on a more skewed routing).

## 2026-11-30 - pinning over many distributions; an adaptive cold threshold (`pin_cold_sub_blocks = 0`)

`pin_sweep2.py` (copy under the tests dir): 7 stages x (uniform + 17 distribution points x 3 seeds = 52 routings) = 364
cases, each at 8 configs 'ratio:chunk:cold'; same token total as uniform; weights uninitialized, x zeros (timing only);
distribution families: zipf (0.8 / 1.2 / 1.5), lognormal (sigma 0.5 / 1.0 / 1.5), dirichlet (alpha 0.3 / 1.0), hotk (k = 1, 2,
3 hot experts holding a fraction f = 0.3 / 0.5 of the tokens, the rest uniform), sparse (25% / 50% of the experts empty),
bimodal (a quarter of the experts 4x). Sub-block = 128 rows on GLM (4 row tiles), 64 on Kimi (2 row tiles): so 'cold 1' is
128 / 64 rows. Mean % change vs the default 8:1:2 (negative = faster):

| family | 4:1:1 | 6:1:1 | 3:1:1 | 4:2:1 | 8:1:1 | 4:1:2 | 4:1:3 |
|---|---|---|---|---|---|---|---|
| zipf | -3.4 | -2.8 | -3.6 | -3.0 | -1.3 | -1.0 | -0.1 |
| dirichlet | -2.7 | -1.4 | -2.5 | -2.6 | -0.3 | -0.8 | 0.0 |
| lognormal | -0.9 | -0.4 | -1.3 | -0.8 | 0.0 | -0.3 | 0.0 |
| hotk | +0.8 | +0.8 | +0.9 | +0.8 | +0.6 | -0.9 | -0.9 |
| sparse / bimodal / uniform | ~0 | ~0 | ~0 | ~0 | ~0 | ~0 | ~0 |
| ALL 364 | -0.77 | -0.44 | -0.82 | -0.66 | -0.02 | -0.60 | -0.32 |
| worst case | +18.5 | +19.2 | +18.6 | +17.2 | +18.9 | +3.4 | +6.4 |

hotk detail (k hot experts, fraction f; mean over stages and seeds), 4:1:1 / 4:1:2: (1, 0.3) +0.1 / -3.2; (1, 0.5) +3.2 /
-2.0 (worst single case +18.5% for 4:1:1: glm53 4x4, one expert with half the tokens); (2, 0.3) +0.3 / +0.3; (2, 0.5) 0.0 /
-1.6; (3, 0.3) +0.3 / +0.2; (3, 0.5) +1.1 / +1.2.

So the earlier zipf-only choice (4:1:1) is wrong for the regime the user cares about (1-2 hot experts): with one expert
at 30-50% of the tokens the other experts are mid-sized (2 sub-blocks) and cold 1 leaves none cold, so the pinning gain is
lost (and worse). Cold 2 wins there; cold 1 wins on zipf / dirichlet (many small experts). [The reason I gave first - fewer chunks =
fewer down-weight re-reads - is WRONG, see the CORRECTION at the end; the reason is not known.]

Adaptive rule, from the counts alone: cold = 1 if (active experts of <= 1 sub-block) x 4 >= active experts, else 2
(`pin_cold_sub_blocks = 0` in `expert_schedule.hpp::pin_hot_expert`; every core computes it from the same counts).
Predicted from the measured 4:1:1 and 4:1:2 columns: theta 0.10-0.30 all give mean -1.35%, worst +3.1% (oracle choice
-1.44%), so the threshold sits on a plateau; 0.25 chosen. Measured on device with `4:1:0` over the same 364 cases: mean
-1.36%, worst +3.2% (k27 hotk(3, 0.5)), 14 cases worse than +1%, 2 worse than +3%, 99 better than -1%; by family: zipf
-3.4, dirichlet -2.7, lognormal -0.9, hotk -0.9 ((1, 0.3) -3.1, (1, 0.5) -2.0, (2, 0.5) -1.6, (2, 0.3) 0.0, (3, 0.5)
+1.1), sparse / bimodal / uniform ~0; by stage: glm53 4x4-10240 -2.9, glm53_flash -2.5, glm53 8x4-10240 -1.8, k3 8x4 -0.9,
k27 -0.8, glm53 8x4-5120 -0.6, k3 4x4-2560 -0.1.
Accuracy + determinism (52 tests) with `pin_min_ratio 4, pin_cold_sub_blocks 0` forced on, watcher + asserts: pass.
Defaults unchanged (8 / 2); opt in with `layout=dict(pin_min_ratio=4, pin_cold_sub_blocks=0)`; on Galaxy first (pinning also
runs inside the combine). Real per-expert counts would still tell whether the distributions here are the right family.

## 2026-11-30 - what if there is no hot-expert handling at all (pin = 0)

Same 364 cases (`pin_sweep2.py`), config `8:0:2` (pin 0: no pinning, and the down ring is 1.5 experts instead of 2, as the plan
sets it for pin 0) against the current default (8:1:2) and the adaptive setting (4:1:0), one run, same conditions:

| comparison | mean | worst | best | cases > +1% | > +3% | < -1% |
|---|---|---|---|---|---|---|
| pin off vs default | +1.33% | +20.4% | -1.8% | 126 | 49 | 14 |
| pin off vs auto (4:1:0) | +2.85% | +20.1% | -4.0% | 188 | 111 | 28 |
| auto vs default | -1.38% | +3.5% | -13.4% | 17 | 2 | 99 |

By family, pin off vs default / vs auto: zipf +2.0 / +5.8, dirichlet +2.2 / +5.2, hotk +1.7 / +2.7, lognormal +0.4 / +1.4,
uniform +0.7 / +0.5, bimodal +0.5 / +0.5, sparse +0.2 / +0.1. hotk: (1, 0.3) +0.7 / +4.1; (1, 0.5) +8.0 / +10.3 (up to +18% on
glm53 4x4: one expert with half the tokens); (2, 0.3) +0.3 / +0.1; (2, 0.5) +0.5 / +2.3; (3, 0.3) +0.8 / +0.6; (3, 0.5) +0.2 / -0.9.
By stage vs auto: glm53 4x4-10240 +5.3, glm53 8x4-10240 +4.6, glm53_flash +3.5, k3 8x4 +2.5, glm53 8x4-5120 +2.1,
k27 +1.4, k3 4x4-2560 +0.5. Worst vs default: glm53 4x4-10240 dirichlet 1.0 (+20.4%), glm53 4x4 hotk (1, 0.5) (+18%).
Pinning matters where one expert dominates or the skew is smooth (zipf, dirichlet), and only a little for k3 / k27 (64-row
sub-blocks, many small experts). Not measured: how much of the pin-off cost is the smaller down ring versus the missing slicing.

## CORRECTION (2026-11-30): slicing the hot expert does not re-read its down weights

I wrote above (and told the user) that every slice of the hot expert re-reads its down weights (~7 MB, ~15 us) unless
`down_weights_per_load`. That is not how the default path works: in `flat_routed_expert_program_factory.cpp`,
`dn_reg = PIN != 0` (then checked against the down ring size), and the plan sets `down_weight_ring_experts = pin ? 2.0 : 1.5`,
which equals the gate/up ring's 2 regions - so `down_weights_per_load` is ON whenever pinning is on. The down weights of a
load are read once into the load's ring region and freed after its last use, as the gate/up weights are. The comment in
`expert_schedule.hpp` ("Down weights are not pinned: each chunk reads ... again, unless down_weights_per_load") describes
the pin = 0 case, where nothing is sliced anyway.
Consequences: (1) there is no per-slice re-read cost; (2) the explanation offered for 'cold 1 beats cold 2 on zipf' (fewer
chunks -> fewer re-reads) is unsupported - the measurement stands, the mechanism is unknown; (3) a second sliced hot expert
(one phase after the first, reusing the freed pinned region) needs neither extra gate/up nor extra down ring space; its cost
would be the entries and the cold experts to share, and the region-assignment rule in `assign_ring_regions` has to be checked
for two pinned loads in sequence; (4) the 'pin off' measurement also changed the down ring (1.5 experts, no per-load reads);
the other half of that confound - the slicing - is the dominant part by the family pattern (hot-expert routings lose most)
but the split was not measured.

## 2026-11-30 - slicing a second hot expert (`pin_hot_experts = 2`)

Why (user): there is no need for extra ring space - the second hot expert can be sliced later in time, after the first one,
if there are enough entries and cold experts. Right: `assign_ring_regions` already supports it. Loads are numbered in order of
first use; load l lands in the region of the (l - R)-th load to RETIRE, so the second hot expert's load takes the region the
last cold load of the first phase frees - before the first hot expert's last chunk finishes (its weights prefetch behind that
chunk) - and the cycling region then becomes the one the first hot expert frees. At any time: one pinned load + one cycling load.
The down ring follows the same load order (`down_weights_per_load` is on whenever pin is on).

Implementation (`expert_schedule.hpp::pin_hot_expert`, option `pin_hot_experts`, default 1 = unchanged): hot = the largest;
hot2 = the next largest if it is not cold and is itself >= pin_min_ratio x the mean of the rest; the cold experts are split
between the two in proportion to their sub-blocks (each gets at least one); each hot expert is cut into at most
(its cold experts + 1) chunks, one cold expert after each; the larger experts follow. A second hot expert with fewer than 2
cold experts to share, or fewer than 2 chunks, stays a plain 'larger' expert. Loads in first-use order; falls back to the plain
order if the regions cannot be assigned, as before.
`pin_schedule_model.py` is a host model of the schedule logic (pin_hot_expert + assign_ring_regions): over the 364 sweep routings
the second hot expert is sliced in 27 of 63 zipf, 30 of 126 hot-k, 12 of 42 dirichlet, 3 of 63 lognormal routings; over 20000
random routings (4-64 experts, 64 / 128-row sub-blocks, random ratios / cold / chunk) 6486 sliced two hot experts and NONE
fell back on the region check.

Correctness: accuracy + determinism, watcher + asserts, with ratio 4 / auto cold / 2 hot, on 4 stages x 3 routings (two hot
experts at 50% of the tokens, at 30%, zipf 1.2; the model says 'sliced 2' for five of them: glm53 4x4 two-hot-50, glm53_flash
two-hot-50 and zipf, k3 8x4 two-hot-50 and zipf): 24/24, worst-expert PCC 0.998 (as the plain order). Default settings
(`pin_hot_experts` 1): 62/62 and the default timings unchanged (471.7 / 1061.5 / 1188.6 / zipf 4x4 1259.4 us).

Perf (`pin_sweep2.py`, config 'ratio:chunk:cold:hot', the same 364 cases, one run), vs the default 8:1:2:
| setting | mean | worst | best | cases > +1% | > +3% | < -1% |
|---|---|---|---|---|---|---|
| auto cold, 1 hot (4:1:0:1) | -1.33% | +3.0% | -13.3% | 13 | 1 | 101 |
| auto cold, 2 hot (4:1:0:2) | -1.86% | +1.3% | -17.1% | 3 | 0 | 107 |
| cold 2, 2 hot (4:1:2:2) | -1.20% | +3.0% | -15.3% | 12 | 0 | 83 |
2 hot vs 1 hot (both auto): mean -0.55%, worst +1.3%, 61 cases better than -1%.
By family, 2 hot vs default (1 hot vs default): zipf -4.05% (-3.37%), dirichlet -3.43% (-2.60%), hotk -1.72% (-0.90%), lognormal
-0.99% (-0.86%), uniform / sparse / bimodal ~0. hotk detail, 2 hot vs default (1 hot): (1, 0.3) -3.04% (-3.20%), (1, 0.5)
-1.87% (-1.95%), (2, 0.3) -0.15% (+0.05%), (2, 0.5) -5.69% (-1.52%), (3, 0.3) +0.11% (+0.13%), (3, 0.5) +0.31% (+1.10%).
By stage, 2 hot vs default (1 hot): glm53 4x4-10240 -3.55% (-2.77%), glm53_flash -3.31% (-2.44%), glm53 8x4-10240 -1.68%
(-1.68%), k3 8x4 -1.84% (-0.94%), k27 -1.55% (-0.75%), glm53 8x4-5120 -0.56% (-0.58%), k3 4x4-2560 -0.52% (-0.13%).
The case it was for - two hot experts holding half the tokens - goes from -1.5% to -5.7% (best single case -7.7% vs the 1-hot
slicing), and nothing with one hot expert moves (+0.1..+0.2%, noise). Worst case vs 1 hot: +1.3% (glm53 8x4-10240, one hot
expert at 50%).
Defaults unchanged. Opt in: `layout=dict(pin_min_ratio=4, pin_cold_sub_blocks=0, pin_hot_experts=2)`; Galaxy / the combine path
first (pinning also runs there). Not done: three hot experts (hotk (3, 0.5) is +0.3% vs default with two sliced, where the third
runs plain); the entries budget (`kMaxEntries`) was not stressed beyond the random model, which stays under 2 x experts.

## 2026-11-30 - percentiles over the 364 cases (p10 / p50 / p90 / p99 of the % change in op time; negative = faster)

Re-run (`pin_sweep2.py`, configs 8:1:2:1, 8:0:2:1, 4:1:0:1, 4:1:0:2; one run, 3 timed calls a case). Equal weight a case; the
cases are my distribution families x 7 stages x 3 seeds, not a production mix.

| ALL 364 | p10 | p50 | p90 | p99 |
|---|---|---|---|---|
| auto cold, 1 hot vs standard pin | -6.1 | -0.1 | +0.4 | +2.8 |
| auto cold, 2 hot vs standard pin | -7.3 | -0.1 | +0.4 | +1.1 |
| no pin vs standard pin | -0.7 | +0.1 | +4.2 | +17.7 |
| standard pin vs no pin | -4.0 | -0.1 | +0.8 | +1.3 |
| auto cold, 1 hot vs no pin | -9.0 | -1.1 | +0.8 | +3.3 |
| auto cold, 2 hot vs no pin | -9.8 | -1.4 | +0.8 | +1.5 |

| skewed only (zipf / lognormal / dirichlet / hotk, n=294) | p10 | p50 | p90 | p99 |
|---|---|---|---|---|
| auto 1 hot vs standard | -6.9 | -0.2 | +0.4 | +2.8 |
| auto 2 hot vs standard | -7.7 | -0.2 | +0.4 | +1.1 |
| no pin vs standard | -0.7 | +0.2 | +5.7 | +18.2 |
| standard vs no pin | -5.4 | -0.2 | +0.7 | +1.1 |
| auto 1 hot vs no pin | -9.5 | -1.7 | +0.7 | +3.4 |
| auto 2 hot vs no pin | -10.8 | -1.9 | +0.6 | +1.5 |

| 1-2 hot experts only (hotk (1|2, 0.3|0.5), n=84) | p10 | p50 | p90 | p99 |
|---|---|---|---|---|
| auto 1 hot vs standard | -6.0 | -0.1 | +0.4 | +1.2 |
| auto 2 hot vs standard | -7.5 | -0.4 | +0.3 | +0.8 |
| no pin vs standard | -0.7 | +0.7 | +9.5 | +18.5 |
| standard vs no pin | -8.6 | -0.7 | +0.7 | +1.1 |
| auto 1 hot vs no pin | -9.0 | -2.6 | +0.3 | +1.4 |
| auto 2 hot vs no pin | -9.8 | -4.2 | +0.0 | +1.1 |

The medians sit near 0 because most routings do not change at all (the ratio test leaves them in the plain order): the gain
is in the tail of cases where one or two experts dominate.
