# Ergo on the MoE block: lab playbook

Lab mode: hack, measure, keep what wins. Generic ttnn ops first, fused kernels only where a measurement says so.
Interfaces may be hacked (flags, env switches, a forked op); nothing here is meant to merge as is.

## Documents and the agent protocol

- `PLAYBOOK.md` (this file): goals, rooflines, design state, the experiment queue, a Results log.
- `KNOWLEDGE.md`: facts, traps, tools and code locations learned on the way, kept beyond any one experiment.
- `results/E<n>.md`: each experiment's full write-up (how to run, tables, what wasn't done).

Every agent (and the coordinator):
1. **Before starting**, read PLAYBOOK.md and KNOWLEDGE.md.
2. **While working**, append to KNOWLEDGE.md whenever you learn something another agent would otherwise rediscover: a
   trap, a tool, a code location, a hardware fact, a dead end and why. Append only (`cat >> ... <<'EOF'`), with
   evidence and the date; correct wrong entries by striking them through, never by deleting.
3. **At the end**, write `results/E<n>.md` and report back. The coordinator adds a dated entry to PLAYBOOK.md Results
   and updates the design sections it changes.
4. Dead ends count: write down what was tried, the numbers, and why it lost.

## The model (Amazon-FMR/Ergo, `transformers` `modeling_ergo.py`)

| | Ergo | GLM-5.3 (today's block) |
|---|---|---|
| H (residual width) | 8192 | 6144 |
| routed experts / top-k | 256 / 8 | 256 / 8 |
| expert MLP | **non-gated**: `relu2(x @ up) @ down`, I 4096 | gated SiLU, I 2048 |
| per-route output | **`rmsnorm(y_e) * g[e]`, g per expert [256, H], before the route weight** | none |
| router | sigmoid, bias for selection only, renormalized, x sqrt(8) | sigmoid + bias |
| shared expert | non-gated, Is 8192, then its own RMSNorm (one g) | gated, Is 2048 |
| layers | 64: layer 0 dense (I 32768), 63 MoE | |
| expert weights | MXFP4 -> we run bf4 (decided: not a concern now) | bf4 |

Scales that fold into our weights are folded (router scale, shared norm g into what follows if we want, eps
irrelevant). **The per-expert g does not fold**: an RMS norm is scale invariant, so `rmsnorm(y) * g` needs
`rms(y)` of the unscaled y; folding g into `W_down` gives `y * g`, whose rms differs. Either the norm's
consumer has g[e], or the producer (the down cores, which own their experts' columns) applies it.

## Goals

1. **G1 correct**: an Ergo MoE layer on the block (head, dispatch, flat experts + combine, tail) matching a torch
   reference (PCC >= 0.999 on bf16 activations, bf4 experts) on synthetic weights, QuietBox 1x4 and one chip.
2. **G2 norm**: the per-route RMS norm costs <= 5% of the experts + combine window (decide combine vs down cores
   by micro benchmark, not by taste).
3. **G3 geometry**: a non-gated flat expert layout on the 12 x 10 grid within 15% of its DRAM floor at the
   **half-Galaxy 4x4 per-chip load (16 experts a chip, 1180 us of weights)**, T 5k-10k. (8x4: 8 experts, secondary.)
4. **G4 fits**: the combine's accumulators and landing fit L1 at the chunk sizes we pick (below).
5. **G5 block**: whole-block time per stage, against the roofline table below.

## Target: the half Galaxy 4x4 (decided 2026-12-01)

The main target is the 4x4 stage (SP 4 on the ring x TP 4 on a line, EP 16: 16 experts a chip); the 8x4 is secondary.
Ergo on the 4x4 (roofline.py, us a layer; combine with fp8 wire rows, x0.53 of bf16; dispatch bf16 in 2 packets):

| T | rows/chip | owned | head (serial bound) | dispatch | experts DRAM | expert math | combine fp8 | window | tail | total |
|---|---|---|---|---|---|---|---|---|---|---|
| 5120 | 2560 | 320 | 894 | 388 | 1343 | 518 | 455 | 1732 | 419 | 3045 |
| 10240 | 5120 | 640 | 1788 | 777 | 1507 | 1036 | 911 | 2284 | 839 | 4911 |
| 15360 | 7680 | 960 | 2682 | 1165 | 1671 | 1553 | 1366 | 2836 | 1258 | 6777 |
| 20480 | 10240 | 1280 | 3576 | 1553 | 1835 | 2071 | 1822 | 3624 | 1678 | 8879 |

- The experts are DRAM-bound up to ~T 15k, then math-bound. **At T 10k math is already 69% of DRAM**, so
  compute efficiency (E1's 64-row sub-blocks) matters as much as the weight stream.
- **With fp8 rows the combine doesn't bind** at any T here; bf16 rows would (1706 at T 10k), and can't be sent anyway.
- **The TP collectives on the TP line are the largest cost outside the experts**: x all-gather 629 + shared RS 629 +
  tail all-to-all 839 at T 10k (H 8192 rows over a line of 4). The shared expert's math is 518 at HiFi2 (LoFi: 259).
  The dispatch (777) runs before the experts; hiding it under them is worth ~1/3 of the window.
- **L1 (E3) caps the 4x4 at about T 10240** with fp8 rows + FlatCores (int8 10752); a combine-side norm costs ~1k
  tokens (9728). The 4x4 operating point is therefore ~T 10k, where the sums (o = 640, 1088 KB a core on 19 cells) bind.
- QuietBox proxy of a 4x4 chip: **Ergo-64 on the 1x4 at T/4** (16 experts a chip).

## Rooflines (`roofline.py`: the MoE Block Timeline artifact's model, non-gated experts)

Same hardware as the artifact: 120 cores x 4096 FLOP/cycle (LoFi) x 1.35 GHz = 663 TFLOP/s; DRAM 512 GB/s;
2 x 25 GB/s links a direction; experts bf4 (0.5625 B), shared expert bf8 at HiFi2. us a layer, uniform routing.
`head` is a serial bound (x AG + shared expert + router + RS), cruder than the artifact's schedule.

Ergo, Galaxy 8x4 (8 experts a chip, 302 MB of expert weights a chip a layer):

| T | rows/chip | head | dispatch | expert W only | experts (W + rows) | expert math | combine | window | tail | total | tok/ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2560 | 640 | 150 | 94 | 590 | 631 | 129 | 277 | 724 | 52 | 927 | 2761 |
| 5120 | 1280 | 290 | 187 | 590 | 672 | 259 | 554 | 859 | 105 | 1254 | 4084 |
| 10240 | 2560 | 580 | 374 | 590 | 754 | 518 | 1108 | 1483 | 210 | 2272 | 4507 |
| 20480 | 5120 | 1159 | 749 | 590 | 918 | 1036 | 2217 | 2966 | 419 | 4544 | 4507 |

Ergo, half Galaxy 4x4 (16 experts a chip, 604 MB a chip a layer): T 5120 -> window 1732, total 3045;
T 10240 -> window 2482, total 5109 (combine 1706 binds). GLM-5.3 for scale: 8x4 T 10240 window 1112, total 1583.

What it says:
- **Experts are DRAM-bound up to ~11.7k tokens on the 8x4** (math = DRAM weight read at 2915 rows a chip);
  590 us of weights a layer is the floor, 1.78x GLM's (332 us).
- **The combine binds from T ~ 7k (8x4) on the links**: rows are 16 KB (H 8192). Pre-summing a token's rows on
  the source chip saves only ~9% on the 8x4 (7.2 expert chips a token of 8 routes), ~18% on the 4x4.
  Note: a combine-side norm makes pre-summing impossible (each route needs its own rms); a down-core-side norm keeps it possible.
- **The head is as big as the window** at T 10k on the 8x4 (580 us: the shared expert, Is 8192 at HiFi2, is
  ~4x GLM's). The shared expert's fidelity and its overlap with the dispatch are worth a look later.

### Galaxy per-chip load on the QuietBox (lab proxy)

Per-chip load = (experts a chip, rows an expert, tokens owned). Ergo-E' on the 1x4 at chunk T' matches a Galaxy
stage with E' = 256 x 4 / N and T' = T x 4 / N:
- Galaxy 8x4 at T: **Ergo-32 on 1x4 at T/8** (8 experts a chip, T/32 owned, T x 8 / 256 rows an expert).
- Half Galaxy 4x4 at T: **Ergo-64 on 1x4 at T/4**.
The links are not the Galaxy's (top-8 of 32 over 4 chips): use it for chip-internal work, not for the combine's links.

## Combine L1 (the accumulators)

Each accumulator core (A <= 32, `kAccMax`) holds, today (`combine_program.cpp`):
fp32 sums `ceil(o / A) x H x 4` + landing ring `>= (N - 1)` slots of `2H + 64` B + row / out / weight CBs (~68 KB at
H 8192). o = T / N tokens owned a chip. KB per accumulator core, A = 32, landing depth 1:

| stage | T | owned | sums | landing | total | % of 1.5 MB | chip's sums / 120-core grid L1 |
|---|---|---|---|---|---|---|---|
| 8x4 | 5120 | 160 | 160 | 498 | 726 | 47% | 5 MB / 2.8% |
| 8x4 | 10240 | 320 | 320 | 498 | 886 | 58% | 10 MB / 5.6% |
| 8x4 | 20480 | 640 | 640 | 498 | 1206 | 79% | 20 MB / 11% |
| 4x4 | 5120 | 320 | 320 | 241 | 629 | 41% | 10 MB / 5.6% |
| 4x4 | 10240 | 640 | 640 | 241 | 949 | 62% | 20 MB / 11% |
| 4x4 | 20480 | 1280 | 1280 | 241 | 1589 | 103% | 40 MB / 22% |

(GLM-5.3 on the 4x4 at T 10240, which runs today: 713 KB.)

What it says:
- The grid has the L1: a chip's sums are 3-11% of the 120 cores' L1 at the chunks we care about. The per-core
  number is the problem: 32 accumulators carry it all, plus a landing ring of 31 x 16 KB on the 8x4.
- Levers: more accumulators (kAccMax 32 -> 64 halves the sums a core), the landing pool on the flat cells
  (`CombineLanding::FlatCores`: the landing leaves the accumulators), chunk splits (`chunk_splits`: re-reads
  every expert's weights, costs 590 us a split on the 8x4, the last resort).
- The norm adds no persistent accumulator state if the combine gets a per-row scalar (rsqrt x weight). A combine-side
  g needs g[e] per landed row: from DRAM, 16 KB a row (8x4 T 10240: 2560 rows -> 42 MB, +80 us of DRAM a layer,
  +11% on the experts' 754), or an L1-sharded g table (4 MB bf16 a layer = 34 KB on each of 120 cores).

## A row does not fit a fabric packet

Blackhole's max fabric payload is **15232 B** (`erisc_datamover_builder.hpp:384`: the 16 KB ERISC channel buffer less
the header), and it can't be raised. A bf16 Ergo row + trailer is 16416 B (`combine_program.cpp:169` checks it).
The dispatch's x rows (also H 8192 bf16) hit the same limit. Ways out:
- **(a) quantized wire rows** (`origin/mstaletovic/flat-expert-quantize-lb`): the down cores quantize y to fp8 e4m3 /
  int8 with pow2 block scales (`y_quant.hpp`), and the combine consumes them (`RowStager` / `RowWeigher`).
  8192 + 512 B of scales + trailer ~ 8.7 KB. **It also halves the combine's link bytes**: on the 8x4 at T 10240 the
  combine drops from ~1108 to ~580 us, below the experts' 754, so the window is bound by the experts (DRAM, then math from ~11.7k) up to ~T 14k.
  `y_quant` already does a per-row reduce (amax) on the down compute's SFPU, so a per-row sum of squares could share that pass.
  The same branch splits dispatch rows over packets narrower than a row (0e2b0e57807).
- **(b) the combine split in two** (two halves of 4096 columns, 8 KB bf16 rows): it halves the sums per accumulator core
  (like kAccMax 64), but the rows / packets double and the link bytes don't change (the combine still binds from ~7k).
  A route's scale `w * rsqrt(sum over the full row)` must be known before either half accumulates, so the full-row
  sum comes from the down cores (in both halves' trailers) or from an exchange between the paired accumulators.
- Both point toward the down cores computing the row's sum of squares. Under (a) it can share y_quant's pass; under
  (b) it's the only place the whole row is seen without an exchange. The combine then just multiplies by a scalar.

## The norm: where

| | combine-side (accumulator) | down-core-side (producer) |
|---|---|---|
| sum of squares | the landed row (bf16, 8 tiles of 1024) - blaze's `mul_reduce_scalar` from the CB, then `add_rsqrt` | partials of each down core's 256 columns (32 cores), 32 floats in the row's trailer, the combine adds them |
| g[e] | per landed row from DRAM / an L1 table (above) | free: the down core's own column slice, 8 x 256 values |
| DEST | a row is 8 fp32 tiles; DEST half holds 4 (DH): two passes over the row in L1, sum first, scale second | per down core 8 column tiles, fits |
| pre-summing on the source | impossible | possible |
| combine change | the weight scalar becomes weight x rsqrt(sum/H + eps) | same, with the sum from the trailer |

(Correction: the following is tt-metal's deepseek_v3_b1 RMS norm, not tt-blaze's; tt-blaze has its own, see KNOWLEDGE.md and E2b.)
deepseek_v3_b1's RMS norm (`models/demos/deepseek_v3_b1/unified_kernels/rmsnorm.hpp`) is built from metal LLKs:
`api/compute/experimental/{mul_reduce_scalar, add_rsqrt, rmsnorm, pack_block}.h` plus `mul_reuse_dest`
for g. It is written for decode (one row's tiles in DEST at once); a 16-tile H 8192 row in fp32 does not fit DEST,
hence the two passes / tuning.

User's prior: combine-side. Decide by E2.

## Geometry: non-gated

GLM's 64 gate/up : 32 down split follows its weights 2:1 (gate + up vs down). Ergo's up and down are both
H x I = 33.5 M values (1:1), so the weight read wants ~equal core counts; the matmul FLOPs are equal too.
Delivery per chip at the 8x4, T 10240 (2560 rows a chip, window ~750 us):
- x to the up cores: 16 KB a row -> 42 MB, ~56 GB/s sustained (GLM today: 12 KB rows, 31 MB in ~455 us, ~69 GB/s).
- h to the down cores: 8 KB a row (I 4096) -> 21 MB, ~28 GB/s, but to a down grid ~1.6x today's (32 -> ~50 cores).
- A NoC link is 64 B/cycle x 1.35 GHz = 86 GB/s a direction (assumed); multicast reaches a rectangle with one send.
Candidates: (a) two rectangles up | down ~50 : 50, h multicast to the down rectangle; (b) one rectangle that runs up
then down per expert (no h hop across the grid, an h all-gather inside it); (c) up N-split, down K-split on the same
cores (h stays local, y partials need an on-chip reduce: H x fp32 per row per core, too much on paper).

## Experiments (queue)

Each experiment: a chip, a test under `models/demos/moe_block/lab_ergo/`, results appended below.
**Measuring (corrected by E1):** time with **fast dispatch + `--profile`** (DEVICE KERNEL DURATION, median of >= 5
calls after 1 warm-up), on the 11 x 10 grid. Under `--slow` the host launches cores one by one: FIRST TO LAST START
is ~770 us and inflates DEVICE KERNEL DURATION (GLM flat 1207 vs 517 us real), and subtracting it doesn't fix it.
Always check the FIRST TO LAST START column. Use `--slow` (12 x 10) only for layouts that need the 12th column, and time those
with in-kernel cycle counters measured after a start barrier. With `--profile` pass a node id (`file::test[id]`), not
a quoted `-k` (tracy splits it).

| id | what | how | chip |
|---|---|---|---|
| E0 | torch reference + generic-ops Ergo layer on one chip (one chip's share: 8 experts, its rows) | ttnn.matmul / relu / square / rms_norm / mul, `ttnn.sparse_matmul` if useful | 0 |
| E1 | flat expert at H 8192, today's kernels: gated I 2048 (= Ergo's up bytes) | existing op, the x path at H 8192 | 1 |
| E2 | norm micro benchmark on one core: accumulate (today) vs + sum of squares + rsqrt (two passes) vs + g from L1 / DRAM; and the down-core variant | lab compute kernels, blaze LLKs | 2 |
| E3 | combine at H 8192: which (T, stage) plans fit; kAccMax 64; FlatCores landing | existing op, host planner first, then device | 3 |
| E4 | non-gated flat expert (v0 done: results/E4.md); next: 128-row down side, up:down split, norm on the down cores | flat kernels, lab switches | 1 |
| E5 | per-route norm in the combine, end to end vs E0's reference | after E2 | |
| E2c | combine-side norm on metal's experimental rmsnorm.h (scalar from DEST, chunked reduce): R1 full norm, R2 the down-core design's combine half, R3 + g | one core | 2 |
| E2b | tt-blaze's RMS norm (batched_row_norm LLK, row_rms / rmsnorm_chunked / dist ops) in our two placements | study + one-core benchmarks | 2 |
| E9 | the dispatch column's L1: what FD and the services leave, NoC bandwidth into it, integrity under FD + fabric | lab bindings `_lab_svc_*`, e9_noc.cpp | 0 |

## Running (fan-out)

`scripts/run_safe_pytest_fanout.sh --chip N [--slow] [--profile] [--timeout S] <test> [args]` - one chip a run,
several runs at once (a chip each). Status: `--status`. It shares `/tmp/tt-device.lock` with the plain
`run_safe_pytest.sh` (which waits for all fan-out runs and they for it); a reset waits for every chip's run.
Per chip: kernel cache `~/.cache/tt-metal-cache-chipN`, profiler dir `generated/profiler-chipN`, log `/tmp/fanout-chipN.log`.
Verified: chip 0 `--slow` -> 12x10 grid, chip 1 fast -> 11x10, in parallel (`test_lab_smoke.py`).

## Results

(append: date, experiment, chip, numbers, what it changes)

**2026-12-03 E9 (QB): the dispatch column's L1** (`results/E9.md`, `test_e9_dispatch_l1.py`). FD uses (11,0)
prefetcher and (11,1) dispatcher; (11,9) is reserved for the RT profiler. (11,2..8) are claimable service cores with
1426 KB each. **11.86 MB a chip** (7 claimed x 1424 KB + profiler core 1408 KB + dispatcher above 0xc0000 768 KB)
stayed intact through matmuls on one chip and through all_gather + matmul on the 1x4 fabric mesh.
- NoC: one core's L1 caps at ~80 GB/s. The column as a whole reaches 413 GB/s writing on NOC1 and 332 reading on
  NOC0, but only ~100-120 the other way round. Identical to a worker column.
- The H2D / D2H / D2D services each take one of the 7 cores but use little L1 (H2D ~650 KB at 10 KB pages, D2H / D2D
  receiver ~0, D2D sender <= 128 KB).
- Fits written-once / read-once data (staging, partials); not the A cells' read-modify-write.
- Lab bindings `_lab_svc_*` added. The services themselves can't start on the QB (host DMA pinning fails, #47909).

**2026-12-02 E6d (QB): one route-norm path** (`results/E6.md` E6d). The combine-side norm (g-row reads, g cache, FPU
sum of squares) deleted; the down-core norm runs at every chunk, the planner taking >= 43 down cores (<= 6 columns)
when the norm is on. 2560: 32 up x 4 + 43 down x 6, A 26, experts + combine 3122 -> 3097 us.
- 640 / 1280 unchanged (1486-1510 / 1685-1694 a chip). PCC and determinism unchanged; GLM bit-identical.
- One registry `_lab_set_route_norm(addr, eps)`; MOE_LAB_RN_DN / RN_SKIP / RN_GCACHE / CMB_FID gone.

**2026-12-02 E6c (QB): the route norm on the down cores** (`results/E6.md` E6c). g x y and the row partial sums of
squares in the down cores' DEST (a fused SFPU pass + SFPU row reduce); partials in the combine slot; s on the
accumulator reader (integer sum, soft-float rsqrt); no reuse-dest.
- Experts + combine, 640 / 1280: 1530-1545 / 1711-1758 (g cache) -> 1488-1511 / 1650-1693 us. No norm is
  1453-1482 / 1590-1619.
- PCC and determinism unchanged.

**2026-12-02 E6b (chip 0 + QB): more math cores, an uneven up split** (`results/E6.md` E6b). 48 up (3, 3, 2) + 43 down
= 91 balanced math cores (was 64), XDEPTH 6.
- Standalone, 1280 / 2560: 1820 / 2952 -> 1567 / 2053 us.
- Block experts + combine at 1280: 2024 -> 1822 us. The slowest chip is chip 3, with 10 % more routed rows.
- 640 is unchanged (weight-bound). 2560 now splits (A 10), so it keeps the old layout.

**2026-12-02 E6 (QB 1x4, all chips): the full Ergo block, every op >= 50 % of its roofline** (`results/E6.md`,
`test_e6_block.py`). Head -> dispatch -> experts + combine (route norm fused) -> shared norm (E7) -> tail, Ergo-64 at
chunk 640 / 1280 (the 4x4 stage's T 2560 / 5120 load), 2560 also runs.
- % of SOL at 640 / 1280: head 58 / 56, dispatch 73 / 76, experts + combine 81 / 66, shared norm 52 / 69,
  tail 53 / 60; block 2044 / 2981 us (76 / 65 %).
- PCC 0.985 (bf4 shared; 0.9915 bf8). Bit-identical over 10 eager + 10 traced calls.
- GLM-E64 unchanged (0.9913, bit-identical).

**2026-12-02 E7 (chip 2): the fused shared-expert RMS norm** (`e7_shared_norm.py`, `results/E7.md`).
- One generic_op over 11 x 10 that runs in place and is trace-safe.
- R 160 / 320 / 640: 19.6 / 29.9 / 54.5 us, 52 / 69 / 75 % of SOL (ttnn.clone: 15.7 / 28.6).
- The composite took ~55-80 us and was not trace-safe.

**2026-12-01 E1 (chip 1): today's flat expert at H 8192, gated proxy I 2048** (`results/E1.md`, `test_e1_flat_proxy.py`).
Plans and passes at H 8192 (expert PCC >= 0.998). 8 experts a chip, fast dispatch, us:

| R a chip | Ergo proxy | GLM | % of DRAM floor (442 / 332) |
|---|---|---|---|
| 1237 | 698 | 517 | 63% / 64% |
| 2500 | 1168 | 746 | 38% / 45% |
| 5034 | 2081 | 1186 | 21% / 28% |

Each row costs 2.05x GLM's (0.37 vs 0.18 us), where FLOPs and x bytes are only 1.33x. Cause: `gu_dst`
(flat_routed_expert_plan.cpp:62) allows full 8-tile DST row passes only when the x ring holds a sub-block's whole K
(Ht/8 <= x_slots). The ring tops out at 24 slots and H 8192 has 32 K-blocks, so sub-blocks drop from 128 to 64 rows. L1
isn't the limit (Ergo's arena is 1.05 MB vs GLM's 1.34). A/B: GLM forced onto 64 rows costs 0.28-0.29 us a row, and
Ergo's 0.37 is that times the H ratio.
What it changes: (1) the 50:50 non-gated split is right, since with 64:32 the down cores would bind; (2) E4 has to get back to
128-row sub-blocks: a 32-slot x ring, K-split row passes, or a one-slice weight ring. At I 4096 the down side also
falls to 64 rows (one 128-row h buffer is 557 KB, beside a 590 KB weight ring).

**2026-12-01 E3 (host + chip 3 probe): combine L1 at H 8192** (`results/E3.md`, `results/e3_tables.md`,
`combine_plan_model.py`: a Python mirror of the planner, which matches the C++ `combine_auto` on 9000/9000 cases).
**Corrects the "Combine L1" section above:** A is not 32. The flat expert takes 101 of 120 cells, so 19 combine cells
remain, and `A = min(kAccMax, cells, kHandoffDests - ports)`: 11 with ports apart, 19 on the ports. The arena is
1382 KB a core. What binds is the fp32 sums on too few cells (o = 640 is 1088 KB), not kAccMax: raising kAccMax to 64 alone buys 0.
Largest T (8x4 / 4x4): **fp8 rows 20480 / 10240** (FlatCores landing, which the host can select today), int8 21504 / 10752,
fp8 with landing rings only 16384 / 9728, H-halves 12288 / 6144 (H-halves save no L1, they only fix the payload), fp8 + chunk_splits 2
40960 / 20992 (+590 us a split), fp8 + 16 down cores + kAccMax/handoff 64: 37888 / 19456.
Combine-side norm: about 63 KB a core more for fp8 (g row CB, a second held row, scratch), so the largest T drops by about 1k; fp8 on the 4x4 at
10240 no longer fits, int8 does. A g table on the combine cells alone (216 KB each) is not viable.
Dispatch: on main, `sparse_dispatch_2d_device_operation.cpp:94` rejects 16 KB x rows; 0e2b0e57807 sends each row as 2 packets.
**2026-12-01 E2 (chip 2): per-route norm micro benchmark, one core, H 8192** (`results/E2.md`, `test_e2_norm.py`,
`test_e2_down.py`, `kernels/e2_*`). All variants match torch.
Combine side, ns a row (budget 9-14 us): today's accumulate 510; + sum of squares + rsqrt in two passes 1458 (+948);
+ g from L1 2297; int8 rows 1080 / 2060 / 2870. The sum itself is about 25 ns a tile; pass 1 is dominated by the serial
reduce -> rsqrt -> pack -> unpack chain each row, so a sum that arrives in the trailer saves little unless the rsqrt is batched over 32 rows.
`mul_reduce_scalar` truncates fp32 products through a bf16 srcA, so sum(y^2) is ~0.5% low (-0.3% with the unpack-side
reconfig); a fully fp32 sum needs the SFPU. fp8 rows would need a full dequant pass before squaring.
Down side, per block of 32 tokens x 256 columns (ideal matmul 12.1 us): g multiply + partial sums of squares +640 ns (5.3%);
inside the y_quant pass +1.74 us (that pass, 2.5-3.0 us a 2-tile pass against ~3.0 us of matmul, still hides,
with little slack; not measured on a real down core). Adding partials on a TRISC is software float, +6.9 us: don't.
**Decision input: the norm goes on the down cores.** g is free there, the sum is exact from fp32 y in y_quant (the same
code for fp8 and int8), it serves the H-halves split (both trailers carry the 32 partials: 128 B), and it keeps
pre-summing possible. The combine only folds w x rsqrt(sum / H + eps) into its scalar.

**2026-12-01 E4 v1 (chip 1)** (`results/E4.md` "v1"): **4x4 T 5120 1641 us (-21%), T 10240 2124 (-31%), 8x4 T 10240 1106
(-27%)**, PCC 0.998 all routings, bit-identical. Wait accounting (`FLAT_LAB_PROF`) showed the down side bound; v1 = 37 down
cores x 7, a 1.9-expert down ring, gate/up 128-row sub-blocks sent as 32-row down sub-blocks (`FLAT_LAB_MTD`, + the
`SE_SORT_RPS` order fix), 3 h buffers. T 10240 is now down-math-bound (~92%), T 5120 at 82% of the DRAM floor (GO
lockstep on the slowest down core). The up side idles ~75%.

**2026-12-01 E4 v0 (chip 1): Ergo's non-gated experts on the flat routed expert** (`results/E4.md`,
`test_e4_nongated.py`). **The shape we want works**: relu(x up)^2 down, H 8192, I 4096, bf4, y to DRAM (not normed).
Lab switches `FLAT_LAB_NONGATED=1` (+ `FLAT_LAB_DRING=1.0`, pin 0, `FLAT_LAB_GU_FULL_SYNC=1`). PCC 0.998 vs bf4 weights
on uniform / zipf / edges / hot / sparse / single routings. 64 up x 2 tiles, 32 down x 8 columns, **64-row sub-blocks**
(the down core can't hold a 590 KB expert slice + 557 KB of 128-row h). us: 4x4 T 5120 2084 (64% of the
1343 floor), 4x4 T 10240 3067 (49% of 1507), 8x4 T 10240 1512 (50% of 754). Next: the down side back to 128 rows, the
up:down split, then the norm on the down cores.

**2026-12-01 E2b (chip 2): tt-blaze's RMS norm** (`results/E2b.md`; the real tt-blaze repo, headers included in place
via `compiler_include_paths`). batched_row_norm (single SFPU pass in DEST, <= 8 rows a tile: not usable on a 32-token
down block) on a combine row: +0.90 us a row, exact (E2's two-pass: +0.94 us, 0.3-0.5% low). blaze's op path (FPU
squares, SFPU rsqrt, `bcast_col_dest_reuse`): +0.68 us HiFi4 / +0.34 us HiFi2 (4% of the 4x4's 8.5 us budget). g on the
combine adds another +0.5-0.86 us a row. Down side: E2's Y x Y^T diagonal +327 ns a block (+640 with g), blaze's RowRms way
+1014 ns with 5x the error. Turning 32 partials into w x rsqrt: 14-21 ns a route; applying a ready scale: +31-81 ns a row.
**Conclusion: the down cores do the sums of squares and g; the combine batches the rsqrt over 32 routes and applies the
scale from DEST (~1% of the budget).** The combine-side norm alone could fit (HiFi2, bf16 DEST), but g, fp8 wire rows,
L1 and pre-summing rule it out. Also: the combine's accumulate at HiFi2 is 515 -> 286 ns a row at -0.4% scale bias.

**2026-12-01 E1b (chip 1): full-sync gate/up DST** (`results/E1b.md`). Lab switch `FLAT_LAB_GU_FULL_SYNC=1`
(planner only, env-gated). 128-row sub-blocks at H 8192 with x streamed: Ergo proxy 665 / 883 / 1527 us (x ring 12) vs
E1's 698 / 1168 / 2081, i.e. **-5 / -24 / -27%**, 1.29x GLM a row (the H ratio). GLM also gains (-3 / -9 / -1%). PCC unchanged.
x ring 8-24 within 7%; at <= 16 slots the flat arena is 1.247 MB (24: 1.448). **This is E4's gate/up starting point.**

**2026-12-01 E0 (chip 0): torch reference + generic ops, one chip's share** (`ergo_ref.py`: the reference others
import, see its header; `test_e0_chip.py`, `test_e0_norm.py`, `results/E0.md`). PCC against bf4-rounded weights is 0.9997+ at
every stage. Against fp32 weights it is ~0.985, all from the bf4 rounding: **G1 is measured against bf4-rounded weights.**
Generic ops, fast dispatch, us for 8 experts at R 160 / 320 / 640: best up + down matmuls 1569 / 1902 / 2155
(2.7-3.7x the 590 us floor; 1D configs win at small R, 2D multicast at large R); norm as a block-sharded op 126 / 129 / 163
(default interleaved ~1000); best total 1955 / 2529 / 3272 against the roofline's 672 / 754 / 918. A separate norm
op is 5-15% of the window, so it misses G2; it belongs in the kernel (E2: the down cores). Generic ops are a correctness baseline,
not a perf path.

Caveats: Ergo's flat layout here is E1's gated stand-in; E4's real cell count moves every table. Margin at the largest
T is only 6-8 KB.
