# Flat routed expert: GLM-5.3, 16 experts a chip (4x4 stage), M ~ 320 — perf worklog

Branch `mstaletovic/flat-expert-perf-glm16`, from `origin/mstaletovic/moe-flat-combine-lab-wip` (`0f15f622221`).
Goal: speed up the flat routed expert alone (no quantization) for GLM-5.3 (H 6144, I 2048, E 256, K 8) at 16 experts
a chip, M ~ 320 (chunk 10240), without more experts a chip. Single Blackhole p150b (11 x 10 workers), 1.35 GHz.
Numbers: `test_flat_routed_expert_checks.py` perf medians (5 runs), run through `scripts/run_safe_pytest.sh`.

## Where the time goes (probes)

Measurement probes: `FLAT_ZZ_PROBES=1` + `TT_METAL_DEVICE_PROFILER=1` (kernels/zz_probes.hpp; summed waits a kernel
emits at its end). Report script: per-probe mean / min / max over cores; a grid view per core.

GLM 4x4 M 320, after the commits below (1094 us):
- gate/up (64 cores, the critical path): span ~1050 us; math (TRISC1 acquire -> commit) 19.4 cycles a tile vs 18.1
  for the same 2 x 2 matmul_block_k alone (single-core microbench, kernels/mm_shape_bench_*); x wait ~90 us, almost
  all in the first two sub-blocks (supply ramp + snake fill; the snake tail starts ~50 us after the head and, through
  the h buffers, every core runs at the tail's pace); weight wait ~15 us.
- down (32 cores): busy ~750 us, waits on h ~260 us; finishes ~20 us after its last h (~55 us after gate/up's mean).
- Block shape / per-call overhead: 2x2 half sync 18.15 cycles, K 8 vs 32 a call only 2% - not the gap.

## Committed

| commit | change | GLM 4x4 10240 uniform |
|---|---|---|
| `15116bf869b` | x ring grown into the arena's leftover L1 (pair splits; off in the combine, whose landing pool uses that L1) | 1258 -> 1217 (-3.3%) |
| `f3fcf1d0ed0` | x forwarder: 6 pieces in flight for experts of 6+ row tiles, 3 below (6 everywhere slowed short experts / the Galaxy MoE block) | -> 1157 (-5.1%) |
| `e0f2d6148c2` | x snake + head writes on unicast VC 3 (was VC 1 with the weight read requests; h 0, y 2) | -> 1108 (-4.1%) |
| `789fcaa2888` | gate/up weight grants capped at 8 until a core's first sub-block x is in (loads of 24+ blocks) | -> 1094 (-1.4%) |
| `ef26bcabe09` | 1 gate/up weight read in flight at 16+ experts a chip, whole-tile gate / up (was 2); determinism test compares token rows only | 1096 -> 1093 (-0.3%); M 80 / 160 / 240 / 480 -2.9 / -2.7 / -4.7 / -0.8%, zipf -1.6% |

Zipf 1381 -> 1288. Every commit: full perf matrix (21 cases, all models) + accuracy / determinism (52 passed).
Side effects elsewhere: 8x4 10240 -10%, DSV4.1-Flash hot -15%, K3 hot -3%; worst +1% (short experts).

## Tried, not kept (measurement switches, all default off)

- `FLAT_ISO` bits (1 no gate/up weight reads, 2 no down weight reads, 4 no x DRAM reads): M 320 1156 -> 1060 / 1151 /
  1163. Only the gate/up weight reads slow x: NoC contention (their NOC0 responses run down the snake's columns), not
  DRAM bandwidth.
- `FLAT_GU_W_NOC1=1` (gate/up weights read by the BRISC on NOC1): 1768 us - the helpers' x DRAM reads (NOC1) 160 -> 645.
- `FLAT_X_MCAST` (x multicast over each rectangle, no snake; a freed word a core on the primary): plain 1836, linked
  within a super-block 1417, + posted no change, VC 5 no change. Issue rate on the primary and the slowest-of-40 slot
  freeing bound it. First version hit a watcher NOC alignment error (semaphore source word not 16-byte aligned) - fixed.
- `FLAT_X_STATE=1` (stateful forwarder writes): no change. Re-checked on top of custom_mm / x split (set_state carries
  VC 3, the with_state call keeps it): M 80 798.2 -> 798.5, M 320 1056.4 -> 1056.1. The snake waits for arrivals /
  downstream slots, not for issue cost (the saving is a few register writes a packet).
- `FLAT_X_PIECES` 8 / 2 pieces a block: +14% / +3% (4 best). Batched XARR increments (kept, neutral at 4).
- `FLAT_EVEN_RECTS=1` (two 4 x 8 rectangles, east relays in the anchor column): +1.8% - weight waits up (down cores
  off the bank anchors). The p150 grid only fits 4x10 + 3x8 as full rectangles otherwise.
- `FLAT_W_CAP` (weight ring capped for the whole run): 36 of 48 +2.5%, worse below.
- `FLAT_GU_FULL_SYNC`, x ring 29+ (falls back to MT 2 / 1), `FLAT_NO_ROW_PASSES`, relay landing 3/4, down ring 2.5/3,
  `FLAT_X_NOC1`, `FLAT_RELAY_HN`, matmul_block_k (kept, bit-identical, neutral), skip activation (free): no gain.
- `FLAT_DW_BATCH` 1 / 4 (down weight reads a barrier): no gain.
- `FLAT_GU_RIF=1` (one gate/up weight read in flight, not 2): GLM 4x4 M 80 / 160 / 240 -3.2 / -3.4 / -4.0%, the 8 cores
  of a bank share it more evenly (at 2, some cores of a bank waited 300-450 us at M 80, their slot-mates 6-30).
  8 experts a chip and unit splits slower (DSV4.1-Flash up to +7%). Enabled at 16+ experts a chip, whole-tile gate / up
  only (A/B over the 23-case matrix: GLM 4x4 -0.3 .. -4.7%, every other case within +-0.8%).

## custom_mm for the gate/up matmul (full [32, 32] in0 tiles)

Gate/up matmul per core and expert: x [M, 192 K tiles] @ W [192, 2] (one gate/up tile pair a core); K blocks of 8
tiles (24 an expert), MT 4 row tiles a sub-block, DEST passes of rt 2 x ct 2 (fp32 half sync), so matmul_block_k
calls of 2 x 2 x 8. Plain custom_mm extended to full [32, 32] in0 tiles + rt_dim (the commit before this one in
tt-llk / the compute API; bfp in0 needed the SrcB base stepped per tile, not the face counters). Single core,
cycles a tile matmul: 2x2x8 18.14 -> 16.65, 2x2x24 17.85 -> 16.34, bit-identical. In the op the gate/up matmul
runs at ~16.8 (was ~19). Default on (FLAT_GU_CMM=0: off).

| GLM 4x4 | matmul_block_k | custom_mm |
|---|---|---|
| M 80 | 800.0 | 802.1 |
| M 160 | 904.2 | 901.7 |
| M 240 | 987.7 | 979.1 |
| M 320 | 1093.9 | 1066.8 (-2.5%) |
| M 320 zipf | 1265.7 | 1215.2 (-4.0%) |
| M 480 | 1497.6 | 1389.4 (-7.2%) |

GLM 4x4 accuracy + determinism pass. M 320 after it (per-expert probes ZZ-GU-EX/EW/ET): expert 0 107 us (x wait
35, weight wait 27), experts 1-15 55-64 us each with 4-10 us x wait (ideal math ~51). x wait is uniform over the
rectangle (head cores too) and every wait is in pass 0: with row passes an x block is freed only in the last pass,
so the next sub-block's x can only come in behind it and then has to arrive at pass speed (~87 GB/s, the link).
FLAT_GU_FULL_SYNC=1 / FLAT_NO_ROW_PASSES=1 (one pass): 1164.7 / 1202.6 (worse). Next: x blocks of a pass's rows
(x_row_tiles), each pass reading and freeing its own (WIP commit after this one, untested).

## x path split per row pass (x_row_tiles)

With row passes the x of a sub-block now travels as one x sub-block a pass (2 row tiles), and each gate/up pass
frees its own x blocks, so the next x streams in through the whole sub-block. First device runs took the host down
twice: the helper relay measured the x schedule in 128-row sub-blocks (a ~4 GB landing write for an expert's last x
sub-block) - fixed, and the schedule now carries its rows a sub-block; then the host placed helper 1's landing ring in
MT-row super-blocks (every odd super-block read from the wrong place) - fixed. Pieces: a row tile a piece (4 pieces a
2-row block halved the bytes in flight: M 320 1192 vs 1055).

GLM 4x4 with custom_mm, split vs not: M 80 796 / 802, 160 888 / 902, 240 965 / 979, 320 1055 / 1067, 480 1374 / 1389
(about -1%). x wait barely moved (122 vs 129 us at M 320): the 40-core west snake is now the x limit (its primary
waits 213 us on slots; the east primary 304 us on data, its helpers held by the west's landing credits). Tried, not
kept: FLAT_X_FWD_DEPTH=7, FLAT_EVEN_RECTS=1 (M 320 1059 / 1075). FLAT_ISO=1 (no gate/up weight reads) 943 at M 320:
the weight traffic (DRAM + its NoC contention with the snake) is what is left there. FLAT_X_NOC1=1: 1357.

Full matrix (watcher + NoC sanitizer: 28 accuracy + 28 determinism pass), vs before custom_mm: GLM 4x4 M 320 1093 ->
1055 (-3.5%), M 480 1498 -> 1376 (-8.2%), zipf -4.5%; GLM 8x4 hot -10.1%, DSV4.1-Flash hot -10.6%; worst +1.6%
(DSV4.1-Flash 5120 uniform), +0.7% GLM-5.3-Flash.

## Data movement ablation (FLAT_ISO bits: the transfer skipped, every count / semaphore kept)

Bits: 1 gate/up weight reads, 2 down weight reads, 4 x DRAM reads, 8 x helper -> primary landing, 16 x primary ->
snake head, 32 x snake forwarding, 64 h gate/up -> chain heads, 128 h along the chains, 256 y writes. All bits
together and the on-chip ones (504) run hang-free under the watcher + NoC sanitizer. GLM 4x4 uniform, us:

| removed | M 80 | M 320 | M 480 |
|---|---|---|---|
| nothing | 796.7 | 1054.0 | 1380.2 |
| gate/up weights (1) | 357.9 | 942.6 | 1334.4 |
| down weights (2) | 601.4 | 959.8 | 1345.1 |
| x DRAM (4) | 770.3 | 1000.4 | 1352.8 |
| x landing (8) | 793.6 | 1035.0 | 1362.3 |
| x head (16) | 796.5 | 1038.2 | 1361.1 |
| x snake (32) | 789.4 | 1024.6 | 1354.1 |
| h send (64) | 797.1 | 1055.3 | 1380.3 |
| h chain (128) | 791.2 | 1045.5 | 1351.7 |
| y (256) | 769.2 | 1005.7 | 1357.1 |
| all x (60) | 755.9 | 954.3 | 1342.6 |
| both weights (3) | 334.2 | 935.9 | 1328.1 |
| all h (192) | 789.9 | 1044.7 | 1353.0 |
| all reads (7) | 333.3 | 934.2 | 1325.7 |
| all on-chip (504) | 750.1 | 949.0 | 1337.6 |
| everything (511) | 287.3 | 893.2 | 1280.8 |

Only one movement left (511 minus its bit): gate/up weights 490.9 / 906.5 / 1293.6, x snake 317.1 / 914.4 / 1301.0,
h chain 295.0 / 901.3 / 1287.9, every other one within ~6 us of the floor. Alone almost nothing costs at M 320 (the
snake +21, gate/up weights +13): the 161 us over the floor there is the movements' interaction (gate/up + down weight
reads together, ~110, and the x path beside them). M 80 is the weight bytes (DRAM).

FLAT_DN_NOC_SWAP=1 (down weight reads on NOC1, the h chain / y on NOC0; each RISC still one NOC): M 80 / 320 / 480
857.5 / 1521.9 / 2014.6 - the down weight wait does not move (96.5 vs 97.4 us), the h chain on NOC0 (in NOC1 order)
stalls everything (gate/up h wait 818 us). With the chains ordered by NOC0 hops: 821.7 / 1084.3 / 1469.3, still worse
than 796.6 / 1055.9 / 1364.2. Not kept.

## Preload upper bounds (emulated: FLAT_PRE_W / FLAT_PRE_X, timing only)

Idea: the block's arena persists from moe_head to routed_experts_combine and sparse_dispatch_2d does not use it, so
something running during dispatch could fill the flat expert's rings. Emulation: FLAT_PRE_W=n - the first n (<= 2:
the ring) loads' gate/up blocks are in the ring at the start (the receiver publishes them at once, the reader starts
past them), and their down blocks are not read; FLAT_PRE_X=n - the first n x sub-blocks are in every gate/up ring
(the relays skip them entirely - not read, tilized, landed or sent - the forwarders count them arrived and forwarded,
the primaries' ring slots start past them). GLM 4x4 uniform, us (clean):

| | M 80 | M 160 | M 320 | M 480 |
|---|---|---|---|---|
| baseline | 798.8 | 883.3 | 1053.4 | 1375.2 |
| PRE_W 2 (the rings' 2 loads, ~42 MB) | 728.4 | 831.4 | 1008.2 | 1322.5 |
| PRE_X 2 (the first 4-row sub-block) | 791.3 | 896.0 | 1057.9 | 1365.7 |
| PRE_X 2 + PRE_W 2 | 710.2 | 831.8 | 994.7 | 1315.5 |

Both: -11.1 / -5.8 / -5.6 / -4.3%. x alone gains nothing: expert 0 then waits for its weights instead (x wait gone on
most cores, weight wait 33 -> 44 us; the cores that do get their weights early finish the preloaded sub-block in ~19
us and wait for sub-block 1, which still takes the pipeline's 35-50 us to reach the snake's tail). With the weights
there too it adds 1 - 2.5% on top of them. A first emulation published the preloaded weights through the grant /
land / publish loop (paced by the startup grant cap of 8 until x is in): ~36 us to get the first load to the compute
even with no reads; the receiver now publishes them at its start.
(CORRECTION: earlier "PRE_X + PRE_W" and two NoC combinations below were run through `env $e` under zsh, which does
not word-split - only the first variable was set. Re-run with `env ${=e}`: the table above.)

## K split (WIP): gate/up K over partner cores

Prior art: moe_fused_swiglu (main: K over KGROUPS grid rows, gate / up partials reduce-scattered per column on both
NOCs, distributed SwiGLU) and ws_expert (mstaletovic/ep4-glx WORKLOG, 2026-11-16/17: 10 x 2 groups, x only to the
partner, bf16 partials reduce-scattered down the column; fold + SwiGLU ~540 cyc a row, compute ceiling ~76%).
Bench (one core, cyc a 32-row tile of gate/up work, 384 tile matmuls; kernels in the session scratch): today 1 pair x
K 192 (custom_mm 2 x 2) 6173; K split 2 pairs x K 96 (custom_mm 1 x 4) 6164; + the fold of the partner's 2 partial
tiles (dest-reuse add) + re-init + packing 2 partials and 1 h tile 6378 (+3.3%, ~+27 us at M 320). x a core halves
(~33 -> ~16.5 MB a call at M 320), the partial exchange ~0.65 MB a core each way, one hop.

Step 1 (plan + weight layout, FLAT_KS=2; kernels refuse it yet): gate_up_k_split; GLM-5.3 4x4: 32 column groups of 2
pairs x 2 K parts = 64 cores, 4 groups / 8 cores a bank slot, 12 K-blocks a core (blocks of 8 K x 4 tiles), MT 4 in 4
one-row passes. Partners: horizontal neighbours over a rectangle's column pairs, vertical ones in an odd last column
(all 32 one hop apart), placed in a slot together (nearest-first + min-max on pair units). Core j of slot r: group
r * groups a slot + j / 2, K part j % 2. Host check: every core's blocks rebuild its Wg / Wu slice exactly, every (K
block, column) once; KS 1 unchanged (layout identical, GLM 4x4 accuracy / determinism pass).

Step 2 (kernels, FLAT_KS=2, off by default): a snake per K part (the primary sends super-blocks 0-2 of an x
sub-block to part 0's head, 3-5 to part 1's; per head its freed word, ring slots, XARR), 12 blocks an x sub-block a
core; the compute packs the partner's pair (2 bf16 tiles) to partial_out_cb and its own to partial_own_cb after
each one-row pass, the receiver (BRISC) writes the former into the partner's partial_in_cb ring (arrival semaphore
11, slot credits on 13), the compute folds own + partner (add_tiles into DST), SwiGLU, packs the row's h tile; h at
K-tile group x 2 + part. x blocks hold a group of passes' rows (x_row_tiles a multiple of the pass rows: the first
pass of the group waits for them, the last frees them). Every GLM 4x4 case passes accuracy / determinism under the
watcher (PCC unchanged: bf16 partials). Bugs found on the way: a static_assert in an if constexpr of a non-template
function (fires for KS 1 too); a two-row fold reading 4 tiles across the partial ring's end (the unpacker's tile
indices do not wrap): an LLK assert under the watcher (looked like a hang), wrong results without - folds take 2 rows
only from consecutive slots.

GLM 4x4 us, KS 1 vs KS 2 (x blocks of 4 rows, fold in row pairs): M 80 797 / 833, 160 889 / 916, 240 967 / 997, 320
1054 / 1084, 320 zipf 1209 / 1266, 480 1366 / 1461 - worse everywhere. M 320 KS 2: x wait 73 us (KS 1 117), weight
wait 21, the matmul at its ideal rate (821 us), the fold 159 us on MATH (~1.6 us a two-row fold), gate/up span 1017
(KS 1 ~997). Not the fold's reconfigs (-12 us without), not the activation (-11 us skipped), not the exchange's
latency (folding a pass later: no change). Variants on the way: x blocks of 1 row (the x split's default): 1203 us
(the relays move 4x the super-blocks: primaries 478 us issuing + 172 flushing, helpers 415 waiting credits); 2 rows
1100; 4 rows 1088; + folds in row pairs 1084.
Verdict: the K split buys back at most the x wait it removes (~45 us at M 320) and its fold costs more than that;
even a fold at the bench's cost (~25 us a call) would net ~4%, and that needs the own partial kept in DST (folding
before the commit deadlocks the partners, or costs ~6% on the matmul through 1 x 2 calls). Parked behind FLAT_KS=2.

## NoC placement experiments (after the ablation)

GLM 4x4 uniform, us (baseline 796.6 / 1055.9 / 1364.2 at M 80 / 320 / 480):
- FLAT_ISO=508 (only the two weight streams): 721.2 / 939.4 / 1326.8 - the pair alone is +46 over the floor at M 320;
  the rest (~115) is the x path beside the weights (x alone ~+20).
- FLAT_GU_RIF=2: M 320 1112.0 / M 480 1375.5 (more weight reads in flight slow x). FLAT_W_START=4 / 12: noise.
- FLAT_GU_W_NOC1=1 (gate/up weights on the receiver BRISC, NOC1): 1200.6 / 1576.5 / 1899.5 - the helpers' x DRAM reads
  (NOC1) collapse.
- FLAT_XH_SWAP=1 (helper x DRAM reads on NOC0, landing writes on NOC1): 804.0 / 1109.0 / 1457.6; + FLAT_GU_W_NOC1=1:
  (CORRECTED - the combination was mis-run, see Preload): 1116.3 / 1174.5 / 1453.0 at M 80 / 320 / 480. The helpers'
  x reads on NOC0 wait 507 us (165 on NOC1): x supply-limited (primaries wait 336-370 us for data). Not kept.
The x source (helper DRAM reads) and the x snake each lose to whatever weight stream shares their NOC; no placement
of the existing streams separates them.

## DRAM timeline (zz_hist.hpp: bytes landed a reader in 12 us bins, FLAT_ZZ_PROBES=1)

Per bin: gate/up weights by bank, down weights, x reads (helpers), y writes (bfp8 tiles, down_core_writer). Bytes a
call: gate/up 226.5 MB + down 113.2 MB (42.5 MB on every bank: even) + x 16 / 32 / 48 / 64 MB + y 10 / 18 / 27 / 35 MB
(M 80 / 160 / 240 / 320). (The status table's "w+x+y" counted y as bf16: it is bfp8 here, ~half.)

| M | reads end | last y | steady DRAM | gate/up MM / span | x wait | floor (bytes / 510) |
|---|---|---|---|---|---|---|
| 80 | ~750 us | ~800 | 482 GB/s reads (494 with y) | 744 / 751 | 353 | 717 |
| 160 | ~800 | ~898 | ~486 | 835 / 842 | 284 | 766 |
| 240 | ~886 | ~995 | ~459 | 922 / 930 | 170 | 813 |
| 320 | ~970 | ~1117 | ~420 (350-480) | 1036 / 1046 | 70 | 861 |

- M 80: DRAM saturated in steady state; the loss is the end: banks finish their gate/up reads 704-740 us (service, not
  bytes), the last expert's down weights land in a late burst, then its gate/up + down + y (~50 us).
- M 320: gate/up compute-bound (the math busy 1036 of its 1046 us; 66048 tiles a core = 885 us at 18.1 cycles a
  tile), weight ring full, DRAM idle ~15%. Loss: in-op math (~19 vs 18.1 cycles), x wait 70 (startup), weight wait
  32, down after the last h ~50.
- Every gate/up / down weight byte is read once and the rings run full: the DRAM side has nothing left to fix at
  M >= 240; at M 80-160 only the end-of-call drain (~50-80 us).
- `FLAT_DOWN_RING` 3 / 4 (experts in the down ring, default 2): M 80 817.9 / 795.4 (default 801.0), M 160 914.6 /
  903.8 (902.7). Not kept.

## Status (GLM-5.3, 16 experts a chip, uniform, at `789fcaa2888`)

Math peak 4096 FLOP / cycle / core (LoFi tile matmul in 16 cycles), DRAM 512 GB/s nominal; weights bfp4 340 MB a
call, x / y bf16 rows.

| M | us | math util (96) | math util (110) | DRAM weights | DRAM w+x+y |
|---|---|---|---|---|---|
| 80 | 823.8 | 22.7% | 19.8% | 80.5% | 88.2% |
| 160 | 928.7 | 40.2% | 35.1% | 71.4% | 85.0% |
| 240 | 1031.8 | 54.1% | 47.2% | 64.3% | 82.6% |
| 320 | 1095.7 | 67.7% | 59.1% | 60.6% | 83.4% |
| 480 | 1509.7 | 73.5% | 64.1% | 44.0% | 68.7% |
| 640 | 1980.2 | 74.5% | 65.0% | 33.5% | 58.7% |

M <= 320 runs at ~430-465 GB/s of DRAM, above that gate/up-math-bound. CORRECTION: the 465 GB/s "pure-read ceiling"
used earlier was wrong. Measured on this p150b (perf_microbenchmark/8_dram_adjacent_core_read, one reader a bank at
its optimal core, 53 / 107 MB, device-profiler kernel span): 508.5 / 510.4 GB/s, ~99.7% of 512. The op's ~465 GB/s
at M 80 is 9% under the real ceiling. M 480: ideal math
1292 + in-op slowdown ~60 + x wait 71 + weight wait 32 + down tail ~45 = 1510.

## Resolved: GLM 4x4 M 80 "determinism" failure (a test bug, not the op)

`test_flat_expert_determinism[glm53-4x4-2560-uniform]` failed after the other glm53-4x4 cases (and with
`FLAT_GU_RIF=1` alone). A per-row dump (a scratch test running 10240 first, then 2560 six times) showed every
differing row at or past its expert's token count, only on call 0, never a token row. Those padding rows of the
last row tile are written (y is bfp8 tiles in the standalone op), but computed from x rows the x reader never loads
(it skips rows past the count), i.e. from whatever the x ring held: earlier experts' rows (the same every call - the
diffs start at the running max of the earlier counts) or the previous program's (call 0 only). Rows stay independent
through the matmuls and bfp8's per-row shared exponents, so token rows are unaffected. The test compared whole row
tiles on the stale assumption "padding rows are zero" (the first commit's message says the writer skips them: that is
the row-major y path, not this one). Fix: the determinism test compares the token rows only. With it,
glm53-4x4 determinism (incl. M 80 / M 480) passes at defaults and with `FLAT_GU_RIF=1`.

## Next

- gate/up in-op math 19.4 -> 18.1 cycles a tile (~7% at large M)
- x startup ramp (~50 us at the snake tail)
- remove measurement switches before any PR

## Per-bank read token (tt-blaze DSA indexer / deepseek_v3_b1 DRAMStreamingMatmulCompressed, tt-metal #40100): assessed, not tried

The idea: the cores sharing a DRAM bank pass a semaphore token around a ring, and only the holder issues reads
(deepseek: a batch of 3 blocks, then it increments the next core's semaphore right after issuing, before its barrier;
blaze DSA: two anchors alternate key-batch starts so one's boundary gap falls inside the other's batch). What it
buys: an ordered, fair stream per bank, and with 1 reader a bank a pure sequential stream (~99.7% of 512 GB/s).

Measured first (baseline, FLAT_ZZ_PROBES, per-core sums of ZZ-GU-EW / ZZ-GU-EX over entries):

| M | per-core weight wait min / p50 / max | weight + x wait per core | gate/up span |
|---|---|---|---|
| 80 | 30 / 89 / 484 us | ~480 on every core | 720-755 |
| 320 | 25 / 40 / 121 | ~145-150 on every core | 970-1005 |

The weight-wait spread is not unfairness: the cores that wait long for weights wait that much less for x, and the
sum is the same on all 64 cores (the snake and the shared DRAM couple them; the sum is span - compute). At M 80 the
DRAM streams 482 GB/s of reads in steady state (94.5% of 510; see the correction below), at M 320 the gate/up math is the bound. A token only reorders the
same bytes inside a bank, so it can't raise either bound. It does add handoff gaps, and blocking for a landing-slot
grant while holding the token can deadlock (the holder's NCRISC also forwards the x snake). Not implemented.
Where an arbitration token could still matter: across streams (x helper reads / down weights vs gate/up weights on a
bank, e.g. the M 80 tail where the last expert's down weights land in a late burst). That is a priority question,
not intra-bank fairness.

CORRECTION (M 80 steady-state DRAM): "490-520 GB/s" was read off by eye from the 12 us bins, which include y writes.
Re-measured (zz_hist.py, bins 49-692 us): reads 482 GB/s mean (per-bin 411-532), reads + y writes 494. A single bin
can show more than the 510 ceiling because bytes are counted when the reader sees its read retire (not when DRAM serves
it) and each core's bins are aligned to the nearest 12 us; the mean over many bins is reliable (the totals match the
call's bytes: 365.9 MB). So the steady state has ~5.5% headroom (~36 us over 49-704 us), plus the end of the reads
(704-765 us at ~190 GB/s) and the first bin. The low read bins (411-455) are the ones with y write bursts (35-44 GB/s)
and down-weight bursts: they come from mixing streams, not from unfairness among the gate/up readers, so the token
assessment stands.

## The x start at M 320 (idea 3: faster first fill / one multicast at the start): measured, no gain to get

New startup probes (gate_up_compute: ZZ-T-X0 the first x block, ZZ-T-XL the first sub-block's last x block, us from
the kernel start; scratch tgrid.py). GLM-5.3 4x4 M 320, baseline:
- x reaches the snake heads at 12.4 us and walks the snakes at ~0.5 us a hop: X0 12.4 / 21.3 / 31.9 us (min / median /
  max; the tail cores of the 40-core snake last). A one-time multicast could take X0 to ~12 us everywhere: <= 9 us at
  the median, first block only.
- The first load is weight-bound, not x-bound: its first weight block lands at 7 us (RPUSH0 median), its last at 69
  (RPUSHL), ~230 GB/s of gate/up reads with DRAM half idle (RIF 1 a core, the 8-slot start cap, ~2.6 us a 9 KB read).
  Entry 0 spans ~100 us against ~55-60 for later entries.
- In the first ~60 us the down weights take 150-290 GB/s (both down-ring experts, ~14 MB) - needed only from ~70 us.

Experiments (perf medians, M 320; noise ~+-4 us):

| change | us |
|---|---|
| baseline | 1052.1-1054.6 |
| down reads held back (`FLAT_DN_D0` / `FLAT_DN_D1` us: 0/40, 0/60, 20/60, 35/70) | 1056.7, 1049.2, 1058.7, 1062.2 |
| first load's reads in flight (`FLAT_GU_RIF0` 2 / 3 / 4) | 1055.2, 1051.1, 1050.8 |
| RIF0 3 with the start cap 16 / off (`FLAT_W_START` 48) | 1053.2, 1051.8 |
| x preloaded (`FLAT_PRE_X=1`), alone / + RIF0 4 / + RIF0 4, cap off | 1055.9, 1051.3, 1053.0 |
| 2 x sub-blocks preloaded + RIF0 4, cap off | 1047.1 |

- Held-back down reads free the DRAM but the gate/up reads don't take it (123-233 GB/s, DRAM at 265-347): the readers,
  not the bank, set the start's pace.
- RIF0 4 + no cap: gate/up reads at 342 GB/s from 12 us, DRAM at ~510, the first load lands at 46 us (from 69), entry
  0 89 us (from 100) - and then x is the bound (entry 0 x wait 20 -> 34 us) and entry 1 slower (64 vs 55).
- With x preloaded on top (the upper bound of any x start fix, the multicast included): <= 6 us.
Why: at M 320 the call moves 438.7 MB (gate/up 226.5, down 113.2, x 64, y 35) = 860 us at 510 GB/s against a math
floor of 893 - both near-binding, so a faster start is paid back in DRAM contention later. Only fewer bytes in the
call's window (the preload during dispatch) moved it (weights preloaded: 1008). Multicast start not built. The
switches stay as measurements (FLAT_DN_D0 / FLAT_DN_D1, FLAT_GU_RIF0).

## custom_mm for the down matmul (on by default at LoFi; FLAT_DN_CMM=0 off)

The down matmul per core: h [rows, 64 K tiles] @ W_down [64, 6 columns]; h arrives k-tile-major ([K][row tiles]), so
the custom_mm unpack got an in0 k step (`in0_k_step`, a [32, 32] in0 tile only: tile-row r's k-tile k at r + k x step;
LLK `_llk_unpack_AB_custom_mm_`, `llk_unpack_AB_custom_mm`, `custom_mm_block` / `custom_mm_block_unpack`). One call a
weight block (kt = its K tiles, ct = 6, one DEST pass), instead of 64 matmul_block calls a row. Taken only when the
columns fit one pass (row-major y passes: unchanged).

| GLM-5.3 4x4 | off | on |
|---|---|---|
| M 80 | 798.4 | 797.1 |
| M 320 | 1058.8 | 1053.2 (-0.5%) |
| M 480 | 1382.4 | 1356.3 (-1.9%) |
| math floor (FLAT_ISO=511) M 320 / 480 | 894.4 / 1280.8 | 893.2 / 1276.3 |

PCC identical (0.99819 at M 320). The floor does not move: gate/up sets it (gate/up custom_mm off: floor 994.9 /
1412.8), down was just under it (~93% of gate/up's tile matmuls a core). The gain is the shorter down tail and the
down cores' share of the large-M call. Tests: test_flat_routed_expert_checks.py non-perf 56/56,
test_flat_routed_expert.py + _xh 25/25.

## More experts at once / wider per-core blocks / a deeper weight ring: measured, no

- custom_mm cycles a tile matmul (one core, bfp8 x bfp4, k 8, math thread): rt 2 x ct 2 (today's gate/up) 16.66, 1 x 2
  17.16, 1 x 4 16.60, 2 x 4 16.33, 1 x 8 16.33. Wider blocks a core (2 pairs: two experts side by side on half the cores
  each) buy <= 2% of the math.
- Down at M 320 (FLAT_ZZ_PROBES): span 1045.5, h wait 244, weight wait 72 -> ~70% busy; the tail after the last h ~19 us.
  With all data movement ablated: down span 920, h wait 119; the gate/up cores set the floor.
- `FLAT_GU_LOADS=3` (a 3-load gate/up weight ring, the pinned down ring with it; plan switch, reverted): the arena no
  longer fits 4-row-tile sub-blocks - the plan drops to 2 row tiles a sub-block, x ring 16: M 80 / 320 / 480 805.1 /
  1185.6 / 1617.9 against 797.0 / 1055.7 / 1356.3.
- Two experts side by side (the grid's gate/up cores in two groups of 32, 2 pairs a core): same DRAM bytes, same
  FLOPs, math <= 2% (above), x snake traffic a core halved (the snake's ablated cost at M 320 is 29 us, so ~15 us),
  the start no better (a group's first load is twice the bytes a core), an expert's weights a core doubled (the L1 the
  3-load ring shows the plan is short of), the 40 / 24-core rectangles uneven, the down cores regrouped or shared.
  Not built.

## The flat expert as the block runs it (single-chip proxy): FLAT_BLOCK_CFG=1

routed_experts_combine configures the flat expert with `down_fp32=True` (fp32 DEST, full sync) and
`x_ring_fill=False` (x ring 24 blocks, not 28: the combine's landing pool takes that L1), and its y goes row-major
to the combine's cores over L1 / NoC, not DRAM. The checks test's FLAT_BLOCK_CFG=1 runs the first two; FLAT_ISO=256
drops the y DRAM writes (the combine's NoC traffic is not modeled). PCC 0.99839 (fp32 down) against 0.99819.

| GLM-5.3 4x4 | standalone | block cfg | block cfg, no y DRAM | block cfg, down custom_mm off |
|---|---|---|---|---|
| M 80 | 798.1 | 792.5 | 765.9 | 795.9 |
| M 320 | 1054.3 | 1055.1 | 998.6 | 1058.6 |
| M 480 | 1376.0 | 1381.8 | 1366.8 | 1391.9 |

M 320, block cfg without y DRAM (probes): gate/up span 945, x wait 55 / weight wait 39 a core (entry 0: 23 / 33, the
others 2-4 / 0.4); entry 0 101 us, later entries 51-61; the first load lands at 69 us (RPUSHL median), the first x
block at 21 (X0); down span 994, h wait 177, last h at 975. DRAM reads 453 GB/s mean over the steady bins (404 MB of
reads in the call): still near the mixed-stream ceiling.

Start experiments here (M 320, block cfg, no y DRAM; base 999.1):

| change | us |
|---|---|
| RIF0 4 + start cap off / RIF0 4 / down held back 0, 60 / all three | 999.0 / 997.4 / 998.9 / 1001.1 |
| x preloaded 1 / 2 + RIF0 4, cap off | 999.4 / 993.1 |
| weights preloaded 1 load / 2 loads | 965.3 / 952.4 |
| weights 1 + x 1 / weights 2 + x 2 | 964.4 / 939.9 |

Same as standalone: a faster start is paid back later (the call's reads still run at ~89% of 510 in steady state);
only bytes taken out of the call's window move it (-34 / -47 us with 1 / 2 weight loads preloaded, -59 with x too).
The block's levers stay the dispatch-time preload and x written as bfp8 rows by the dispatch (-32 MB of reads).

## 64 GLM-5.3 experts a chip (a 1x4 stage, TEMP test cases glm53-1x4-{2560,10240,15360}: M 80 / 320 / 480)

Accuracy as at 16 (worst expert PCC 0.99817-0.99819). Bytes: weights 64 x 21.23 MB = 1358.9 MB; x bf16 rows 62.9 /
251.7 / 377.5 MB; y bfp8 33.4 / 133.7 / 200.5 MB. FLOPs 6 H I a row an expert: 386.5 / 1546.2 / 2319.3 GFLOP. Math
peak 96 cores x 4096 FLOP / cycle x 1.35 GHz = 530.8 TFLOP/s.

| M | standalone us | DRAM GB/s (% 512) | math % | block cfg, no y DRAM us | DRAM GB/s (%) | math % | math floor (ISO 511) | DRAM floor (/510, std / no y) |
|---|---|---|---|---|---|---|---|---|
| 80 | 3066.4 | 474.6 (92.7) | 23.7 | 2941.8 | 483.3 (94.4) | 24.8 | 1039.3 | 2853 / 2788 |
| 320 | 3883.3 | 449.2 (87.7) | 75.0 | 3777.5 | 426.4 (83.3) | 77.1 | 3390.1 | 3420 / 3158 |
| 480 | 5082.6 | 381.1 (74.4) | 86.0 | 5067.0 | 342.7 (66.9) | 86.2 | 4949.4 | 3798 / 3405 |

The same at 16 experts a chip (standalone): M 80 797 us, 459 GB/s (89.7%), math 22.8%; M 320 1054, 416 GB/s (81.3%),
69.1%; M 480 ~1366, 354 GB/s (69.2%), 80.0%. More experts a chip amortize the call's start and tail (~70-100 us).
Against the larger floor: M 80 1.075x (block 1.055x), M 320 1.135x (1.114x - the ridge: DRAM 3420 vs math 3390), M 480
1.027x (1.024x).

The math floor itself (M 320, ISO 511 probes): gate/up matmul time (ZZ-GU-MM) 3406 us for 260736 tile matmuls a core
= 17.64 cycles a tile, against 16.66 in the one-core custom_mm bench and 16 ideal (FLOP ideal 2913 us). At large M and
many experts that in-op matmul rate is what is left (-6% to the bench's rate).

## The in-op gate/up matmul rate (16 experts, M 320): where 17.6-20 cycles a tile go

ZZ-GU-MM (MATH, DEST acquire to commit, the unpack-side x / weight waits included) over ZZ-GU-MMTILES:

| run | MM us | cycles a tile | x + weight waits (UNPACK) | without them |
|---|---|---|---|---|
| floor (FLAT_ISO=511) | 870.1 | 17.78 | 28.8 + 9.4 us | ~17.0 |
| real | 976.5 | 19.96 | 103.8 + 41.2 us | ~17.0 |

custom_mm one-core bench, steady state (two rep counts differenced - single-run zones carry a start offset), rt 2 x
ct 2: k 8 a call 16.44, k 24 16.15, k 192 16.01 cycles a tile. So of the op's ~17.0: ~0.4 is the short calls (8 K a
call), ~0.56 the op's per-block unpack-side work (x / weight CB waits and pops, offsets); the rest of the 19.96 is
data arriving (waits: mostly entry 0's start, then 2-4 us an entry).

Measured, then removed (switches not kept):
- FLAT_GU_KG=G (timing only, wrong results): one call a G blocks. Floor gate/up span 889.7 -> 840.2 / 831.7 / 827.5
  (G 3 / 6 / 24). Real: M 320 1055.6 / 1049.2 (3) / 1051.3 (6) / 1053.4 (2); block cfg no y 992.4 / 994.4 (3); M 480
  1375.7 / 1363.4 (3) / 1334.9 (6) / 1364.6 (2) - M 480 varies +-10 us run to run (1356-1376 today).
- FLAT_GU_WG=G (correct results): x waited for / freed G blocks at a time, a call a block. Floor 889.7 -> 873.4 (3)
  / 839.8 (24). Real: M 80 797.0 / 794.0 (3) / 795.9 (6); M 320 1054.0 / 1052.9 / 1050.8, 1060.7 (24); block cfg no y
  998.7 / 990.3 (3); M 480 1356.5 / 1361.5 / 1346.7 (6) / 1348.9 (24).
The floor gains (to -7%) do not reach the real runs: M 80 / 320 are bound by the DRAM (the ridge), and at M 480 only
6-block calls show a gain (~-1.5 .. -3%, at the noise's edge) - which would need x blocks of 48 K tiles (super-blocks
of 48, the relays' and the snake's block size with them). Not pursued.

## Pseudo combine on one chip (FLAT_PSEUDO_PORTS=P, with FLAT_BLOCK_CFG=1)

The standalone op built in the fused op's hand-off mode (with_combine_overlap(cfg, plan, y_l1 = true)): the 32 down
cores' y writers hand every token row (row-major bf16, each writer its 6 columns = 384 B, the column-0 writer the
32-byte trailer) into an injection-ring slot of one of P pseudo ports (kernels/zz_pseudo_port.cpp) on free cores,
row % P (no row table). A port grants slots to every writer (cumulative grant words in the writers' L1: the last
16 KB of the arena, which the plan grows by that under the switch), takes row n once all 32 writers' landed counters
cover it, "sends" it (a NoC write of the slot into its own L1 - the hop to the link's Ethernet core; no fabric), grants
again in batches (FLAT_PSEUDO_BATCH, 4), S slots (FLAT_PSEUDO_SLOTS, 32). Gate: semaphore 0 on port 0 (the writers
count in after zeroing their words); end: every writer reported every local expert (the collector counts on port 0).

GLM-5.3 4x4, us (block cfg: fp32 down, no x ring fill):

| M | y dropped (ISO 256) | pseudo combine, 8 ports | row-major y to DRAM | bfp8 tile y to DRAM |
|---|---|---|---|---|
| 80 | 767.8 | 775.5 | 818.6 | 792.5 |
| 160 | 835.1 | 856.1 | 932.7 | - |
| 320 | 994.4 | 1094.9 | 1125.4 | 1055.1 |
| 480 | 1356.5 | 1471.6 | 1441.9 | 1381.8 |

Ports 4 / 8 (M 320: 1632.7 / 1616.4 before the end fix below), slots 64, grant batch 16: no change - the ports are not
the bound. M 320 probes, y dropped -> pseudo: down span 996 -> 1058, its h wait 178 -> 152, weight wait 72 -> 95 (the
NCRISC hands rows off between its weight reads), down busy ~746 -> ~811; gate/up span 947 -> 969, last h 976 -> 1037.
The hand-off's cost sits on the down cores: the row-major pack-untilize, no custom_mm there (below), the per-row
hand-off on the weight-reading NCRISC.
(A first version ended each port with 2000 more loop passes over 32 counters: ~500 us of tail - M 320 1616 us; now a
2 us timed settle.) Not modeled: the fabric, the accumulators (1/16 of the rows stay on chip), the real row table.

Found on the way - fixed: down custom_mm (a422d59e9ce) hung with row-major y (pack_untilize_dest after custom_mm's
DEST output; fp32 DEST, GLM-5.3 4x4 2560) - the fused op's configuration; no single-chip test runs row-major y. custom_mm
is now taken only with tile y. FLAT_BLOCK_CFG=1 FLAT_YRM=1 (the checks test: row-major y too): accuracy 6/6 GLM 4x4
(PCC 0.99839-0.99841), M 80 819.4 us.

## The hand-off's cost at 64 experts a chip, and its trailers spread over the writers

Pseudo combine (8 ports, block cfg) against y dropped (ISO 256), 64 GLM-5.3 experts a chip (1x4, TEMP cases):
M 80 2948.0 / 2939.2, M 320 4081.9 / 3777.0 (+8.1%), M 480 5437.5 / 5037.3 (+7.9%) - the same ~8% as at 16 experts:
it scales with the rows, not a tail.

Its parts (16 experts, M 320, us; noise ~+-5): tile y, no writes 1003.0; row-major y packed, no writes (ISO 256 now
also drops the row-major writes) 1030.1 - the down cores' pack-untilize and no custom_mm there, down busy ~746 ->
~812; the hand-off's protocol without its data (ISO 512) 1041.3; with the data 1093.9-1097.3. Of the data: half-size
rows (emulated) 1093.9, one write a writer a unit (writer-major slots, emulated) 1085.4, the ports sending nothing
1091.5, the down NoCs swapped 1110.7 - not the bytes, the packets, the ports or the route. Trailers not written (ISO
4096): 1048.3. The column-0 writer wrote every row's 32-byte trailer (staged, plus a write a row), the hand-off's
slowest writer - and a port takes a row only once every writer has landed it.

Fix: hand-off arg 4 (kArgTrailerWriters, unused before) W > 0: writer w writes the trailers of rows r with r % W == w
(every writer reads the row table page already); 0 keeps the column-0 writer (the real combine passes 0 - setting it
there is the change to make). The pseudo combine passes W (FLAT_PSEUDO_TRAILERS=0: the old way):

| | column-0 writer | spread | y dropped |
|---|---|---|---|
| 16 experts, M 80 / 320 / 480 | 774.4 / 1111.2 / 1467.7 | 778.9 / 1064.1 / 1449.9 | 767.8 / 994.4 / 1356.5 |
| 64 experts, M 80 / 320 / 480 | 2946.6 / 4207.3 / 5575.9 | 2956.0 / 3976.1 / 5417.3 | 2939.2 / 3777.0 / 5037.3 |

(The column-0 runs at 64 experts vary: M 320 4081.9 and 4207.3 in two sessions.) Left after it: 16 experts M 320 +70
us (+27 the row-major down compute, ~+11 the protocol, the rest the data), 64 experts M 320 +199 (+5.3%), M 480 +380
(+7.5%). custom_mm with row-major y still hangs with pack_untilize_dest_init ahead of the custom_mm init too - not
solved; down stays on matmul_block with row-major y.

## Pull grants (FLAT_PSEUDO_PULL=1): slower than the ports' pushed grants

The port publishes its grant count (slots + rows taken, after its sends' barrier) in a word after its landed counters
and pushes only the first S grants; a writer out of grants for port d reads that word (4 B NoC read into a 64-byte
aligned scratch word: a NoC read keeps the source's offset - into the grant word at words + 4 d it landed elsewhere
and hung). us, 8 ports, block cfg:

| | push (32 atomics a batch) | pull, read + barrier | pull, one read in flight on its own id |
|---|---|---|---|
| 16 experts M 320 | 1066.1 | 1145.1 | 1089.3 |
| 16 experts M 480 | 1452.2 | 1529.4 | 1544.0 |
| 64 experts M 320 | 3974.9 | 4489.5 | 4157.3 |

(grant batch 1 with pull: no change.) A pull is a round trip found out only once the writer is stuck, its read
request queued behind the weight reads in the NIU's issue order (the barrier version waits for the weights' reads
too); pushed grants arrive before they are needed. Kept as a measurement switch.

ttsim's NoC model (ttsim-private src/noc_perf.h, Blackhole) on the hand-off: a request costs its NIU a 12-cycle issue
slot (all command buffers of a NoC), a packet is ceil(bytes / 64) + 1 flits (header separate), 1 flit a cycle a link /
ejection, ~9 cycles a hop, ack / atomic / 4-byte read round trips ~290-300 cycles at R = 29 hops; no L1 bank or
unpacker contention modeled on Blackhole, the NoCs independent. Our hand-off in it: the busiest port's ejection ~11% of
a 1 ms call, a writer's NIU issue ~4.5%, the trailer writer's ~9% (its 5120 extra writes: ~61k issue cycles, ~45 us) -
no NoC resource near saturation. Consistent with the measurements: half the bytes / 32x fewer packets / no sends at the
ports change nothing, the trailers moved off one writer -46 us (the model's 45 us of that writer's issue); what is left
is the RISC-V issue work and the latency chain (ack -> landed -> grant), which the model does not cost (RISC-V) or
costs only as latency.

## Tile hand-off (FLAT_PSEUDO_PORTS=8 FLAT_PSEUDO_TILES=1): the hand-off nearly free

The down cores keep tile y (bfp8 tiles, custom_mm, no untilize; the BRISC writes y). Instead of DRAM, each down core
writes its 6 tiles of a row tile (6.5 KB, one write) into a row-tile slot (the row tile's 192 tiles in column order,
204 KB) of port row_tile % P, at its column offset, and adds 1 to that port's landed counter per row tile once its
writes are flushed. The port (kernels/zz_pseudo_tile_port.cpp) grants row-tile slots (FLAT_PSEUDO_SLOTS, 4 a port),
takes a row tile once every writer has landed it, spends FLAT_PSEUDO_WORK cycles on it (its untilize and rows' sends,
not done here) and grants the slot again; the writers end by counting in on port 0.

| us, block cfg | y dropped | row hand-off (8 ports) | tile hand-off | + 30000 cycles a row tile | bfp8 tiles to DRAM |
|---|---|---|---|---|---|
| 16 experts M 320 | 997.6 | 1064.9 | 1006.2 | 1030.0 | 1055.7 |
| 16 experts M 480 | 1354.0 | 1450.3 | 1379.0 | 1399.8 | 1373.9 |
| 64 experts M 320 | 3760.2 | 3981.9 | 3782.5 | 3806.0 | 3909.8 |
| 64 experts M 480 | 5038.1 | 5433.4 | 5068.0 | 5100.7 | 5088.1 |

(M 80: 776.2.) The tile hand-off costs 0.6-1.8% over no y at all - cheaper than writing y to DRAM - and with ~22 us of
port work a row tile 1.2-3.4% (the last row tiles' work after the expert ends, 4 slots a port). What moved: no
pack-untilize on the down cores (custom_mm stays), one write and one landed count a writer a row tile instead of a row,
no per-row grant checks or trailers on the down NCRISC (the BRISC writes, as for DRAM y).

bf16-sized tiles (FLAT_PSEUDO_TBYTES=2048, timing only: 6 x 2048 B a writer a row tile, 393 KB row-tile slots, 3 a
port), us: 16 experts M 320 1016.8 (bfp8, 3 slots: 1009.8; + 30000 cycles a row tile 1033.9), M 480 1377.4 (1367.9;
1408.0); 64 experts M 320 3797.5 (3795.2; 3821.5), M 480 5126.4 (5068.6; 5125.6). bf16 tiles cost 0-1.1% over
bfp8 and 1.0-1.9% over no y: the hand-off can keep the fused op's bf16 precision.

### Different ports send different tokens: the tile hand-off needs forwarding

The routing planner (moe_head routing_planner.hpp ~760) orders an expert's rows by (token, source chip): neighbouring
rows have different home chips, and a row's port is its home's first hop and a link rotated by its accumulator - a
row tile's 32 rows go to nearly every port. With the tile hand-off the receiving port must untilize and forward the
rows that are other ports'. Emulated (FLAT_PSEUDO_FWD: after a row tile's work, n row-sized (12 KB) writes into the
other ports' scratch, round robin, then the grant; timing only), bf16 tiles, 3 slots, 8 ports, us:

| | no forwarding | 28 of 32 rows (today's order) | NOC1 ports, 28 | NOC1, 8 of 32 | NOC1, 4 of 32 | row hand-off |
|---|---|---|---|---|---|---|
| 16 experts M 80 | 777.7 | 793.9 | - | - | - | 778.9 |
| 16 experts M 320 | 1016.1 (NOC1 1006.8) | 1125.7 | 1095.9 | 1012.5 | 1014.9 | 1064.9 |
| 16 experts M 480 | 1374.0 | 1481.8 | - | 1372.2 | 1370.9 | 1450.3 |
| 64 experts M 320 | 3800.3 (NOC1 3780.7) | 4149.8 | 4004.2 | 3761.4 | 3768.9 | 3981.9 |
| 64 experts M 480 | 5098.5 | 5661.5 | - | 5131.3 | 5134.8 | 5433.4 |

Forwarding 7/8 of the rows (~55 MB port to port at M 320, across the gate/up rectangle between the ports' two sides
of the grid) costs more than the tile hand-off saves; a quarter or less is free. So the tile hand-off needs the
planner to order an expert's rows by destination (port, then token): every row tile then has one port but the ones
at a destination's run boundary (at M 320 ~40 rows a port and expert: ~1/4 of the rows forwarded; fewer at larger M,
more at small M). Nothing downstream depends on the row order: the accumulators' snapped int sums are order-free, x is
gathered by the token index, the flat expert computes rows in any order.

## The row hand-off from the down BRISC (FLAT_Y_BRISC=1): much worse - it must not share the h chain's NoC

FLAT_Y_BRISC=1 moves the row-major y writer (RowMajorYWriter, its hand-off and the combine reports) from the
weight-reading NCRISC (NOC0) to down_core_writer.cpp on the BRISC (NOC1, the h chain's RISC); accuracy as before
(FLAT_BLOCK_CFG=1 FLAT_YRM=1, 6/6, PCC 0.99839-0.99841). us, 8 pseudo ports, block cfg:

| | NCRISC | BRISC |
|---|---|---|
| 16 experts M 80 / 320 / 480 | 774.0 / 1068.6 / 1455.5 | 790.8 / 1563.7 / 2363.3 |
| 64 experts M 320 / 480 | 3973.0 / 5415.4 | 6645.9 / 9629.6 |
| row-major y to DRAM, M 320 | 1129.8 | 1130.6 |
| M 320, down NoCs swapped (FLAT_DN_NOC_SWAP) | 1062.3 | 1600.2 |
| M 320, BRISC, 64 slots a port / + grant batch 16 | - | 1537.3 / 1591.1 |

M 320 probes, BRISC hand-off: gate/up h wait 943 us (its next h buffer), down h wait 698, down weight wait 95 as with
the NCRISC: the h chain stalls. Not the BRISC's time (DRAM y from it costs nothing extra), not the grants (64 slots: no
change). What holds in every run: the hand-off is cheap only on the NoC the h chain does not use (NCRISC: hand-off NOC0,
h NOC1; swapped: NOC1 / NOC0), and stalls the chain when it shares it (BRISC: both NOC1, swapped both NOC0) - the ports
(the grid's free cores) sit in the down cores' columns, along the chains. In dedicated NoC mode a RISC has one NoC, so
the hand-off stays with the RISC that does not drive the h chain; a BRISC hand-off would need it to issue on the other
NoC (dynamic NoC mode). Kept as a measurement switch.

Why the BRISC hand-off is slow (16 experts M 320, 8 pseudo ports, us): full 1527.3; the protocol alone, no row data
and no trailers (ISO 512) 1076.6 (the NCRISC hand-off: 1067.1); the rows without the trailers (ISO 4096) 1267.9;
the hand-off writes on the BRISC's second write command buffer (FLAT_Y_CMDBUF=1, write_reg_cmd_buf) 1571.2. So the
grants, landed counts and reports on the BRISC cost nothing; its hand-off DATA writes stall it, more the more packets
(the 32-byte trailers +260 us), and a separate command buffer does not help. In ttsim's NoC model terms: incast - the
32 writers send a row tile's rows together, every port gets 32 packets a row in step (ejection 1 flit / cycle; ~11%
on average, bursts far above), the backlog reaches the senders' NIUs (4 packets a VC, requests accepted in issue order
across the command buffers) - and the BRISC's h-chain writes wait behind its stuck hand-off writes: the down chain
stalls. From the NCRISC the same backlog delays only the down weight reads (deeply buffered).
(2026-11-27: the host now shows both p150b boards; auto-discovery falls back to a 1x1 mesh and the device open fails
on chip 0 - the runs use TT_VISIBLE_DEVICES=0.)

Staggered writers (FLAT_Y_STAGGER=1, pseudo ports: writer w issues a unit's rows destination by destination from
destination w % P on, each destination's rows in row order - the writers spread over the ports at any moment), us, 8
ports: NCRISC 16 experts M 320 1095.7 (not staggered 1067.9), M 480 1450.3 (1462.4), 64 experts M 320 4097.0 (3962.0);
BRISC 1655.4 / 2476.3 / 7126.8. (A first version scanning the unit 8 times with a division a row: NCRISC 1645.7 - RISC-V
time, not NoC.) No gain: the incast explanation above does not hold. What remains: the BRISC hand-off's data writes
and the h chain share the BRISC's NoC (both NOC1, or both NOC0 swapped), the NCRISC's do not - NIU issue order or the
down columns' links, which dedicated NoC mode cannot separate (a RISC has one NoC).

Dynamic NoC mode (FLAT_Y_NOC0=1 with FLAT_Y_BRISC=1: both down DM kernels DM_DYNAMIC_NOC - every DM kernel of a core
must agree; the BRISC's y writes on NOC0, its h chain on NOC1; the weight reader's direct ncrisc_noc_reads_flushed loop
skipped in dynamic mode, its read barrier stays). Works: accuracy 6/6 GLM 4x4 (FLAT_YRM, PCC 0.99839-0.99841), DRAM
row-major y M 320 1139.8 us. The hand-off from the BRISC on NOC0 (us, 8 pseudo ports): 16 experts M 320 1915.5 /
M 480 2771.8, 64 experts M 320 7549.7 / M 480 11193.9 (NCRISC: 1069.5 / 1455.5 / 3977.2 / 5427.2) - worse than on NOC1:
not the h chain's links either.
BRISC hand-off (NOC1) by port count, M 320: 2 ports 1399.1, 4 1474.6, 8 1527-1564 (NCRISC: 2 ports 1347.0, 8 ~1068);
ports not reading their slots (FLAT_PSEUDO_SEND=0) 1583.1. The BRISC's cost grows with the destinations it serves:
per unit and destination work on the BRISC (the landed atomics, the per-destination state), delaying its
latency-critical h-chain loop - not NoC bandwidth, not port capacity. The hand-off stays on the NCRISC.

## NoC microbenchmarks: small writes, many senders (zz_noc_bench/, generic_op, MEASUREMENT ONLY)

noc_bench.py SENDERS RECEIVERS SIZE N [--risc 0|1] [--noc 0|1] [--mode 0|1|2] [--pairs] [--flip] [--vrecv]: senders
(logical cores from (0,0) row-major) write N packets of SIZE bytes into the receivers' L1 (receiver i % R), then a
write barrier; zone NOC-W, the slowest sender's cycles a write. One p150b, TT_VISIBLE_DEVICES=0.

One sender, one receiver (cycles a write): <= 1 KB 43.2 with noc_async_write_one_packet, 25.2 stateful (set_state once,
with_state a write) - the same for 32 B and 1 KB: the RISC's issue, not bytes; 4 KB 68.4, 12 KB 205 (~60 B / cycle,
a link). A 384 B write: 8.9 B / cycle (15.2 stateful) against ~60 for large writes. (A loop with a division and an
arg load a write: 57.7.) The NoC estimator's measured Blackhole table agrees (all-to-all, 4 receivers, 256 writes:
24.5 cycles a write from 64 to 256 B, 29 at 512, 37 at 1 KB).

32 senders (rows 0-2) to 8 receivers, 384 B (cycles a write, total B / cycle):

| receivers | NOC0 | NOC1 |
|---|---|---|
| a row (bottom right), BRISC | 70.5 (174) | 202.2 (61) |
| a row, NCRISC | 70.0 (176) | 202.9 (61) |
| a row, mirrored placement | 75.9 (162, NCRISC) | 200.1 (61, BRISC) |
| a column (last column) | 216.7 (57) | 39.1 (314) |
| 32 disjoint pairs | 56.8 (216) | 64.4 (191) |
| a row, 4 KB writes | 664.6 (197) | 1786.3 (73) |

The RISC does not matter, the NoC and where the receivers sit do: NOC0 routes X then Y (paths into a column of
receivers merge onto that column's links), NOC1 Y then X (into a row of receivers: onto the row's links) - merged
traffic gets ~one link (~60 B / cycle) whatever the packet size, spread traffic several times that. The per-unit
barrier + landed atomics of the hand-off add ~nothing (70.2 / 217.3). For the hand-off: the down cores and the ports
(the grid's free cores) are fixed by the plan, and which NoC a writer uses to reach a port decides whether the rows
merge onto shared links - per (writer, port) pair. Small writes themselves cost ~25-45 cycles of the sender's RISC
each: fewer, larger writes (or the stateful calls) are the only per-sender lever.

## NoC event traces (TT_METAL_DEVICE_PROFILER_NOC_EVENTS): the hand-off's cost is its issue loop, not the NoC

Captured with TT_METAL_DEVICE_PROFILER_NOC_EVENTS=1 (+ _RPT_PATH): noc_trace_dev0_ID*.json, one event a NoC call
(src / dst NoC coordinates, noc, bytes, issue timestamp, vc). Analyzed with zz_noc_bench/noc_links.py (dimension-order
routes on the 17 x 12 torus - NOC_0 +X then +Y, NOC_1 -Y then -X; flits a directed link, whole span and 10 us bins),
h_gaps.py (the down BRISCs' h-chain pieces and what is issued between them), y_spacing.py (the small hand-off writes'
issue spacing). Limits: a RISC records at most 2904 events (a compile-time profiler buffer) - the analyses keep the
window every RISC still records (~238 us of a M 320 call); tracing adds ~55 cycles a NoC call (the microbenchmark's
384 B write: 43.4 untraced, 98.6 traced) and stretches the call.

- Validation (microbenchmark, 32 senders -> a row of 8 receivers, NOC1): the receivers' row's westbound links at 0.65
  flits / cycle over the whole span, ejection 0.13 a receiver - the funnel found by timing.
- Pseudo hand-off, M 80: NOC1 links <= 0.18 flits / cycle (NCRISC and BRISC hand-off alike; the hand-off adds 16 MB).
- M 320, complete window: no NOC1 link saturated in any 10 us bin (peaks 0.75 NCRISC / 0.66 BRISC); the BRISC version
  moves less (60.6 vs 75.4 MB) - its h chain is slower without the links being the bound. Down BRISCs: h bytes 63.4 ->
  43.7 MB, h-piece gap p90 572 -> 7541 cycles, 283 gaps holding >= 20 hand-off writes (median 7907 cycles): while the
  BRISC issues a hand-off unit, the h chain (3 pieces in flight, ~145 cycles each on the wire) stops.
- The small hand-off writes are issued ~144 cycles apart (traced; ~90 untraced) on either RISC, against 43 for the
  microbenchmark's bare write: the per-row work (three divisions - row % ports, rows_issued % slots, row % trailer
  writers - the grant check, the NoC address) is the cost. On the NCRISC that is ~0.5 ms of NCRISC time a 1 ms call,
  mostly hidden behind the weight reads.

Fix (kept, y_row_major.hpp issue_handoff_unit): no division a row - the pseudo destination and the trailer owner as
counters from one division a unit, each destination's ring slot as a wrapping offset, its NoC address base computed
once (State::dest_noc, slot_off, slot_end; the slots restart every call as rows_issued % slots did). Traced spacing
144 -> 125 (~90 -> ~70 untraced). us, 8 pseudo ports, block cfg:

| | NCRISC before / lean | BRISC before / lean |
|---|---|---|
| 16 experts M 80 | 774.0 / 776.0 | 790.8 / 786.3 |
| 16 experts M 320 | ~1068 / 1042.6 | 1563.7 / 1222.9 |
| 16 experts M 480 | ~1455 / 1453.7 | 2363.3 / 1694.2 |
| 64 experts M 320 | ~3970 / 3894.2 | 6645.9 / 4432.4 |
| 64 experts M 480 | 5415.4 / 5415.0 | 9629.6 / 6335.7 |

The hand-off stays on the NCRISC; the BRISC would need its h chain unblocked during a unit (units of a few rows).

## Single-core: why custom_mm beats matmul_block (zz_mm_bench/, MEASUREMENT ONLY)

mm_bench.py rt,ct,k: one core, bfp8 in0 x bfp4 in1, LoFi, fp32 DEST half sync; modes matmul_block_k (the K loop in one
call), custom_mm (full [32, 32] in0), matmul_block a K step; PCC 1.00000 everywhere. Steady state: zone MM-B (4R
blocks) minus MM-A (R blocks), cycles a tile matmul (the slowest TRISC; the three move together):

| rt x ct x k | matmul_block_k | matmul_block / k | custom_mm |
|---|---|---|---|
| 2x2x1 | 20.4 | 20.4 | 30.1 |
| 2x2x8 | 18.3 | 18.3 | 16.5 |
| 2x2x32 | 18.6 | 18.6 | 16.3 |
| 2x2x128 | 18.7 | 18.7 | 16.2 |
| 1x1x8 | 25.6 | 33.2 | 18.4 |
| 1x2x8 | 18.2 | 18.2 | 16.8 |
| 1x4x8 | 17.6 | 17.6 | 16.4 |
| 1x8x8 | 17.4 | 17.4 | 16.3 |
| 4x2x8 | 17.6 | 17.6 | 16.4 |
| 2x4x8 | 17.6 | 17.6 | 16.4 |

The MVMULs are the same (16 a tile at LoFi). matmul_block pays a cost every tile / K step that a longer K does not
amortize (2x2: 18.3 -> 18.7 from K 8 to 128), only a larger block (more output tiles a K step: 1x1 25.6, 1x2 18.2,
1x4 / 2x2 / 2x4 17.6, 1x8 17.4); matmul_block_k and per-K-step matmul_block are the same from 2 output tiles on.
custom_mm has ~no cost a tile (-> 16.0 at long K) but a fixed one a call (2x2x1: 30.1, above matmul_block's 20.4) -
it wins once a call has ~8+ K steps.

How tt-llk measures it (tests/sources/math_matmul_test.cpp, python_tests/perf_math_matmul.py): the LLK calls
directly (_llk_unpack_AB_matmul_ a K step, _llk_math_matmul_), START_PERF_MEASURE("TILE_LOOP") after a PROFILER_SYNC
past the inits, LOOP_FACTOR repeats, run types L1_TO_L1 and UNPACK / MATH / PACK_ISOLATE (the other threads mocked),
and a MATMUL_ROW_MOP variant (_llk_math_matmul_(dst, ct, rt, kt): K inside one math call). The bench above used the
compute API with matmul_block_init / matmul_block_k at their default row_mop = false. Mode 3 (matmul_block_k<true>,
init<true>; Blackhole, one reuse row: rt or ct 1), cycles a tile:

| rt x ct x k | matmul_block_k | matmul_block_k row_mop | custom_mm |
|---|---|---|---|
| 1x2x8 | 18.2 | 17.2 | 16.8 |
| 1x4x8 | 17.6 | 16.4 | 16.4 |
| 1x8x8 | 17.4 | 16.3 | 16.3 |
| 1x2x32 | 17.7 | 17.5 | 16.2 |
| 2x2x8 | 18.3 | 18.5 (no single reuse row) | 16.5 |

With a single row and 4+ output tiles the row MOP matches custom_mm; the gate/up block (2 rows x 2 tiles: one
gate/up pair a core) has no row-MOP form - custom_mm is its only fast path.

## The down matmul's row MOP where custom_mm is not taken (default; FLAT_DN_ROWMOP=0 off)

matmul_block_k got an in0_k_stride (default 1; its unpack loop steps in0 by it) so the K-major h can feed the
Blackhole row MOP (matmul_block_k<row_mop>: one reuse row, a weight block's K steps in one call, the DEST offset set
once). down_compute.cpp takes it where custom_mm is not (row-major y - the fused op's - or not LoFi); with tile y and
LoFi custom_mm stays. Pseudo combine (8 ports, block cfg), us, off / on: 16 experts M 80 775.0 / 774.3, M 320 1039.2 /
1029.8, M 480 1449.3 / 1386.7 (-4.3%); 64 experts M 320 3862.0 / 3854.5, M 480 5414.4 / 5244.3 (-3.1%); row-major y
to DRAM M 320 1126.6 / 1120.1. Tests: checks non-perf 62/62, test_flat_routed_expert + _xh 25/25, every model's
accuracy with FLAT_BLOCK_CFG=1 FLAT_YRM=1 31/31.

## x reads in isolation, and under DRAM hogs (zz_noc_bench/x_read_bench.py, MEASUREMENT ONLY)

One program on one p150b: the x relays' DRAM read pattern copied from x_injector_reader.cpp - x [5120, 6144] bf16 row
major, DRAM interleaved (a row a page; M 320's x, 63 MB), per sub-block of 4 row tiles and per super-block j (2 KB of a
row) the reader taking it (alternating over the readers), per row tile a chunk of 32 rows, one 2 KB read a row through a
shuffled row index (the gather: rows from anywhere in DRAM), a barrier every 2 chunks. Readers: the 2 helpers (1,5)
(7,4) (today's x readers), or the helpers and the primaries (1,4) (7,3); BRISC on NOC1 (today's) or NOC0. Issue:
TensorAccessor::get_noc_addr + noc_async_read (today's) or per-bank NoC bases + noc_async_read_one_packet ("fast",
address-checked). Hogs: 1 or 2 cores a DRAM bank (the bank's optimal NOC0 worker, then a free neighbour), each reading
only its bank's pages, 16 KB reads, 8 in flight, 2000 reads, NOC0 (the weight reads' NoC).

| readers | x NoC | hogs a bank | x span (us) | x GB/s (a reader) | hogs |
|---|---|---|---|---|---|
| 2 helpers | NOC1 | - | 581.7 (fast 594.0) | 108.2 (54.1) | - |
| 2 helpers | NOC0 | - | 579.5 (fast 591.4) | 108.6 (54.3) | - |
| 2 helpers, contiguous rows | NOC1 | - | 580.7 | 108.3 (54.2) | - |
| 4 (+ primaries) | NOC1 | - | 419.8 (fast 417.6) | 149.9 (37.5) | - |
| 4 | NOC0 | - | 394.6 (fast 392.6) | 159.4 (39.9) | - |
| 2 helpers | NOC1 | 1 | 639.5 (fast 649.9) | 98.4 (49.2) | 8 x 47-48 GB/s, 377 all |
| 4 | NOC1 | 1 | 447.1 | 140.7 (35.2) | 375 all |
| 4 | NOC0 | 1 | 695.5 | 90.5 (22.7) | 404 all |
| 2 helpers | NOC1 | 2 | 644.2 (fast 654.3) | 97.7 (48.8) | 16 x 28 GB/s, 451 all |
| 4 | NOC1 | 2 | 449.7 (fast 451.4) | 139.9 (35.0) | 451 all |
| 2 helpers | NOC0 | 2 | 1352.2 | 46.5 (23.3) | 471 all |
| 4 | NOC0 (fast) | 2 | 1196.0 | 52.6 (13.2) | 457 all |

(hogs' GB/s are over their whole span, which outlasts the x reads at 2 a bank: their rate while x runs is not
separated.)

- A helper reads x at ~54 GB/s alone: M 320's x takes ~580 us with today's 2 readers - over half of a ~1050 us call
  (M 480: 7680 rows, ~870 us of ~1360). The faster issue changes nothing: a reader is not issue-bound; gathered and
  contiguous rows read the same.
- More readers: the primaries reading too gives 1.4-1.5x the x rate (150-160 GB/s alone, 140 under DRAM load on NOC1).
- The NoC matters only under load: with the DRAM saturated by hogs on NOC0, x on NOC1 keeps ~90% of its rate (98 GB/s
  with 2 helpers, 140 with 4); x on NOC0 drops to 46-53 GB/s (2-3x slower). Today's x reads are on NOC1, away from the
  weight reads (NOC0) - the right side.

### The primaries reading x too: what a faster x supply is worth in the op (emulated, not built)

The primaries' BRISC / TRISCs are idle, but their super-blocks would have to reach the other primary as well (each
snake needs all of x): a third landing ring a primary, its credits, the injector interleaving its own super-blocks -
a protocol change over 3-4 kernels. Emulated first (FLAT_X_READ_SKIP=n, timing only: the helpers skip every n-th row
read - the x supply n / (n - 1)x as fast, fewer DRAM bytes too, so it overstates more readers), us:

| | today | skip 1/3 (~1.5x) | skip 1/2 (~2x) | no x DRAM reads (ISO 4) |
|---|---|---|---|---|
| M 80 | 796.5 | 788.0 | 789.1 | 774.9 |
| M 320 | 1054.0 | 1035.9 | 1028.1 | 995.0 |
| M 480 | 1371.3 | 1375.0 | 1353.9 | 1349.9 |

~1.5x the x supply (the 4-reader rate of x_read_bench) is worth <= ~1.7% at M 320, ~1% at M 80, nothing at M 480 - and
part of that is the skipped bytes. Not built.

## Why DRAM utilization drops with M (steady-state DRAM mix bench + no-math runs)

Question: DRAM utilization goes from ~90% (M 80) to ~81% (M 320) and ~69% (M 480). Is the DRAM worse at mixed x /
weight traffic, or is something else the limit before the math is?

### 1. The DRAM under a constant mix (zz_noc_bench/dram_mix_bench.py, MEASUREMENT ONLY)

Every reader reads nonstop for 400 us (x_read_kernel.cpp roles 2 / 3), bytes counted per reader. x readers: today's
gather pattern (2 KB pieces of interleaved bf16 rows through a shuffled row index), the 2 helpers first, then the
primaries, then free cores, BRISC on NOC1 unless noted. Weight-like readers: N a bank on the free cores nearest the
bank's NOC0 optimal core, each reading only its bank, 8 KB reads, D in flight (rolling, transaction ids), NOC0.

| x readers | weight readers | x GB/s | weights GB/s | total GB/s (% 512) | x share |
|---|---|---|---|---|---|
| 2 | - | 110.8 | - | 110.8 | 100% |
| 4 | - | 152.7 | - | 152.7 | 100% |
| - | 1 a bank, 16 KB x 8 | - | 511.1 | 511.1 (99.8%) | 0 |
| 2 | 4 a bank, depth 2 | 99.6 | 409.7 | 509.3 (99.5%) | 19.6% |
| 2 | 12 a bank, depth 1 / 2 | 99.6 | 410.6 | 510.2 (99.6%) | 19.5% |
| 4 | 12 a bank | 143.5 | 367.1 | 510.6 (99.7%) | 28.1% |
| 8 | 12 a bank | 190.1 | 323.2 | 513.3 (100%) | 37.0% |
| 2 on NOC0 | 12 a bank | 12.5 | 491.6 | 504.0 (98.4%) | 2.5% |

The DRAM holds ~510 GB/s at any x share from 0 to 37% (the op needs 4-20%). The mix costs nothing; only x on the
weights' NoC (NOC0) starves x.

### 2. The op without the math (FLAT_NO_MATH, timing only)

FLAT_NO_MATH=1: gate/up matmul calls take 1 K step (~1/32 of the math; skipping the custom_mm call entirely hangs:
LLK state); 2: down matmul calls skipped; 3: both. GLM 4x4 uniform, us (DRAM floor = the call's bytes / 510):

| M | today | NO_MATH 3 | DRAM floor | DRAM util today |
|---|---|---|---|---|
| 80 | 796.5 | 782.7 | 713 | 89.5% |
| 160 | 893.4 | 878.4 | 761 | 85.2% |
| 240 | 962.5 | 938.6 | 808 | 84.0% |
| 320 | 1054.0 | 1012.9 | 855 | 81.1% |
| 480 | 1371.3 | 1302.9 | 950 | 69.3% |

The math is not what holds the DRAM back: without it the op is 2-5% faster. NO_MATH 3 + FLAT_ISO at M 320: only the
weight streams (508) 722.9, only the x path / h / y (3) 724.2, nothing (511) 445.5 (the helpers' tilize: XT span 418
us, busy), all of it 1012.9. At M 160: 710.6 / 457.5 / 253.7 / 878.4.

### 3. What it is: the snake couples every gate/up core to the one starved of weights

Probes, real M 240 (962 us): gate/up x wait 221 us median, weight wait 39 median - but weight wait + x wait is ~265
us on every one of the 64 cores (M 320: ~135). A few cores wait for weights 120-240 us; the snake (40 / 24 cores in
series, ring slots freed only when consumed and forwarded) holds every other core to their pace, as x wait. Upstream:
the west primary waits 314 us for head slots, the east one 346 us for data (its helpers held by the west's landing
credits).

The starved cores share a bank with cores that are not (bank 3: (3,6) 239 us, (5,6) 188, (4,6) 88, the rest ~30).
Moving the worst 5 to NOC1 weight reads (FLAT_W1_CORES, the receiver BRISC): those become fast, others of the same
banks become the starved ones ((4,6) 202, (3,7) 190, (4,7) 209), 962 -> 953 us. One core of a bank always loses
the bank's arbitration for a while, and the coupling turns its loss into everyone's.

Capping read-ahead (FLAT_W_CAP: 40 / 32 / 24 slots) only slows it: 963 / 982 / 1041 us; 16 deadlocks (measurement
only; the board was reset).

What would keep the DRAM at ~90% until the math binds: fair progress among a bank's readers (no core falls behind the
others of its bank: the per-bank token, or a shared per-bank progress counter that a core more than L chunks ahead
waits on), or less coupling (more x ring slack - L1-limited today). Upper bound at M 240: the floor is 808 us (-16%);
how much fairness gets of it is not measured.

### Per-bank fairness: progress counter and token (FLAT_BANK_PACE, MEASUREMENT ONLY)

gate_up_weight_read.hpp, on the gate/up NCRISC (the weight reads' RISC, NOC0). One arena tile more for 8 words
(FLAT_BANK_PACE=0: the tile only, the A/B); semaphore 11 a start barrier (each core zeroes its words, then every core
of the bank counts it in), 13 the token. A watchdog lets a core issue after FLAT_BANK_WD (50) us of waiting - it never
fired.
- 1, progress counter: each core adds its landed pieces into word j of the bank's other 7 cores (NoC atomics, every
  FLAT_BANK_REP pieces); piece n issues only while n < min over the bank's landed counts + FLAT_BANK_LAG.
- 2, token: a token a bank round its 8 cores; the holder issues up to FLAT_BANK_TOK_T pieces (reads in flight raised
  to match), then passes it (an atomic to the next core); a core that cannot issue passes at once.

GLM 4x4 M 240 uniform, us (today 962; the A/B tile 962-966):

| | us |
|---|---|
| counter, lag 2 / 4 / 8 / 16 / 32, report every piece | 1035 / 1022 / 1014 / 1013 / 1010 |
| counter, no pacing (lag 100000), report every piece / every 8 | 1008.5 / 971.8 |
| counter, lag 16 report 8 / lag 24 report 16 | 974.5 / 968.5 |
| token T 1 / 2 / 4 / 8 (reads in flight = T) | 1425.5 / 1058.6 / 1064.9 / 1128.3 |

- The reports alone cost: 7 atomics a piece from the RISC that also forwards x: +46 us; every 8 pieces +10.
- Tight pacing does not even out the bank: at lag 4 the slow cores stay slow (weight wait ~250-300 us at (3,3),
  (13,5), (13,7)) and their bank-mates now wait for them too (pace wait 75 us median, up to 279). Loose pacing does
  nothing. The starved core is not starved by its bank-mates' reads running ahead: its reads are slow on their own
  (the NoC around it - FLAT_W1_CORES moved the slowness to other cores of the region, not to other banks).
- The token serializes the bank: 1 read in flight a core at a time round 8 cores is far below the bank's rate; more
  a hold only helps up to 2.

Neither kept. The coupling (section above) is left as it is; what is left to try against it: x ring slack (L1), or
taking the snake's links out of the weight responses' way.

## Placement, and x on NOC1 with h on NOC0 (FLAT_GU_SWAP, MEASUREMENT ONLY)

FLAT_DUMP_PLAN=1 logs every role core (PLAN lines: logical, NOC0 xy, role). GLM 4x4, NOC0 coordinates (Gb.s: gate/up
core reading bank b, snake position s; Dh.n: down core of the chain headed by h, position n; R0 / R1 primaries, R2 /
R3 helpers; banks 0-3 west of x 1, 4-7 in the DRAM column x 9):

```
            1       2       3       4       5       6       7       9      10      11      12      13
   2    D29.3   D31.7    G1.6   G1.17   G1.28   G1.39   D30.2    DRAM   D30.1    G4.5   G4.14   G4.23
   3    D29.2   D29.1    G5.7   G1.18   G1.29   G0.30   D29.0    DRAM   D30.0    G4.6   G4.15   G4.16
   4    D31.1   D31.6    G1.8   G0.19   G0.20   G0.31   D30.7    DRAM   D26.7    G4.7    G5.8   G5.17
   5    D31.0       .    G3.9   G3.10   G3.21   G3.32   D30.6    DRAM      R1    G5.0    G5.9   G5.18
   6    D29.7      R0    G3.0   G3.11   G3.22   G7.33       .    DRAM      R3    G4.1   G7.10   G7.19
   7    D29.6      R2    G3.1   G7.12   G5.23   G1.34   D30.5    DRAM   D26.6    G7.2   G7.11   G7.20
   8    D29.5   D31.5    G6.2   G6.13   G7.24   G6.35       .    DRAM       .    G5.3   G6.12   G6.21
   9        .       .    G2.3   G2.14   G2.25   G2.36   D30.4    DRAM   D26.5    G6.4   G6.13   G6.22
  10    D29.4   D31.4    G2.4   G2.15   G2.26   G2.37   D30.3    DRAM   D26.4   D26.3   D26.2   D26.1
  11        .       .    G0.5   G0.16   G0.27   G0.38       .    DRAM       .   D31.3   D31.2   D26.0
```

Streams today: gate/up NCRISC NOC0 - its weight reads and the x snake; gate/up BRISC NOC1 - h to the 4 chain heads;
down NCRISC NOC0 - down weights and y; down BRISC NOC1 - the h chains; helpers BRISC NOC1 - x DRAM reads, NCRISC NOC0 -
landing writes; primaries NCRISC NOC0 - the snake heads. (The profiler's core_x is NOT NOC0 x on the east half:
profiler 13-15 = NOC0 11-13. The FLAT_W1_CORES east entries above used profiler x - they named other cores.)

FLAT_GU_SWAP=1: the gate/up BRISC on NOC0 reads the gate/up weights (the FLAT_GU_W_NOC1 path) and sends h; the NCRISC
on NOC1 forwards x along the mirrored snake (FLAT_X_NOC1's order: head on the rectangle's east column). GLM 4x4
uniform, us:

| | M 80 | M 240 | M 320 | M 480 |
|---|---|---|---|---|
| today | 796.5 | 962 | 1054 | 1371 |
| swap | 791.3 | 967.5 | 1042.6 | 1463.1 |
| swap, no h send (ISO 64) / no h (192) | | 944.1 / 931.6 | | 1462.9 / 1457.2 |
| today, ISO 64 / 192 | | 961.5 / 953.0 | | 1356.1 / 1351.8 |
| swap + helper x reads on NOC0 (FLAT_XH_SWAP) | | 996.7 | 1138.7 | |
| swap + down swap (FLAT_DN_NOC_SWAP) | | 990.0 | | 1524.6 |
| swap, h on VC 3 / 2 / 1 (FLAT_H_VC) | | 959.3 / 962.5 / 975.5 | | 1463.0 / 1465.3 / 1466.1 |

- M 240 swap: the coupling weakens - x wait 221 -> 143 us median, gate/up span 904 -> 877, primaries end 890 -> 797 -
  but weight waits grow (east rectangle up to 229 us) and h costs more: 23 us (sends) / 36 (all of h) vs ~9 today. With
  h free the swap would be 932 (-3%).
- M 480 swap +6.7%, not h (no h: same): gate/up cores of the east rectangle and the west one's east column (the first
  column of the mirrored snake) wait 130-400 us on h output - they run ahead and wait for the down h buffers, which
  wait for the west snake's tail. The 40-core west snake is slower on NOC1 (helper x DRAM reads and the h chains share
  it) - the limit at M 480.
Not kept. h itself is ~1% today; it matters only as what NOC1 carries beside a NOC1 snake.

### The h chains on NOC0 too, x alone on NOC1 (FLAT_H_NOC0, MEASUREMENT ONLY)

First try: the down BRISC forwarding the chain on NOC0 in dynamic NoC mode - hung at every case (6 runs, board reset
each time); dropped (dynamic NoC: not pursued further). Then dedicated: the down NCRISC (NOC0, already the down weights
and y) forwards the h chain (down_weight_reader.cpp h_step, polled in its wait loops; its forwarded count in semaphore
11 for the BRISC, which keeps the h buffers, GO / done). FLAT_H_ORDER0=1: the chains ordered by NOC0 hops (the
FLAT_DN_NOC_SWAP order). GLM 4x4 uniform, us:

| | M 240 | M 320 | M 480 |
|---|---|---|---|
| today | 962 | 1054 | 1371 |
| FLAT_GU_SWAP (x NOC1, h gather + gate/up weights NOC0) | 967.5 | 1042.6 | 1463.1 |
| + h chains on NOC0 (today's chain order) | 1248.0 | 1592.7 | 2199.4 |
| + h chains on NOC0, NOC0 order | 1000.9 | 1176.6 | 1527.6 |
| h chains on NOC0 alone (x on NOC0) | 1151.4 | | |

M 240 swap + NOC0 chains (NOC0 order), probes: down h wait 379 us (swap alone 346), gate/up h-output wait 123 median
/ 512 max (the down h buffers free late), x wait 157 median. The h path is now the slow one: NOC0 carries every weight
response (gate/up and down) and the h gather and chains queue behind them. With x on NOC1 h has to be on NOC1 or it
loses more than the snake gains. Not kept.

## x by multicast, again (no dynamic NoC, no L1 growth)

The x ring is already deep: 28 blocks of MT 4 rows = 56 blocks of 2 row tiles (17408 B each, ~975 KB), ~2.3 passes;
the gate/up weight ring 48 blocks of 9216 B (FLAT_DUMP_PLAN also logs PLANSIZE).

| GLM 4x4 uniform, us | M 240 | M 320 |
|---|---|---|
| today (unicast snakes) | 962 | 1054 |
| FLAT_X_MCAST=1 (primary multicasts each block to its rectangle, NOC0) | 1533.9 | 1959.1 |
| =3 (linked within a super-block) | 1226.7 | 1584.3 |
| =7 (linked + posted, arrivals multicast behind the data) | 1207.4 | 1558.0 |
| =7 from the primary's BRISC on NOC1 (FLAT_X_MCAST_NOC1; corners swapped for NOC1) | | 2962.2 |
| helpers multicast into both rectangles, no primaries (FLAT_X_HMCAST=1, acked, 4 batches in flight) | | 4350.2 |
| same, posted (FLAT_X_HMCAST=2) | | 4194.2 |

- Primary multicast on NOC0 (=7, M 320): the primary issues for 637 us of its 1513 (~63 GB/s into 40 cores), the
  gate/up cores wait 622 us for x. With the gate/up weight reads skipped (ISO 1) or almost everything else skipped (ISO
  451) it is the same (issue ~537 us, x wait ~550): not contention - one injector at ~63-73 GB/s (the snake head's
  injection is no faster), and a slot is free only once the slowest of 40 frees it: the rectangle in lockstep.
- On NOC1 the injection is 3x slower (issue 1795 us): NOC1 multicasts cross the helpers' DRAM read responses and the h
  traffic.
- Helper multicast (each helper its own super-blocks into both rectangles; the gate/up cores report freed blocks to
  both helpers, arrivals per helper on semaphores 9 / 13, the contiguous prefix taken): two sources into one
  rectangle collapse the multicast rate (~8 GB/s a helper; one helper waits 2106 us on slots, the other 206).
- The FLAT_X_MCAST_NOC1 first run hung (NOC0 corner order on NOC1): fixed by swapping the corners.

Multicast does not beat the snake here: one source per rectangle caps at the same injection rate as the snake's head
and couples all 40 cores; more sources per rectangle collide. Not kept.

### Multicast in isolation (zz_noc_bench/mcast_bench.py + mcast_kernel.cpp, MEASUREMENT ONLY)

One sender streams 2000 pieces into a rectangle (CB slots on every receiver), zone around the stream and the final
acknowledgement. Logical coordinates (grid 11 x 10): the flat expert's west rectangle 2..5 x 0..9 (40 cores) from
the primary (1,4); the east one 8..10 x 0..7 (24) from (7,3). NOC0, NCRISC, 8704 B pieces (an x block row: 8 bfp8
tiles) unless noted. GB/s of unique bytes a sender (1.35 GHz).

| case | GB/s |
|---|---|
| unicast, 1 hop | 72-81 |
| multicast to 1 / 4 (row) / 10 (column) / 20 / 40 cores, unlinked | 72 / 55 / 34 / 26-31 / 26.7 |
| 40 cores, posted / acked, any depth of acks in flight (0, 4) | 26.4 / 26.1-26.7 (depth 1: 15.4) |
| 40 cores, piece 2 / 4 / 16 / 32 KB, unlinked | 9.0 / 15.0 / 37.7 / 37.4 |
| 40 cores, linked in groups of 4 / 8 / 16 / 64 / the whole stream | 49 / 60 / 68-70 / 76 / 79 |
| 40 cores, 2 KB pieces linked 16 / 64 (unicast 2 KB: 35.5) | 25 / 27 |
| east 24 cores unlinked / linked 16 / whole | 29 / 71 / 80 |
| both primaries at once, each its rectangle, linked 16 / whole | 70 + 68 / 77 + 78 |
| two senders into the same 40, unlinked / linked 16 / linked whole | 13 + 15 / 69 + 33 / 79 + 38 (serialized) |
| NOC1 (corners swapped), 40 cores unlinked / linked 16 | 17 / 58 |

Under weight-like DRAM load (dram_mix's role 3: N readers a bank on the free cores nearest each bank, 8 KB reads,
2 in flight, NOC0; the readers alone: 504 GB/s):

| case | multicast GB/s | DRAM readers GB/s |
|---|---|---|
| unicast stream (1 hop / across the rectangle), 12 a bank | 81 / 66 | 504 / 504 |
| NOC0 multicast to 40, linked whole / 16 / unlinked, 12 a bank | 52 / 49 / 25 | 338 / 340 / 375 |
| NOC1 multicast to 40, linked 16, 12 a bank | 58 | 380 |
| (4 a bank: NOC0 linked whole / 16 / unlinked, NOC1 linked 16) | 79 / 69 / 27 / 58 | |

- Each unlinked multicast packet pays a large fixed cost (path setup and teardown over the rectangle): 26 GB/s at
  8.7 KB to 40 cores, growing with the rectangle, not with posted / acked or acks in flight. Linking packets keeps
  the path: 16 a group ~69 GB/s, the whole stream 79 - the unicast rate. Small pieces stay slow even linked (issue).
- Two senders into one rectangle serialize (a linked stream holds the path); different rectangles run side by side.
- A multicast costs the DRAM readers 25-33% (504 -> 338-380 GB/s), on NOC0 and on NOC1 alike; a unicast stream of
  the same bytes costs them nothing. Under that load the NOC0 multicast itself drops to ~40-52 GB/s; NOC1 holds 58.
- The op's FLAT_X_MCAST=7 (linked within a super-block: 8 packets, ~60 GB/s alone) issued at ~53 GB/s in the op -
  consistent; its loss was the 40-core lockstep, and it would also take a quarter of the weight stream.

Why NOC1 multicast was slower (mcast_bench, 8704 B pieces, GB/s; no other traffic):

| case | NOC0 | NOC1 |
|---|---|---|
| west 4 wide x 10 tall from (1,4), unlinked / linked 16 / whole stream | 26.1 / 68.4 / 79.1 | 17.3 / 57.8 / 66.6 |
| same from (6,9) (south-east of it) | 19.3 / 64.5 / 79.0 | 24.4 / 60.6 / 65.8 |
| 10 wide x 4 tall (0..9 x 0..3) from (0,5), unlinked / whole | 19.0 / 65.3 | 20.1 / 80.4 |
| one column (10) / one row (8), whole | 80.7 / 77.7 | 76.6 / 77.7 |
| unicast, 1 hop / wrapping round the row | 80.9 | 81.0 / 80.9 |
| west, whole stream, on the other RISC (BRISC NOC0 / NCRISC NOC1) | 79.1 | 66.6 |

- Unlinked: the route from the sender to the NoC's start corner sets it (NOC0 enters at the north-west corner, NOC1
  at the south-east): from (1,4), west of the rectangle, NOC0 is faster; from (6,9) NOC1 is.
- Linked: the tree's shape. The NoC's first dimension (NOC0 X, NOC1 Y) is the trunk, every trunk router forks a branch
  along the second. A 10-long trunk caps at ~65-67 GB/s, a 4-long one runs at the unicast rate (~79-80): the 4 x 10
  west rectangle is fast on NOC0 (trunk 4) and slow on NOC1 (trunk 10); transposed, the other way round. Not the RISC,
  not NOC1 itself (its unicast is full rate).

CORRECTION (multicast vs DRAM readers, above): "a multicast costs the DRAM readers 25-33%" was an artifact. The readers
go on free cores; with the 40-core rectangle reserved only 69 of 96 (12 a bank) fit and banks 6 / 7 got none - 380
GB/s is six banks' worth; the 504 baseline had a 1-core rectangle. (The per-bank breakdown's east-half zeros: the
profiler's x there is not the NOC0 x.) mcast_bench now asserts every reader is placed. Re-measured, 8 readers a bank
(64, all placed), the same rectangle reserved in the baseline:

| case | multicast GB/s | DRAM readers GB/s |
|---|---|---|
| no multicast (baseline) | - | 505 |
| NOC0 multicast to 40, linked whole / 16 / unlinked | 52.5 / 49.4 / 25.2 | 473 / 474 / 500 |
| NOC1 multicast to 40, linked whole / unlinked | 66.7 / 17.5 | 506 / 505 |
| NOC0 unicast stream | 81.0 | 506 |

A NOC1 multicast does not touch the NOC0 readers; a linked NOC0 one costs them ~6% and itself drops from 79 to ~50
GB/s; an unlinked NOC0 one costs ~1%.

### Multicast in its most hopeful configuration (in the op)

Bench first: both primaries multicasting on NOC1 at once from their places west of the rectangles block each other
(their NOC1 routes to the south-east start corners wrap through the other rectangle): linked 16 56 + 28 GB/s, whole
34 + 67, unlinked 10 + 9 (NOC0: 77 + 78, no interference). From one NOC1 hop off the start corners - logical (6,9)
for the west rectangle, (10,8) for the east - they coexist: linked 16 59 + 71, posted 70 + 74.

In the op: FLAT_PRIMARY_AT="6,9;10,8" (plan: the primaries there, the down cores take the rest) + FLAT_X_MCAST_NOC1=1
(the primary's BRISC, NOC1, corners swapped) + FLAT_X_MCAST=7 (linked within a super-block, posted) / 3. Relay
landing 3 / 4 slots (FLAT_RELAY_LANDING) do not fit the relay arena.

| GLM 4x4 uniform, us | M 80 | M 240 | M 320 | M 480 |
|---|---|---|---|---|
| today (snakes) | 796.5 | 962 | 1054 | 1371 |
| NOC0 multicast (=7) | | 1207 | 1554 | |
| NOC1 multicast from the primaries' places | | | 2962 | |
| NOC1 multicast, primaries at the start corners (=7 / =3) | 835.5 | 1149.6 | 1474.8 / 1478.7 | 2032.1 |

M 320 probes: the primary issues 658 us (~52 GB/s), waits 236 us for data and 212 us for ring slots (all 40 / 24
cores have to free a slot); the gate/up cores wait ~530 us for x. Even at the bench's best linked rate (~79 GB/s,
~430 us of issue) the primary's serial wait-data / wait-slots / issue leaves it behind the snake, whose cores
forward in parallel. Not kept.

## Unicast snakes on NOC1 with the relays placed for NOC1 (a gain)

FLAT_GU_SWAP=1 (the gate/up NCRISC forwards x on NOC1 along the mirrored snake - head on the rectangle's east column,
on the relay's row; the BRISC on NOC0 reads the gate/up weights and sends h) had run with the relays in their NOC0
places: the primary's NOC0 write into the head crossed the rectangle's row. Now:
- FLAT_PRIMARY_AT="6,4;10,8": each primary one NOC1 hop from its snake head (west head (5,4), east head (10,7) -
  checked with FLAT_DUMP_PLAN);
- FLAT_X_MCAST_NOC1=1: the primary injects from its BRISC on NOC1 (unicast into the head here, despite the name);
- FLAT_HELPER_AT="6,3;9,8": each helper one NOC0 hop from its primary (with the primaries moved alone the primaries
  waited 382 us for data: the helpers' landing writes crossed the grid);
- the down cores take the remaining cores (plan).

| GLM 4x4, us | M 80 | M 160 | M 240 | M 320 | M 320 zipf | M 480 |
|---|---|---|---|---|---|---|
| today | 796.5 | 893.4 | 962 | 1054 | 1208.8 | 1371 |
| swap, relays in their places | 791.3 | | 967.5 | 1042.6 | | 1463.1 |
| swap + primaries moved + NOC1 injection | | | | 1154.3 | | |
| swap + primaries and helpers moved + NOC1 injection | 790.6 | 871.4 | 929.7 | 1028.4 | 1199.6 | 1345.3 |
| (control) placement only, NOC0 snakes | | | 1291.8 | | | 2242.9 |
| (control) swap + placement, NOC0 injection | | | 989.2 | | | 1603.3 |

-0.7 / -2.5 / -3.4 / -2.4 / -0.8 / -1.9%. All three are needed (the controls). M 320 probes: gate/up x wait 81 us
median (today ~100-120), primaries: one waits 310 us for slots (the 40-core west snake), the other 343 us for data
(helpers coupled through their landing credits). GLM 4x4 accuracy + determinism with it: 16 passed.

Measurement switches only: the positions are GLM 4x4's (logical, p150b). To make it the default: the plan places the
primaries next to the NOC1 snake heads and the helpers next to the primaries (any shape), the gate/up weights move to
the receiver's path (FLAT_GU_W_NOC1's, today a measurement path), the injector on the primary's BRISC; then the full
matrix (all models, watcher + NoC sanitizer).
