# R16 matmul: findings log

Bugs, hardware behaviour, optimizations that worked and optimizations that did not.
Wormhole B0, n150, 64 cores. Numbers are TFLOP/s or cycles at 1 GHz unless said otherwise.

**Rule: every new bug, every optimization tried (kept or dropped) gets a row here.**

- State the evidence: measured, from the ISA doc, or estimate.
- A dropped idea needs its number or its reason. "Did not help" is not enough.
- Last update: 2026-12-06.

## 1. Bugs in this code (all fixed)

| # | Symptom | Cause | Fix | Guard |
|---|---|---|---|---|
| B1 | Reuse schedule hangs; card then fails firmware init | `UNPACR_NOP` SET_DVALID on a bank the FPU still holds | FPU releases the kept bank when it leaves it; unpacker waits, then re-validates without writing | tests on reuse shapes |
| B2 | Last 2 rows of a slab land in the other bank | SET_DVALID acts about 2 rows before the previous `UNPACR` ends | `STALLWAIT(STALL_UNPACK, UNPACK0 \| SRCA_CLR)` before the NOP | per-tile PCC tests |
| B3 | 224 wrong tiles, float32 Dst, HiFi2, 1024^3 sharded; first run only | Count sent with `noc_semaphore_set_multicast` on another command buffer: its source word was rewritten while the packet still waited, so cores saw the next count early | Count sent with `noc_async_write_multicast`, same command buffer as data: issuing later data waits for it | `test_no_operand_read_before_arrival` |
| B4 | Hang: receivers wait for a count forever | Count sent from a RISC stack variable; a NoC source must be in L1 | Source is the sender's own semaphore word | same test |
| B5 | BFP8 results wrong, PCC 0 to 0.5 | `UNPACR` one instruction after `WRCFG` still used the old tile offset | Two NOPs between `WRCFG` and `UNPACR` | `test_bfp8_operands` |
| B6 | `ttnn.matmul` returns garbage after an R16 BFP8 run | Kernel left the unpacker offset registers non-zero | Zero both `Offset_address` registers at kernel end | `test_bfp8_leaves_unpackers_usable` |
| B7 | Tail k steps missing from the result | `ADDR_MOD_5` in an instruction; the field is 2 bits | Dst carriage return: `SETRWC` C_TO_CR, `INCRWC` CR_D | fresh-data sweep, bit-equal to stock |
| B8 | Speedup claim 2x to 5.5x was wrong | Compared against stock default program on DRAM | `perf/compare_stock.py`: best config each side, one harness | real ratio 1.15x to 2.4x at that time |
| B9 | v1 reader: 10 TFLOP/s on 64 cores, stock 29 | Unicast pull: 41 MB moved for 1024^3, each tile read 4 to 16 times | One multicast sender per strip | - |
| B10 | Math thread init took 869 cycles | 31 `TT_MVMUL` built at run time in a loop | `TTI_` constants through a template pack: about 50 cycles | - |
| B11 | Shard grid core (0,8) invalid | `max_cores` above the 8x8 grid | Clamp to the grid | - |
| B12 | "Number of runtime args cannot be modified" at launch | One `RuntimeArgs` given to two kernels on different core sets | Each kernel gets args for its own cores only | relay tests |
| B13 | Hang on DRAM, 192x384x224 HiFi2 (LoFi passed) | A core sent A in one transaction for the whole strip and read B on the same NoC: its read requests never left | One transaction only when the kernel issues no reads at all | `test_region_shapes`, `test_no_unsharded_operand_read_before_arrival` |
| B14 | Sharded LoFi 152 to 123 TFLOP/s after a refactor | Strip layout passed as a function argument: divisions at run time for every 1-tile piece of A | Layout is a compile-time template value | benchmark only |
| B15 | Sharded LoFi 152 to 145; all kernels started 600 cycles late | Reading code made the NCRISC kernel 6.5 KB (H45) | No reading code compiled when all strips are owned; one copy of the read function | benchmark only |
| B16 | All output tiles wrong for regions of 3 or 6 row pairs that are not 2x2 blocks: 6 of the 100 shapes of the test grid (M of 384, 768 or 1536 with some N, e.g. 1536x512, 768x768, 384x2048); no error raised; present since the first commit | The planner chose Dst blocks of 3 combos; compute steps Dst by 1024 / combos rows, which needs 1, 2 or 4 | Planner restricted; `static_assert` in the compute kernel | `test_shape_grid` (fails on the old planner), `test_region_shapes` (192x64x64, 1536x512x96) |
| B17 | DRAM output, regions of several 16-tile blocks: run time 52K to 90K cycles for the same program (1536x1536x256 on 6x8 regions) | Two write turns per grid column stall each other when a core's next block is not packed yet | One turn per column: 46K, steady | benchmark only; 4 invocations each |
| B18 | Plans whose regions do not fill 8 columns were laid out row-major: strip groups in several rectangles, each strip read 2 to 6 times, no sharded configs offered | Layout did not use a sub-rectangle of the grid | Region (y, x) on core (x, y) when the regions fit | `test_plan_choice`, sharded sweep of 155 shapes |
| B19 | Plan choice took the cheapest plan that does not fit, then checked it for twice the cores: a costlier one with enough cores was never taken | The check came after the choice | Only plans with more than twice the cores are compared | 0 of 1,172 plans change with regions 2, 4 or 8 tiles wide; seen with wider ones |

- B3 was hidden by warm runs: strip memory still held the same operands.
- B6 leaves the device wrong without a hang. Recovery: board reset, or one clean R16 run.
- B1 and B4 needed a board reset: `~/wp/tt/tt-metal/python_env/bin/tt-smi -r 0`.
- Preventive, not a seen failure: the offset config word holds format fields in its upper half; the GPRs written to it keep that half 0.

## 2. Hardware and platform behaviour

| # | Finding | Evidence |
|---|---|---|
| H1 | FPU float32 accumulate: accumulator value of exactly -1 unit becomes -16 x 2^exp | ISA `MatrixUnitArithmetic.md`; seen as -32/-64/-128 errors |
| H2 | H1 rate at HiFi4, 2048x2048x512: 5 to 10 per 59M elements; stock 9 per 59M | measured |
| H3 | H1 not seen at HiFi2, HiFi3 (59M each); impossible with BF16 Dst | measured; doc does not tie it to a phase |
| H4 | Error is mostly BF16 Dst rounding: rms 0.329 (HiFi4 BF16), 0.099 (HiFi2 fp32), 0.038 (HiFi3 fp32) | measured |
| H5 | `UNPACR` sees a `WRCFG` only from two instructions behind | measured; doc says one; LLK uses two |
| H6 | An instruction names address-mode slots 0-3 only | ISA `RWCs.md`; B7 |
| H7 | MVMUL `DstRow` immediate works on silicon | measured |
| H8 | Dst32b rows 512.. use the storage of rows 256.. | ISA `Dst.md` (`Adj32`) |
| H9 | Both unpackers share 64 B/cycle; `UNPACR` blocks its thread 2 cycles | ISA `UNPACR_Regular.md` |
| H10 | Y, Z, W read counters count modulo 256; hence K <= 2016 for BF16 | ISA doc |
| H11 | BFP8: exponent and mantissa are indexed apart; one base cannot span tiles | ISA doc; B5 work |
| H12 | Multicast, unlinked: 16 B/cycle; linked: 25 B/cycle | measured |
| H13 | First linked packet: route reservation about 110 cycles | measured |
| H14 | Senders in one column (NoC 0) or one row (NoC 1) share one inbound link | measured: 136K to 80K cycles after spreading |
| H15 | One DRAM tile read costs about 110 cycles of RISC time: about 19 B/cycle per reader | measured |
| H16 | 32 `cb_push_back` calls cost about 500 cycles on BRISC | measured |
| H17 | Kernel start after a core's go signal: TRISC_1 +449, TRISC_0/2 +665, BRISC/NCRISC +836 | measured |
| H18 | Go signal reaches grid column 0 about 100 cycles after column 1 | measured, every run |
| H19 | RISCs of a core slow each other at start | output CB index 2: TRISC -80, BRISC +56 cycles |
| H20 | L1 strip memory keeps the last run's data | B3 |
| H21 | Stock `ttnn.matmul` is about 2x faster with L1 tensors than DRAM | measured |
| H22 | Pack: about 36 cycles per BF16 tile; 8 tiles finish 254 cycles after math | measured |
| H23 | Program hash ignores runtime args and shapes: shape values must be compile-time args | `generic_op` behaviour |
| H24 | LoFi results equal stock bit for bit on the same DRAM or L1 tensors | 71 fresh runs |
| H25 | Profiler zone costs 20 to 40 cycles on a RISC | measured |
| H26 | Kernels have one multicast virtual channel (4); channel 5 is for dispatch cores only | `dataflow_api_common.h`; ISA NoC `MemoryMap.md` |
| H27 | A linked transaction holds its channel on every router of its tree until it ends | ISA NoC `MemoryMap.md` |
| H28 | While a linked transaction is open, its NIU can start nothing on another channel | ISA NoC `MemoryMap.md`; seen as "reads blocked" |
| H29 | A path-reserve broadcast refused 2 or more hops away loses a flit and hangs the NoC | ISA NoC `MemoryMap.md`, hardware bug |
| H30 | So two multicast streams into the same cores on one NoC must not overlap | follows from H26, H27, H29 |
| H31 | Dispatch multicasts to workers on NoC 0, and on NoC 1 with dispatch_s | `topology.cpp`, `dispatch_query_manager.cpp` |
| H32 | A later write can show before the last bytes of an earlier write (two 16-byte streams per NIU) | ISA NoC `Ordering.md`; not seen here |
| H33 | 512x2048x1024, kernel alone on 64 cores: BFP8 LoFi 98.0%, BF16 HiFi2 98.8%, BF16 LoFi 71.3% | measured with `--preload` |
| H34 | A unicast stream into a core that also takes a multicast gets about half the link: 14 B/cycle | measured in relay mode |
| H35 | So a store-and-forward hop of 4 KB costs about 400 cycles; 2.2 KB about 270 | measured |
| H36 | Shards go to cores in the order of the list given to `CoreRangeSet` | `core_coord.cpp`; relay results correct |
| H37 | One RISC can serve a kernel on NoC 0 on some cores and NoC 1 on others: separate kernel descriptors | relay mode |
| H38 | Requests of one NIU on one channel leave in issue order, across command buffers | ISA NoC `Ordering.md`; relay chain relies on it |
| H39 | DRAM reads on NoC 1: replies go up the 2 DRAM columns first; 8 readers get 90 B/cycle in total | measured; ISA `DRAMTile/README.md` table (78 to 82 GB/s) |
| H40 | DRAM reads on NoC 0, 64 cores: about 130 B/cycle in total, whatever else changes; replies share row links with the A multicast | measured (B alone: 132) |
| H41 | DRAM writes: NoC 1 140 B/cycle, NoC 0 54 B/cycle (64 writers) | measured; ISA doc: 134 to 155 and 52 to 57 |
| H42 | Reads on both NoCs at once: 170 to 190 B/cycle sustained (247 for a short while); DRAM gives 264 | measured; the split between the NoCs changes it by under 3% |
| H43 | Reads can carry a transaction id; `NIU_MST_REQS_OUTSTANDING_ID` tells when one strip's reads are done | `dataflow_api.h`; used |
| H44 | Generic lambda with a constexpr struct member used in a nested lambda: compiler crash (`tsubst_expr`) | build log; copy the member to a local |
| H45 | The NCRISC kernel is copied from L1 to its instruction memory at every launch; all kernels of the core start about 1 cycle later per 7.4 B of it | measured: 1.8 KB 440, 4.4 KB 890, 7.5 KB 1170 cycles; `ncrisc.cc` `l1_to_ncrisc_iram_copy` |
| H46 | Kernels build with `-std=c++17 -ftt-nttp`: a struct can be a template value | build log; used for strip layouts |
| H47 | `-Os` and `-Oz` made the NCRISC mover kernel larger (5.2 KB vs 4.4 KB at `-O2`) | measured |
| H48 | A DRAM bank takes one 2 KB tile in about 93 cycles; a core writing tile after tile reaches 16 B/cycle | measured: one writer per column, 129 cycles per tile |
| H49 | Unicast requests have 4 static virtual channels (2 class bits x buddy bit) | ISA NoC `README.md`; used for DRAM writes |
| H50 | A sender spends about 300 cycles per multicast transaction on route set-up | measured: 1.35K per 32 KB chunk vs 1.0K of data |
| H51 | Passing a write turn to the next core takes about 300 cycles: tile write issue 60 to 100, atomic increment issue 55, the rest NoC and the wait to be seen | measured with zones; a bank needs a tile every 93 cycles to stay busy |
| H52 | DRAM takes 2 KB tiles at about 17 B/cycle per bank (one per 120 to 130 cycles), not the 22 of large writes: about 200 B/cycle in all | measured: three write schemes all end at 13K to 14K cycles for 2 MB |
| H53 | An atomic increment waits behind a tile write of the same core on the same virtual channel | measured: turn on its own channel, 360 to 300 cycles per pass |
| H54 | Which strip needs the fast path follows from what one Dst block needs, not from the totals: swapping the NoCs helped 8x2 blocks (+19%) and hurt 2048x1024x512 (-10%), whose 4x4 blocks need A and B equally | measured |
| H55 | The output writer starts only when its kernel has moved its whole strip; a block finished earlier waits | measured: A kernel with the writer, 4096x512x256, -7% |
| H56 | DRAM read rate does not depend on the request size: 2, 4 or 8 KB give 17.5 (one reader, one bank), 28.4 (one reader, all banks) and 167 to 179 B/cycle (16 readers) | measured, `perf/dram_read_probe.py` |
| H57 | A NoC request carries at most 8 KB (4 bfloat16 tiles); longer reads are split by the API | `NOC_MAX_BURST_SIZE`, `noc_nonblocking_api.h` |
| H58 | Pure DRAM reads on NoC 0: 155 B/cycle for 8 readers on 8 columns, 180 for 16 (194 in two full rows), 200 for 64; 42 for 8 readers in one column | measured, probe |
| H59 | Pure DRAM reads on NoC 1: 65 B/cycle for 8, 16 or 64 readers; 34 for 8 readers in one row | measured, probe |
| H60 | Both NoCs at once on 16 cores: NoC 0 drops from 180 to 148, NoC 1 stays at 65: 213 B/cycle in all | measured, probe |
| H61 | Tiles on their way per reader: 4 gives 154, 8 gives 175, 16 gives 180, 32 gives 163, 64 gives 141 B/cycle (16 readers, NoC 0) | measured, probe |
| H62 | One reader on one bank, waiting for each 16 tiles before asking for more: 17.5 B/cycle; the bank idles between windows | measured, probe |
| H63 | A write turn pays for 16-tile blocks (+4% to +17%) and costs for 4- and 8-tile blocks (0 to -9%) | measured, 14 shapes, 3 invocations each |
| H64 | Unsharded operands: a plan whose regions fit the grid beats one that does not, with up to twice the cores (256x1024x1024: 32 cores 22.8 vs 64 cores 10.6; 640x640x512: 25 vs 50 cores, 18.7 vs 10.3); with 4x the cores the larger plan wins (2048x256x512: 8 cores 6.9 vs 64 cores 17.8) | measured, 21 shapes x 3 plans, HiFi2 and HiFi4 |
| H65 | Time to feed unsharded operands follows tiles read (counting every sender of a strip) plus about 12 times the largest strip: one sender moves 14 B/cycle, all together 170 | fit to the same sweep; picks within 5% of the best plan on average |
| H66 | Run time of plans that do not fit the grid varies by 30% between invocations (1024x256x1024 at 64 cores: 27K to 51K cycles) | measured |
| H67 | Regions 6 tiles wide (3 column blocks of one combo) on 64 cores against 8 tiles wide on 48 cores, N of 1536: sharded +10% to +29%, DRAM -12% to -24%; DRAM after O30: -10% to +15% (P21) | measured, 5 shapes, HiFi2 and HiFi4 |
| H68 | A plan that does not fit with 2.4 to 3 times the cores of one that fits, DRAM, 5 thin shapes: -43% to +37%, no threshold separates them (1536x64x256: 24 cores 5.3 vs 8 cores 3.1; 2560x192x256: 60 cores 9.6 vs 24 cores 13.2) | measured, HiFi2 and HiFi4 |
| H69 | Regions 10 to 16 tiles wide run correctly: up to 5 column blocks per region, 16-tile B strips | 121-shape DRAM sweep, 363 sharded runs |
| H70 | Thin shapes, sharded on the fitting plan with a quarter of the cores, beat their DRAM plan: 2048x128x512 16 cores 23.2 vs 64 cores 7.6; 2560x192x256 24 cores 31.1 vs 60 cores 9.4; 64x2048x512 8 cores 13.5 vs 32 cores 8.6 | measured, 8 shapes, HiFi2 |
| H71 | Unsharded, wide plan that fits against narrow plan that does not: the gain follows the read cost ratio. Ratio up to 0.6: +10% to +120% (7 shapes). Ratio above 1: -14% to -37% at HiFi2 (M of 256, N of 2560 to 4096) | measured, 19 shapes, HiFi2 and HiFi4 |
| H72 | DRAM writes are slower with regions 12 tiles wide (N of 3072): 1024xNx256, sharded inputs, extra cycles over a sharded output: 116 B/cycle against 165 (N of 2560) and 177 (N of 4096) | measured, HiFi2 |
| H73 | Cause of H72: C has a multiple of 12 tiles per row and DRAM has 12 banks, so a tile's bank follows from its column alone, and the same column block of every region goes to the same 4 banks; the writers of all grid columns then share them | page to bank map; confirmed by O30 |
| H74 | Sustained load on 64 cores is power limited: the board's firmware lowers the AI clock to hold about 100 W. 1024x1024x1024 HiFi4 sharded: clock 673 to 1000 MHz, mean 815; 47.5 TFLOP/s sustained against 62.5 in a single run. LoFi at 87 W keeps 1000 MHz | measured, `perf/soak.py`, `tt_aiclk` and hwmon of the driver |
| H75 | With a core range for every core (before O31), trace replay launches a 64-core R16 run at most every 34 us; with a longer run the gap to the next is about 3 us. Sustained 1024x1024x1024 sharded: HiFi2 60.7 (single run 118), LoFi 63.9 (153). Launched from the host: 380 us per run | measured, 9 cases |
| H76 | 10 minutes of HiFi4 on 64 cores at the power limit: 10.07M runs, 100,746 outputs equal bit for bit to the first of their operands, 5,038 operand sets, no mismatch. 61 to 62 C settled (limit 75 C), 110 W and 134 A at most. DRAM path and LoFi 2048x2048x512, 3 minutes each: no mismatch | measured |
| H77 | A value passed down through the movers' lambdas is not folded even when it is a constant 0: the B kernel of the fully sharded program grew from 1,400 to 2,068 bytes (one lambda out of line) and ran 70 to 110 cycles longer. A zero-valued type in its place gives the same binary size as before | measured: ELF sizes, 5 cases |
| H78 | One more runtime argument for each of the three kernels costs the fully sharded 1024x1024x1024 LoFi about 45 cycles (13,977 to 14,004 without, 14,025 to 14,077 with); HiFi2 and 2048x2048x512 are within noise | measured, 3 runs each |
| H79 | A launch costs about half a microsecond for every core range of a program. R16 with a range of its own for every core: period floor 33.3 us on 64 cores, 9.0 us on 16, whatever the work (1024x1024x64, 512x512x256, 1024x1024x256 alike). `ttnn.matmul` on 64 cores: 10 to 14 us. R16 with one range for the grid: 5.9 us | measured, `perf/soak.py` |
| H80 | Sustained against `ttnn.matmul` in its best single-run config, 16 cases: L1 1.23x to 2.22x, DRAM 1.30x to 2.01x, close to the single-run ratios. With a core range for every core (before O31) the lead was gone where an R16 run is shorter than 33 us: 1024x1024x1024 L1 LoFi 63.9 vs 67.8, HiFi2 60.9 vs 59.0; 1024x3072x256 48.0 vs 46.4; 2048x512x1024 58.9 vs 58.8 | measured, 20 s each, no mismatch on either op |
| H81 | 5 minutes each at the rates of O31, 1024x1024x1024 L1: LoFi 129.3 TFLOP/s, 10.02M runs; HiFi2 89.8 TFLOP/s, 8.05M runs, clock 651 to 1000 MHz (mean 826). No output mismatch; at most 59.7 C, 113 W, 135 A | measured |
| H82 | Unsharded, a plan that fits the grid against a narrow one that does not (N of 2560 to 4096), DRAM. LoFi and HiFi2 agree in every case. At K up to 256 the plan that fits wins while its read cost is at most 0.87 of the other's (0.84: +21%; 0.88: -7%); at K of 512, or at HiFi3 and HiFi4 with K of 256, up to about 1.3 (1.24: +2% to +6%; 1.41: -1% to -4%); beyond that always (K of 1024: +20% to +116%). Below K of 256 the limit does not fall (K of 64 and 128, read cost 0.55 to 0.84: -2% to +41%) | measured, 117 cases, two passes for 76 of them; passes differ by 0.8% in the median |
| H83 | Unsharded, N of 1536, both plans fit: 64 cores in regions 6 tiles wide against 48 cores in regions 8 wide, DRAM. Regions up to 4 tiles tall (M up to 1024): 64 cores win or tie at every K and fidelity (-3% to +18%). Taller regions: 64 cores win only from K times fidelity phases of 2048 (HiFi4 K of 512: +8% to +18%; HiFi2 and HiFi3 K of 1024: +2% to +12%), and lose below it (HiFi3 K of 512: -7% to -17%; HiFi4 K of 256: -5% to -10%; LoFi K of 1024: -1% to -7%) | measured, 56 cases, two passes for most |
| H84 | The 64-core plan for 1536x1536x512 and 2048x1536x512 on DRAM is slower at HiFi3 than at HiFi4 (39.0 vs 41.8 and 38.6 vs 41.7 TFLOP/s), and about as slow at LoFi and HiFi2; the 48-core plan orders them as expected | measured, two passes; cause not known |
| H85 | Against `ttnn.experimental.minimal_matmul` in its best config, single runs, 16 cases. DRAM: R16 1.11x to 1.52x (minimal 21.7 to 39.0 TFLOP/s). Interleaved L1 on both: 1.11x to 2.02x. R16 sharded against minimal's best of either placement: 1.65x to 4.7x. Minimal is the more accurate (PCC 0.99996 to 1.00000 against 0.99983 to 0.99998): it adds up its K blocks in L1. It beats `ttnn.matmul` on DRAM in every case and loses to it on sharded L1 | measured, `perf/compare_stock.py --minimal`; its quick search is within 3% of all 304 combinations on two cases |
| H86 | The same back to back: R16 1.20x to 1.52x on DRAM (5 cases) and 1.25x to 1.57x on interleaved L1 (4 cases); minimal sustains 23 to 43 TFLOP/s, R16 sharded 48 to 147. minimal_matmul's best K block on DRAM is 1 or 2 tiles in 11 of 16 cases and 4 in the rest; a larger one is slower (1024x1024x1024 HiFi2 DRAM: 37.1 at 2, 24.5 at 16) | measured, `perf/soak.py --minimal`, 20 runs, no mismatch |

- Not verified: stock PCC differs between a sharded BFP8 tensor and its DRAM copy.
- H32 is a residual risk for the chunk count: it follows the data on the same channel, which
  orders each 16-byte stream but not one against the other. The first read of a chunk comes
  at least 100 cycles after the count; no early read has been seen since B3.
- Not analysed for every layout: the read path with a strip group cut into several rectangles
  puts several multicast senders on one NoC. Their trees were disjoint in the shapes tested.

## 3. Optimizations that worked

| # | Change | Measured effect |
|---|---|---|
| O1 | Rank-16 slab update: all 16 face products of a Src pair used | kernel alone 99.5% FPU at HiFi4 |
| O2 | Multicast strips, one sender per rectangle (replaces B9) | 1024^3 HiFi4 DRAM: 10 to 26.8 |
| O3 | Spread senders over columns and rows (DRAM reads) | 136K to 80K cycles |
| O4 | Linked multicast transactions | 16 to 25 B/cycle |
| O5 | Inputs sharded on their senders; output packed in place | no reads, no writes; DRAM output write was about 10K cycles |
| O6 | Row pairs interleaved in one Dst block (G x C <= 4) | 1024^3: HiFi4 59.2 to 61.6, HiFi2 98.9 to 108.2 |
| O7 | Bank-reuse schedule, B slabs kept | LoFi kernel 62.0% to 78.0%; 1024^3 LoFi 117 to 142 |
| O8 | Owner cores compute from their shard in place | 1024^3 LoFi 142 to 153; HiFi2 113 to 115.5 |
| O9 | One `cb_push_back` call instead of 32 | about 500 cycles; part of O8's gain |
| O10 | B strip sent column block by column block | 2048x2048x512: LoFi 143 to 161, HiFi2 110 to 115 |
| O11 | float32 Dst option | rms error 0.329 to 0.038; HiFi3 80.7 at 1024^3 |
| O12 | BFP8 operands, one frame per tile | LoFi kernel 78% to 98.4%; 1024^3 LoFi 152 to 215 |
| O13 | Tail: last k steps row pair by row pair, first row pair packed early | pack after last MVMUL 571 to 254 cycles; LoFi BFP8 1024^3 215 to 222 |
| O14 | Tail length 6 k steps at LoFi (340 cycles of math) | 9698 cycles; 5 steps 9746; 4 steps 9771 |
| O15 | Math init as constants (B10) | 869 to 50 cycles; no change in the 64-core total |
| O16 | Relay mode for 2x8 regions: B in two half shards on two NoCs, A passed along rows by unicast | 512x2048x1024: BFP8 LoFi 159 to 185; BF16 LoFi 101 to 111; BF16 HiFi2 100 to 103 |
| O17 | Relay B sender: own bookkeeping while the data packet is on its way | BFP8 LoFi 179 to 185 |
| O18 | Unsharded strips read by both mover kernels of the sender's core, on both NoCs; next chunks read during the multicast | DRAM 1024^3 LoFi 41.8 to 49; 512x2048x1024 HiFi2 26.3 to 39 |
| O19 | B read on NoC 0 only (by the A kernel): its sender keeps one multicast transaction for the strip. A on NoC 1 up to 35% of all tiles | 512x2048x1024 HiFi2 39 to 44; 1024^3 unchanged |
| O20 | Read chunks of 8 tiles (was 16); 4 with 3 or 4 fidelity phases | DRAM 1024^3: HiFi2 47.1 to 50.4, HiFi4 38.4 to 41.7 |
| O21 | DRAM output: two cores per grid column write at a time, in turns; one unicast channel per bank | 2048x2048x512 LoFi 88.9K to 81.1K cycles; 1024^3 LoFi 44.4K to 42.4K |
| O22 | L1 interleaved output: every core starts its tiles at another place in the bank order | 1024^3 HiFi4 on L1: 43.3 to 44.5 |
| O23 | Stream blocks of one row pair (G = 1) instead of 2 or 4 | DRAM 2048x512x1024: HiFi2 34.3 to 46.6, LoFi 34.3 to 46.1, HiFi4 34.1 to 37.3; 2048x512x512 LoFi 27.1 to 35.1; L1 interleaved +19% to +33%; sharded LoFi and HiFi2 +2% to +3%, HiFi4 equal |
| O24 | DRAM write turns: one per column (was two), and only for 16-tile blocks | steady run time (B17); 512x512x1024 27.2 to 29.2; 512x1024x1024 33.5 to 39.2 |
| O25 | Regions laid out as a sub-rectangle of the grid when they fit; sharded configs offered for every such plan | DRAM, same plan: 384x384x1024 7.7 to 19.6, 512x256x1024 8.0 to 16.6, 1024x768x512 14.0 to 29.7 |
| O26 | Plan choice: most cores among plans that fit the grid; a plan that does not fit only with more than twice the cores; candidates with more row pairs per core so that region rows fit | DRAM HiFi2, 32 shapes: geomean +39%, none slower by over 5%; HiFi4 +32%; L1 interleaved up to +234%; sharding offered for 155 of 169 shapes (was 37): 768x768x512 61.5 sharded vs 10.9 on DRAM before |
| O27 | Regions of any width for sharded operands (was 2, 4 or 8 tiles): 8 region columns for N of 1536 and of 2560 to 4096 | sharded: 1536x1536x256 71.5 to 88.9, 512x1536x1024 74.9 to 96.4; N of 2560 to 4096 can be sharded at all: 86 to 114 TFLOP/s against 9.5 to 31 on DRAM |
| O28 | Plan follows placement: the sharded plan when a tensor is placed as it asks. Unsharded: a wider plan only when no narrow one fits the grid and the wider costs no more to feed | DRAM, 12 shapes changed and measured: 1024x2560x256 14.4 to 25.8, 512x1536x2016 16.5 to 33.0, 768x2560x256 16.7 to 23.9, 1024x4096x256 26.2 to 29.7; two slower at HiFi2 (P22), two more of N of 3072 until O30; N of 1536 keeps its plan |
| O29 | Sharded operands always get a plan that fits the grid, whatever its core count: sharding offered for all 169 shapes with M, N from 64 to 2048 (was 155) | thin shapes 9.8 to 31 TFLOP/s sharded against 5.4 to 10.6 on DRAM (H70) |
| O30 | C to DRAM with a tile row a multiple of the bank count: each region column starts with another column block (B strip order, compute and writer alike), chosen so that the columns before it use those banks least | DRAM HiFi2: 1024x3072x256 20.1 to 26.6, 640x3072x256 17.5 to 22.9, 2048x3072x256 22.4 to 31.2, 3072x3072x256 24.0 to 32.4, 512x1536x2016 33.1 to 44.6; HiFi4 +26% to +39% (N of 3072). Sharded inputs, DRAM output: +13% to +32%. Main DRAM shapes and the sharded path unchanged (5 and 3 alternating rounds) |
| O31 | One core range per rectangle of cores (was one per core); per-core runtime arguments kept | sustained, L1: 1024x1024x1024 LoFi 63.9 to 129.8, HiFi2 60.9 to 91.6; 1024x3072x256 48.0 to 97.4; 512x2048x1024 60.5 to 81.3; 2048x512x1024 58.9 to 78.4; 2048x2048x512 LoFi 122.4 to 147.4. HiFi4 and DRAM unchanged (power or DRAM bound). Single runs: sharded within 0.2%; DRAM +0.5% to +0.8% in the mean of 5 rounds, inside the noise |
| O32 | Unsharded plan choice follows K and fidelity (H82, H83): the plan that fits while its read cost is within a limit that rises with the FPU work per tile, or with over twice the cores; for N of 1536 the 64-core plan with regions up to 4 tiles tall or from K times phases of 2048 | DRAM, 173 measured cases, 71 changed: geomean +4.0% over all, +10.8% median for thin shapes changed, 3 slower by up to 3.9%. 320x4096x256 HiFi4 9.8 to 19.5; 1536x1536x512 HiFi4 35.7 to 42.1; 1536x1536x1024 HiFi2 55.5 to 62.1; 256x4096x1024 HiFi2 26.1 to 31.4; 512x4096x256 HiFi2 24.1 to 26.3. Within 0.16% of the better plan on average, 4.7% at worst. 14 more changed cases checked: +4% to +30%, one -1% |

## 4. Tried or analysed, and dropped

| # | Idea | Result | Evidence |
|---|---|---|---|
| N1 | Reuse without early bank release (both banks freed at step end) | kernel 91 / 83 / 61% (HiFi4 / HiFi2 / LoFi) vs 99.5 / 99.0 / 78 | measured |
| N2 | Reuse with A slabs kept instead of B | LoFi kernel 71.8% vs 78.0% | measured |
| N3 | Loopback multicast with staging semaphores | worked; core owning both strips ended about 1000 cycles late | measured; replaced by O8 |
| N4 | Output CB index 2 instead of 16 | 50 cycles slower in total | measured (H19) |
| N5 | Sender sends first packet before bookkeeping | 0 to 20 cycles, within noise | measured; kept, harmless |
| N6 | HiFi4 with float32 Dst | wrong elements (H1) | measured |
| N7 | Fifth address-mode slot for the tail | not addressable (H6) | B7 |
| N8 | Tail for LoFi with a BF16 operand | slab loads already the limit; about +76 cycles per step | estimate; disabled in `_tail_steps` |
| N9 | Run both unpackers in parallel | no gain: shared 64 B/cycle | ISA doc (H9) |
| N10 | Smaller first chunk, or a count after half a chunk | no gain: the first k step needs the whole k tile | analysis, not measured |
| N11 | Lay A out so a slab is one contiguous read | needs a different tensor format | analysis |
| N12 | Combo-by-combo tail (all four combos staggered) | 4 Src rows per MVMUL: unpack-bound | estimate |
| N13 | Simple "Dst plus small addend" probes for H1 | do not trigger it | measured |
| N14 | Narrow regions: part of the B strip as a second multicast on NoC 0 | unsafe: it meets the A multicast at every core (H30) | ISA doc; not built |
| N15 | Same, on multicast channel 5 | unsafe: dispatch uses it; a queued program can hang the NoC (H29, H31) | ISA doc and source; not built |
| N16 | Relay: B senders start only after their own first A chunk arrived | slower: BFP8 LoFi 179.5 vs 185.4 | measured; removed |
| N17 | Relay: chain with stateful writes and inline count instead of full calls | no change: 185.4 vs 185.0; hop time is link share, not RISC time (H34) | measured; kept, no staging word needed |
| N18 | Relay for cases that were not delivery-bound | slower: BFP8 HiFi2 -6%, BF16 HiFi4 -5% (chain start lag) | measured; relay is opt-in |
| N21 | DRAM output tiles sent bank by bank, all cores at once | no change: write still 15K cycles; the loss is blocked links, not idle banks | measured; the order is kept for O21 |
| N22 | All DRAM reads on NoC 0 | partial: 1024^3 LoFi 52.9K to 48.8K cycles; capped near 130 B/cycle (H40) | measured; replaced by O18, O19 |
| N23 | Tuning the NoC split per strip in eighths | flat: within 3% for all splits tried on 1024^3 | measured; rule of O19 kept |
| N24 | Keeping two chunks on their way instead of one | no gain by itself; kept: it lets the multicast go first | measured |
| N25 | `-Os` or `-Oz` for the NCRISC mover kernel | larger kernel, 2% to 5% slower (H47) | measured |
| N26 | DRAM output: one writer per grid column | no gain: 16 B/cycle per writer, 128 in total (H48) | measured |
| N27 | DRAM output: 4 unicast channels with all 64 cores writing at once | much worse: 1024^3 LoFi 44.4K to 56.9K cycles | measured |
| N28 | DRAM output: 3, 4 or 8 writers per column | 2 is best; more is slower | measured |
| N29 | DRAM output: one write turn per bank, passed around all cores (12 counters in 3 semaphores) | slower: 1024^3 LoFi 51.3 to 38.0, 2048x2048x512 LoFi 54.7 to 31.4; the turn moves 3x too slowly (H51) | measured, 11 cases; removed |
| N30 | Same with 2 to 6 turns per bank | equal at best (51.6 vs 51.3 at 5), 3% to 7% slower on three other cases | measured; removed; the write is at the bank rate already (H52) |
| N31 | L1 interleaved output in pack order instead of bank order with a rotated start | within 3% either way | measured; left as is |
| N32 | Tall regions on DRAM: A multicast on NoC 1 (read on NoC 0), kernels and RISCs swapped, writer moved into the A kernel | +11% to +20% for single-block regions, -7% with several blocks (H55); O23 beats it: 46.6 vs 40.7 at HiFi2 | measured, 12 shapes; removed. HiFi4 alone was 4% better with it (39.4 vs 37.9) |
| N33 | Both together: one-row-pair blocks and the swap | worse than O23 alone: HiFi2 43.5 vs 47.2, HiFi4 35.7 vs 37.9 | measured |
| N34 | Stream blocks of 2 row pairs | between the two at LoFi and HiFi2, worst at HiFi4 on DRAM (32.4) | measured |
| N35 | Wide regions: blocks of one column pair instead of four | DRAM much worse: 512x2048x1024 HiFi2 45.4 to 33.6; sharded within 1%; sharded BFP8 LoFi +3% (160.6 to 166.0) | measured; a block needs its whole share of B from its first k step |
| N36 | DRAM reads of several tiles per request, strip memory in bank order | no gain possible: the rate does not depend on the request size (H56) | probe; not built |
| N37 | Two or four writers per column for small blocks | no better than no turns | measured (H63) |
| N38 | Plan choice by read cost alone (tiles read + 12 x largest strip) | picks plans that do not fit over fitting ones (4096x512x256), which removes sharding there; among fitting plans it cannot tell 16 cores from 64 | sweep scores: 0.953 of best; replaced by O26 |
| N39 | Plan choice: any fitting plan first, whatever its core count | 2048x256x512 on 8 cores: 6.9 vs 17.8 | measured; the factor-of-two rule of O26 fixes it |
| N40 | Regions of any width for unsharded operands too | N of 1536 on DRAM: -12% to -24% (H67) | measured; O28 instead |
| N41 | A plan that does not fit needs three times the cores (was two) | 5 thin shapes on DRAM: 2 faster by 19% to 37%, 3 slower by 5% to 43% (H68) | measured; kept at two |
| N42 | Unsharded: the wider plan whenever no narrow plan fits, with no cost check | M of 256, N of 2560 to 4096: -14% to -37% at HiFi2 (H71) | measured; read cost check of O28 instead |
| N43 | The start column block as a plain constant 0 in the fully sharded build, and its argument passed to every kernel | sharded 1024x1024x1024 LoFi 14,007 to 14,073 cycles, others +70 to +110 (H77, H78) | measured; a zero type, and the argument only for kernels that read it |
| N44 | The read cost limit of H82 falling below 0.87 for K under 256 | K of 64 and 128: the plan that fits wins or ties at read cost 0.55 to 0.84 | measured, 24 cases; the limit stays at 0.87 |
| N45 | One rule for both plan choices of O32 (the read cost limit also for N of 1536) | N of 1536: up to 9.5% slower than the 48-core plan (1536x1536x256 HiFi4) | measured; H83's own rule instead |
| N20 | MOP expander for the reuse and tail math, or for unpack | no gain expected: the FPU is already fed 98.4% to 99.5% of cycles; both expanders emit 1 instruction per cycle; a MOP adds a 1-cycle exit penalty; stream (MOP) is not ahead of reuse (pushes): 98.8% vs 99.0% HiFi2 | ISA `MOPExpander.md`, `REPLAY.md`; kernel-alone numbers; not built |
| N19 | Relay: fan-out at the chain owner, or two chains per row | owner would send 2x: over its RISC and link budget at LoFi | estimate; not built |

## 5. Open ideas

| # | Idea | Expected | Status |
|---|---|---|---|
| P1 | Relay: uneven B halves (5 + 3 tiles) to balance the two NoCs | BF16: 400 to about 330 cycles per k tile | estimate; ttnn shards must be equal |
| P9 | Relay: shorter chain lag (now 1.9K to 2.6K cycles at the last core) | up to the +36% ceiling for BFP8 LoFi (H33); now +16% | open; see N16, N19 |
| P10 | Relay for tall regions (A the large strip) | mirror of O16 | not built |
| P11 | Early pack for stream blocks (2x8 tiles: 571 cycles of pack after the last MVMUL) | about 280 cycles per block; 1.5% to 3% on 512x2048x1024 | estimate |
| P12 | Find the cause of the operand waits at HiFi2 BF16 (about 400 of 18.2K cycles) | up to 2% | not investigated |
| P16 | Writer that starts a block's output before its kernel has moved the whole strip (H55) | wide regions with several column blocks; not estimated | not built; needs a non-blocking writer |
| P17 | Wide regions, sharded BFP8 LoFi: blocks of one column pair | +3% (N35), but -26% on DRAM: the choice would depend on placement | measured both; not built |
| P18 | Relay mode with unsharded output: the last row's writer runs on NoC 0 | DRAM takes writes there at a third of the rate | read from the code; not measured |
| P19 | DRAM write turns for small blocks when a region has many of them | 4096x512x256 HiFi4: 46K with turns vs 52K without (9% faster before commit `65f2b94f55b`); other small-block shapes lose 7% to 11% with turns | measured; no rule found that separates them |
| P20 | Unsharded shapes whose narrow regions cannot fit the grid (very thin N with large M, or the reverse) | uneven run time (H66); all of them can now be sharded (O29) | measured |
| P24 | Check list of shapes where an earlier version or a forced plan beat the code in use: P19, and 2048x128x512 HiFi4 (16% faster before `65f2b94f55b`, on a plan that varies 30% between runs) | plan or turn choices on DRAM; the kernels are the same. No sharded case and no README result was faster in any earlier commit (74 cells, 13 commits) | measured; re-measure these first after any planner change |
| P25 | Find why the 64-core plan for N of 1536 is slower at HiFi3 than at HiFi4 (H84) | the plan would then win at K of 512 for LoFi to HiFi3 too: up to 17% | not tried |
| P14 | DRAM inputs: smaller NCRISC kernel (now 4.4 KB against 1.8 KB sharded) | about 450 cycles of start-up | measured cost (H45); no idea yet |
| P15 | Close the gap to the pure read rate: R16 reads at 150 to 180 B/cycle, the probe at 213 on the same cores (H60) | up to 15% of the input time, about 5% to 8% of the total on DRAM | measured gap; cause not split between multicast traffic and chunk order |
| P3 | A owners on the column that gets the go signal first | about 1% | estimate; needs a sender inside its rectangle |
| P4 | Finish one combo of the second row pair early | about 100 cycles per block | estimate |
| P5 | Pack overlap for float32 Dst blocks | not estimated | - |
| P6 | BFP4 operands, BFP8 output | not estimated | - |
| P8 | Report H5 (doc says one instruction after `WRCFG`) | - | not reported |

## 6. Method rules

- Use new operand data in every run, or the poison test: same data hides early reads (H20).
- After a planner or kernel change, run a grid of shapes: a class no test names can be wrong (B16).
- Compare against stock's best config on L1, in `perf/compare_stock.py` (B8).
- Time zones from each core's own go signal; the earliest core shifts otherwise.
- Remove probe zones before timing: each costs 20 to 40 cycles (H25).
- After a hang: save triage, check no process holds the device, then reset.
- A wrong result without a hang can also leave device state behind (B6).
- LoFi must stay bit-equal to stock on the same tensors (H24): cheapest full check.
- Debug probes that worked: identity operand; per-k-step least-squares fit of each output tile.
- Profiler figures are single runs at 1000 MHz. Quote sustained figures from `perf/soak.py`, for stock too (H74, H75, H80).
