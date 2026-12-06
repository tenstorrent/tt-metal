# R16 matmul: findings log

Bugs, hardware behaviour, optimizations that worked and optimizations that did not.
Wormhole B0, n150, 64 cores. Numbers are TFLOP/s or cycles at 1 GHz unless said otherwise.

**Rule: every new bug, every optimization tried (kept or dropped) gets a row here.**

- State the evidence: measured, from the ISA doc, or estimate.
- A dropped idea needs its number or its reason. "Did not help" is not enough.
- Last update: 2026-12-05. Relay mode (O16) is newer than commit `77144ed3b6a`.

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

- Not verified: stock PCC differs between a sharded BFP8 tensor and its DRAM copy.
- H32 is a residual risk for the chunk count: it follows the data on the same channel, which
  orders each 16-byte stream but not one against the other. The first read of a chunk comes
  at least 100 cycles after the count; no early read has been seen since B3.
- Not analysed for every layout: the read path with a strip group cut into several rectangles
  puts several multicast senders on one NoC. Their trees were disjoint in the shapes tested.
- Not tested: sustained full-rate load on 64 cores (di/dt); short runs pass.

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
| N19 | Relay: fan-out at the chain owner, or two chains per row | owner would send 2x: over its RISC and link budget at LoFi | estimate; not built |

## 5. Open ideas

| # | Idea | Expected | Status |
|---|---|---|---|
| P1 | Relay: uneven B halves (5 + 3 tiles) to balance the two NoCs | BF16: 400 to about 330 cycles per k tile | estimate; ttnn shards must be equal |
| P9 | Relay: shorter chain lag (now 1.9K to 2.6K cycles at the last core) | up to the +36% ceiling for BFP8 LoFi (H33); now +16% | open; see N16, N19 |
| P10 | Relay for tall regions (A the large strip) | mirror of O16 | not built |
| P2 | DRAM inputs: read on one NoC while multicasting on the other | unknown; 512x2048x1024 BF16 is 0.90x stock on DRAM | not profiled |
| P3 | A owners on the column that gets the go signal first | about 1% | estimate; needs a sender inside its rectangle |
| P4 | Finish one combo of the second row pair early | about 100 cycles per block | estimate |
| P5 | Pack overlap for float32 Dst blocks | not estimated | - |
| P6 | BFP4 operands, BFP8 output | not estimated | - |
| P7 | Sustained 64-core load test | - | not run |
| P8 | Report H5 (doc says one instruction after `WRCFG`) | - | not reported |

## 6. Method rules

- Use new operand data in every run, or the poison test: same data hides early reads (H20).
- Compare against stock's best config on L1, in `perf/compare_stock.py` (B8).
- Time zones from each core's own go signal; the earliest core shifts otherwise.
- Remove probe zones before timing: each costs 20 to 40 cycles (H25).
- After a hang: save triage, check no process holds the device, then reset.
- A wrong result without a hang can also leave device state behind (B6).
- LoFi must stay bit-equal to stock on the same tensors (H24): cheapest full check.
- Debug probes that worked: identity operand; per-k-step least-squares fit of each output tile.
