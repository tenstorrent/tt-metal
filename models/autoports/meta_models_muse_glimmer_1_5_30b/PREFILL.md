# Prefill

Status: the served version is tt/prefill.py, the ring version (section "Design"): traces, buckets of 128, 256 and 512
tokens, the last hidden row for decode's head; attention at HiFi3, feed-forward at HiFi2. It replaced the multicast version
(last commit with it: f883f2d7c6f), whose measurements are under "Multicast version" at the end. Goals still missed: 128 tokens
below 20 ms, 32768 below 2.5 s. Times in "us" from kernel stamps are cycles / 1350 MHz.

## Before and after the change (measured, snapshot f883f2d7c6f, `tests/test_prefill_serve.py`)

Traced wall time from tokens to the hidden row on the device, no head, ms; median of 5 up to 512 tokens, one run above. Clock:
mean AICLK of the four chips (range over the chips) while 32768-token prompts run back to back (tools/clocks.py).

| tokens | multicast (before) | ring, attention HiFi3 (now) | ring, HiFi2 (not used) |
|---|---|---|---|
| 128 | 35.6 | 23.0 | 22.8 |
| 512 | 92.1 | 58.9 | 58.0 |
| 4096 | 758 | 505 | 487 |
| 32768 | 6690 | 4577 | 4376 |
| clock, MHz | 1280 (1251-1298) | 1043 (1005-1063) | 1061 (1011-1083) |

Through tt/generator.py, 128 tokens to the first token: 37.2-38.8 ms before, 24.6-24.8 now. The ring runs at a 19 % lower clock
than multicast at the same mean board power (about 130 W), so the power limit probably holds it back (not proven).

## All lengths, and the gap by part (`tests/test_prefill_long.py`, `test_prefill_serve.py`, 05ccfcd0c44 with `PF_SCT=2`)

Prefill alone (no decode lanes, no head), traced, cold prompt, at the served L1 limit (24 / 15 / 8 weight slots), short exp, score sections of 2
tiles = the defaults. FPU floor: attention's matmuls at HiFi3, feed-forward at HiFi2, 110 cores at 1350 MHz.

| tokens | seconds | clock, MHz | FPU floor, s | FPU utilization at 1350 MHz | at the measured clock |
|---|---|---|---|---|---|
| 128 | 0.0238 (median of 5, fastest 0.0226) | not sampled | 0.0058; DRAM floor 0.0132 | 24 % | |
| 4096 | 0.497 | not sampled | 0.193 | 39 % | |
| 32768 | 4.38 | 1014 | 1.68 | 38 % | 51 % |
| 131072 | 22.3-22.4 | 1030-1037 | 8.42 | 38 % | 49 % |
| 1048576 | 440 (estimate, too low: see below) | 1254 | 193.7 | 44 % | 47 % |

1048576 is integrated from bursts of eight 512-token chunks at 17 starts; the same method gives 22.4 s at 131072. **It does not hold at 1M** (2026-12-27): with today's defaults it gave 391 s at 1233 MHz; the whole prompt from start to end takes 513 and 518 s
at 991 and 986 MHz, and the same bursts right after that, behind the cache those runs had written, 516 s at 988 MHz. The bursts of the estimate had read a cache of zeros, which takes less power, and power sets the clock (below, "Behind real keys and values").
Every estimate at 1048576 in this file is of that kind: compare them with each other in cycles, not with a served prompt. In the build served before the ring of 6
blocks, short exp and half sections (79feb21b193): 0.0230 / 0.505 / 4.58 / 24.1-24.3 / 619 s.

Parts, time / own floor, seconds at 1350 MHz: stage stamps of a 4-layer program (3 sliding layers, 1 global), one run, times 13, interpolated over
six starts. Floor = the part's tile matmuls on 110 cores, "-" where a part has none and should be hidden completely.

| part | 4096 | 32768 | 131072 | 1048576 |
|---|---|---|---|---|
| global attention | 0.010 / 0.002 | 0.33 / 0.14 | 4.87 / 2.26 | 305 / 144 |
| sliding attention | 0.020 / 0.005 | 0.19 / 0.05 | 0.86 / 0.21 | 6.8 / 1.7 |
| q, k, v, gate columns | 0.040 / 0.032 | 0.32 / 0.26 | 1.26 / 1.03 | 10.0 / 8.2 |
| scatter to the attention cores | 0.034 / - | 0.22 / - | 0.58 / - | 5.4 / - |
| o | 0.026 / 0.014 | 0.22 / 0.11 | 0.93 / 0.46 | 7.5 / 3.7 |
| gate, up | 0.111 / 0.093 | 0.88 / 0.74 | 3.49 / 2.98 | 28.3 / 23.8 |
| down | 0.089 / 0.047 | 0.71 / 0.37 | 2.84 / 1.49 | 23.4 / 11.9 |
| norms, waits for the all-reduce | 0.056 / - | 0.38 / - | 1.31 / - | 10.6 / - |
| sum at 1350 MHz | 0.385 | 3.26 | 16.1 | 397 |
| sum at the measured clock | 0.51 (at 1014) | 4.34 | 21.0 | 427 |
| measured | 0.497 | 4.38 | 22.3 | 440 |

128 tokens (bucket 1x1, start 0; ms at 1350 MHz). Here the DRAM binds, not the FPU; the weight ring fills during the waits, so a part can
take less than its own DRAM time and only the sum has a floor.

| part | time | FPU | DRAM |
|---|---|---|---|
| norms, waits for the all-reduce | 6.0 | - | - |
| gate, up | 6.0 | 2.9 | 7.2 |
| down | 4.6 | 1.5 | 3.6 |
| q, k, v, gate columns | 1.2 | 1.0 | 1.7 |
| o | 0.9 | 0.45 | 0.7 |
| attention (sliding 0.4, global 0.1), scatter 0.2 | 0.8 | 0.0 | 0.0 |
| sum | 19.6 | 5.8 | 13.2 |
| measured | 23.8 | | |

The 4 ms between the sum and the measured time: start of the program, clock below 1350, not split.

One run per stage table: the scatter and the waits at start 0 came out at 4.4 and 6.9 ms per 512 tokens, 1.2 and 4.6 in the older run with one more weight slot,
and the layers of the full program take more cycles than those of the 4-layer one (`gaps`: 965-1165 us per layer at start 0 against about 850, falling
from the first layer to the last). Not explained. No time is lost between chunks as far as `gaps` shows: the last chunk's own cycles, 80 M, exceed
wall time times the sampled clock, 64 M, so either that chunk or the sampled clock is not typical.

### What each remaining idea can gain at most

Seconds at 1350 MHz: the part's time minus its floor on the cores that do it (104 for the matmuls with weights, 96 for the attention). Upper
bounds, not forecasts. At short starts the power limit cuts them further (see Clock).

| idea | 4096 | 32768 | 131072 | 1048576 |
|---|---|---|---|---|
| global attention at its FPU floor | 0.007 | 0.17 | 2.3 | 140 |
| sliding attention at its floor | 0.014 | 0.13 | 0.62 | 4.9 |
| norms and all-reduce waits hidden completely | 0.056 | 0.38 | 1.3 | 10.6 |
| down at its floor | 0.039 | 0.32 | 1.3 | 10.8 |
| scatter hidden completely | 0.034 | 0.22 | 0.58 | 5.4 |
| o at its floor | 0.011 | 0.10 | 0.45 | 3.6 |
| gate, up at the floor | 0.013 | 0.09 | 0.33 | 3.1 |
| q, k, v, gate columns at the floor | 0.006 | 0.04 | 0.17 | 1.2 |

One chunk behind a cached prefix (agent turns), traced, median of 9 from an idle device, ms; floor = max(FPU at 1350 MHz, DRAM). Short exp,
served L1 limit, score sections still of 4 tiles (095cfb22727); not repeated with 2.

| start | 256 tokens | floor | 512 tokens | floor |
|---|---|---|---|---|
| 0 | 34.6 | 13.2 | 59.6 | 23.4 |
| 4096 | 36.8 | 13.3 | 64.8 | 24.7 |
| 32768 | 39.6 | 14.3 | 70.4 | 28.5 |
| 131072 | 56.4 | 20.9 | 100.5 | 41.8 |
| end of 1048576 | 195.9 | 82.5 | 376.9 | 165.1 |

## Attention at late starts: what binds (`tests/test_prefill_attend.py`)

Global attention stage of layer 3, one half-chunk of 256 tokens at start 1048064 (8188 KV blocks), ms at 1350 MHz. FPU floor
5.4 on 110 cores, 6.2 on the 96 that do it. KV reads: 285 MB, 0.56 at 510 GB/s.

| ablation (8538636aecd) | ms |
|---|---|
| as built | 18.85 |
| without exp | 12.03 |
| without exp and scores | 9.96 |
| without exp, value sums, row sums | 9.94 |
| without any compute, blocks still waited for one by one | 9.73 |
| blocks only received | 9.57 |

The broadcast alone takes half of the time: one core sends 34816 B per 1577 cycles, 30 GB/s, where a NoC link carries 64 B per
cycle (544 cycles). The rest adds to it instead of hiding under it. My first guess, that the exp alone was the limit, was wrong.

Second ablation (1b1225a6266), same unit:

| variant | ms | only receiving, ms |
|---|---|---|
| KV ring of 4 blocks (as built) | 18.86 | 9.57 |
| compute alone, blocks not sent | 16.89 | |
| ring of 6 blocks | 16.89 | |
| ring of 8 blocks | 16.89 | |
| ring of 4, up to 2 blocks per multicast chain | 19.67 | 7.09 |
| ring of 8, up to 4 blocks per chain | 16.90 | 5.82 |
| compute alone, cubic exp | 13.98 | |
| ring of 8, chains of 4, cubic exp | 13.99 | |

With 6 blocks in the ring the broadcast hides completely under the compute. Three cores share the blocks of a head, and with 4
blocks they waited for each other. After that the compute binds: 4177 cycles per KV block and tile row of a core, of which the
FPU needs 1600 (scores 768, value sums 768, row sums 64).

Bounds, written before building. E = exp and pack of a row's 4 tiles on the pack thread: about 1700 cycles with the cubic exp (12
instructions x 128 vectors + packs). DEST has two banks, so an E can hide one matmul section, not both.

| idea | bound, ms (from 18.86) |
|---|---|
| ring of 6 blocks | 16.9 (measured) |
| + cubic exp | 14.0 (measured, compute alone) |
| + a row's value sums start while the exp of the next row runs | about 11 (E + one matmul + row sums + inits: 2700 cycles) |
| reads shared by 512 tokens | nothing more: the transport is hidden once the ring has 6 blocks |
| faster broadcast (chains) | nothing more, same reason |
| exp free, everything on the FPU | 6.5 (1600 cycles) |

Built (512ad1b335b), same unit, ms:

| start | before | ring of 6 + overlap (default) | + cubic exp (not used, see below) |
|---|---|---|---|
| 131072 | 2.37 | 1.89 | 1.53 |
| 1048064 | 18.86 | 14.97 | 12.09 |

The cubic version takes 2989 cycles per block and row where the bound said 2700. Four rows per core (512 tokens in one piece, one
KV pass) gave 12.3 to 12.8 with a ring of 4 and has L1 for only 4 weight slots: dropped. Chains of blocks: no gain, dropped.

Ring and overlap do not change a bit: the 14 texts' hidden states equal those of the accepted build, and so do the checksums of
full prefills of 4796, 33468 and 131772 tokens (last hidden state; K, V of the last 700 tokens in 8 layers).
`tests/test_prefill_suffix.py`: a suffix behind a cached prefix of 4096, 32768 or 131072 tokens gives the bits of the full
prefill, in chunks of 512, 256 and 128, from starts that are no multiple of 512, in other blocks, and with another request between
or in the same call. Passes in the accepted build, in the new one, and with the cubic exp.

The cubic exp misses the bound and is not used (measured 512ad1b335b with `PF_EXP=1`; removed since). KL mean / p95 / top-1 %:

| | accepted build | cubic exp |
|---|---|---|
| long text, 32768 tokens, 2080 positions (decides) | 0.00135 / 0.00551 / 99.09 | 0.00143 / 0.00582 / 98.94: missed |
| 14 texts | 0.00260 / 0.00629 / 98.65 | 0.00272 / 0.00637 / 98.90 |

Its times: 131072 tokens 22.7 s (1034 MHz), 1048576 458 s (estimate, 1264 MHz), no gain at 32768 (4.55-4.59 s, about 994 MHz).

Next, same bits. The exp in use is the in-tree bf16 one (`exp_21f`: `exp_packthread_tile` with is_fp32_dest_acc_en = false), 16
instructions per vector plus latency stalls; "exact exp" in this file means that one. Four of the 16 only clamp x / ln2 + 127 to
0..255. |q| <= 3.87 and |k| <= sqrt(128), so |x| <= 43.8 and the clamps never act. Without them and with two vectors interleaved it
is 12 instructions (masked tokens: next paragraph), as many as the cubic exp, so the bound is the cubic exp's measured time: 12.1 ms from 15.0 at 1048064, 1.53
from 1.89 at 131072. Built behind `PF_EXP=1`; a numpy model of both bodies agrees on 20 million inputs.

On the device (595defa5c5b, `PF_EXP=1`): 12.08 ms from 14.98 at 1048064, 1.53 from 1.89 at 131072. Same bits as the exp in use: the
checksums of full prefills of 4796, 33468 and 131772 tokens (last hidden state; K, V of the suffix in 8 layers), and
`test_prefill_suffix.py` and `test_prefill_stale.py` pass.
On by default since then (`PF_EXP=0`: the in-tree form), after these with the served L1 limit (095cfb22727, 24 / 15 / 8 weight slots): the 14 texts'
9216 hidden states and the checksums at 4796 and 33468 tokens equal bit for bit, test_generator passes (14 of 14 sure first tokens).

| served L1 limit, ms | 128 | 256 | 512 | 4096 | 32768 | 32768 back to back | clock, MHz |
|---|---|---|---|---|---|---|---|
| in-tree exp | 24.5 | 36.0 | 63.2 | 523 | 4569 | 4557 | 1017 |
| short exp | 25.5 | 34.4 | 60.6 | 510 | 4418 | 4415 | 1022 |
| in-tree exp, old limit (24 / 16 / 9 slots, 595defa5c5b) | 23.6 | 34.0 | 60.1 | 500 | 4413 | 4444 | 1037 |

One run each (medians of 5 up to 512 tokens, one prompt at 4096 and 32768), so differences of 1 ms at 128 tokens mean nothing.

Scores of tokens that are masked afterwards, and what their K holds. Later tokens of a row's own block, padding included: every
row of a call is rounded up to whole blocks, all 128 K rows of a block are computed in the same chunk (padding is token 0), and the
broadcaster reads the block only after all 8 K / V cores have finished their DRAM writes. Tokens before the sliding window: real
ones. Earlier blocks: complete, since a start is a multiple of 128 (asserted; generator_vllm.py rounds a start inside a block down
and computes that block again). So no score meets old contents, provided the caller's prefix is valid.
`tests/test_prefill_stale.py` fills every K, V outside the prefix with +-1e30 and compares bits:
passes with both exps (595defa5c5b), for a full prefill and for a suffix from token 4133 in chunks of 512, 256 and 128; the control sees the values.

### From 2988 to 1600 cycles per block and row: bounds, written before building

Model of one block with two rows (S scores 768, E exp on the pack thread, V value sums 768, W row sums 64 cycles per row): S, then E
over S, E over V, V, 2 W, plus a rest. The two exps measured fix its numbers: 12 cycles per vector for the short exp and 17.6 for the
in-tree one, and a rest of 1240 cycles per block for packs, inits, format changes and waits. 

Correction (1b64942970f): this table leaves out the transport. Blocks only received, with no compute, already take 2350 cycles per
row of a core (9.50 ms at 1048064), so no idea below gets under 2350 (253 s at 1048576, 4.04 at 131072) unless the broadcast gets faster
too. Measured then: chains of up to 4 blocks in a ring of 8 receive in 5.82 ms (1440 cycles). Ablation with the short exp and the
transport on, cycles per row: everything 2987, without exp 2410, without scores 2507, without value sums 2700, without row sums 2805,
exp alone 2394, nothing but packs 2380, blocks only received 2350. All but the first are near the transport's floor, so they do not
split the compute.

Compute alone (no block is sent; 1b64942970f), cycles per row: everything 2982, in-tree exp 3700, without exp 2045, without scores 2471,
without value sums 2691, without row sums 2798, exp alone 2076, packs and inits alone 558, loop alone 68. So:
- the FPU side alone (products, packs, inits) takes 2045 for 1600 cycles of products: no room for a stall between MVMULs;
- the exp side alone takes 2076 = 1518 (12.0 per vector minus what hides) + 558. The two sides overlap by about 560 of 2000;
- idea a is worth 512 cycles if nothing else changes: 2470, or 2350 at best with today's transport. Row sums cost 184 for 64 of products.

| idea, same bits | cycles per row | global attention at 1048576, s | at 131072, s |
|---|---|---|---|
| now, short exp | 2988 | 322 | 5.14 |
| a: exp in 8 issue slots instead of 12 (SFPLOADMACRO carries one MAD, one simple operation, the rounding and the store) | 2476 | 267 | 4.26 |
| b: scores and exp in halves of 2 tiles, value sums carried over to the next block, so that each exp half hides an FPU section | 2604 | 281 | 4.48 |
| a + b | 2348 | 253 | 4.04 |
| c: half of the rest gone | 2678 | 289 | 4.61 |
| a + b + c | 2038 | 220 | 3.51 |
| FPU alone | 1600 | 173 | 2.75 |

b, the simple half of it, written before building: scores and exp in sections of 2 tiles (`PF_SCT=2`), order within a block unchanged. Exposed
at a block's start are then 384 cycles of scores instead of 768: 192 cycles per row, 2982 -> 2790 (compute alone), 322 -> 301 s at
1048576. Same products in the same order, so the same bits. a: below, "The exp in 8 issue slots".

Measured (05ccfcd0c44), cycles per block and row at 1048064, and ms per 256 tokens there and at 131072:

| score tiles per section | cycles, with transport | compute alone | ms at 1048064 | ms at 131072 |
|---|---|---|---|---|
| 4 (before) | 2991 | 2985 | 12.10 | 1.529 |
| 2 | 2816 | 2810 | 11.39 | 1.442 |
| 1 | 2873 | 2866 | 11.62 | 1.471 |

2 tiles: 175 cycles gained where 192 were expected, 6 %. The checksums at 4796 and 33468 tokens and `test_prefill_suffix.py` are bit-equal.
The default since then (`PF_SCT=4`: as before): the 14 texts are bit-equal too and test_generator passes (14 of 14).

Totals with the short exp and 4 tiles, served L1 limit (095cfb22727): 131072 tokens in 22.34 and 22.46 s at 1045 MHz (24.1-24.3 before), FPU
utilization 37.6 % at 1350 MHz, 48.5 % at the measured clock.

#### The exp in 8 issue slots (`PF_EXP=2`) and KV chains (`PF_CHAIN=3`): the default since 2026-12-26

Schedule: 12 operations per vector, 8 slots. Two vectors share a loop of 16 slots; per pair 4 SFPLOADMACROs carry the exponent, shift, polynomial and
rounding operations and the stores (table in kernels/prefill/score_exp.hpp). Found by a constraint solver over slots, registers and macro
assignments with the rules of tt-isa-documentation: one vector per 8 slots has no solution, two per 16 have one with 6 registers, so
no constant of the math thread is touched. (I had put this at 9 slots for a while: SETEXP does read the register a macro loads,
but it can stay outside the macros.) The loop runs across faces and tiles, 16 slots of run-out per section.

Host check, tests/host/score_exp_sim.cpp: a cycle model of the SFPU that decodes the instruction words of both versions: 4.2 million scores
(every bf16 value and random fp32 values up to 43.8), same bits, with and without gaps in the issue; it stops on unit conflicts and
early reads, and does so for the wrong delays, registers and rows I tried. Cycles per vector in sections of 2 tiles: 8.27 against 12.00.
The model is only as good as the documentation: tests/test_prefill_exp.py asks the chip.

Expected, from 2816 cycles per row. The exp drops by 478 per row (4 x 32 x 3.73). A section of scores (384) stays hidden under an
exp half (529 + packing), but the exp of the last section no longer covers the first value sums (768), so about 400 of the 478 arrive:

| | cycles per row | global attention at 1048576, s | at 131072, s |
|---|---|---|---|
| now | 2816 | 305 | 4.87 |
| exp in 8 slots, compute alone | about 2420 | 262 | 4.2 |
| the same behind today's broadcast (2350) | 2420-2500 | 262-271 | 4.2-4.3 |
| exp in 8 slots and chains | about 2420 | 262 | 4.2 |

Chains: the broadcaster sends a block every 1567 cycles, 2350 per row of a core, mostly the barrier and the flag behind each block. One chain for
all blocks of a ring half that are ready (up to 3) needs no more L1 (ring of 6 as now). Interpolated between the earlier rings (4 with
chains of 2: about 1750, 8 with chains of 4: 1440): about 1600. Alone it gains nothing, as measured before; with the short exp gone it
removes the second limit. At 32768 tokens both together are worth about 0.05 s of 4.38, at 131072 about 0.8 of 22.3 at the measured clock.

Measured (2690d65a2d6), 2 score tiles per section, cycles per block and row at 1048064, and us per 256 tokens there and at 131072:

| | cycles | at 1048064 | at 131072 |
|---|---|---|---|
| before | 2818 | 11395 | 1439 |
| exp in 8 slots | 2486 | 10050 | 1276 |
| chains | 2815 | 11383 | 1440 |
| both | 2343 | 9472 | 1202 |
| exp in 8 slots, compute alone | 2337 | 9448 | 1189 |
| blocks only received / with chains | 2355 / 1534 | 9522 / 6203 | 1203 / 791 |

17 % less, where 2420 cycles (14 %) were expected; compute is the only limit again. One core: 9.42 cycles per vector in sections of 2 tiles against 13.47 and 19.2 for
the in-tree exp (loop start and end included), same bits on all four chips for every bf16 value up to 43.8 and 97000 random ones. Same bits too: the checksums at 4796, 33468
and 131772 tokens with every suffix case, stale KV, the 14 texts; test_generator and test_prefill_serve pass. 131072 tokens in 21.5 s (22.3 before), 32768 in 4.29 s (4.38).
The one-core test first failed because its math thread used the SFPU while the pack thread's exp still ran; the attention waits there (gate_sigmoid). Whoever adds an SFPU
operation of the math thread behind the exp needs packed() before it.

Weights read once per 512 tokens ("joint", test_prefill_power.py): 31.9 J per chunk against 30.4, so slower at the power limit. Dropped.

Carrying value sums over without the halves gives nothing: DEST has two banks, so an exp hides one FPU section wherever it stands.

Decode's stall does not occur here, by LLK's order and by the ablation above (2045 cycles without the exp): an MVMUL waits when it adds to the DEST rows of the one
before (8-row tiles meet the same rows every second MVMUL, decode's halves every fourth, which was enough). With 32-row tiles DEST
moves on by 8 rows each time and meets the same rows after 8. The other two decode gains do not carry over directly: the block
transport is already hidden, and inits are idea c.

## Design

One program per chip loops over all layers for a chunk. Buckets (R tile rows per core, half-chunks NH): 1x1, 2x1, 2x2 = 128,
256, 512 tokens. All traced.

- 104 matmul cores = 4 teams x 26 weight streams. A stream's tiles are read from DRAM once per half-chunk, by the first core
  of a chain of four (one core per team), and forwarded core to core. Same DRAM tensors as decode, no second copy.
- A team holds R tile rows of each half-chunk; core s holds 8 of the 208 residual columns (fp32).
- Matmuls: the 26 blocks of activations go round the team's ring by unicast; every core multiplies each block that passes with
  its own weight columns. The weight stream brings the K-tiles in the order in which that core meets the blocks. Gate and up
  share one pass.
- Two half-chunks are in flight: one half's all-reduce runs under the other half's matmuls.
- Norms: per-core sums of squares, reduced and multicast within the team.
- Attention: 24 cores of a team, three to a head; share q of a head takes the KV blocks with logical position % 3 == q. All KV,
  the chunk's own included, is written to DRAM first and comes back through one broadcaster core, so a resumed prefill runs
  the same arithmetic as a full one. The other two cores make K and V.
- All-reduce over the chips: bf16 reduce-scatter + all-gather through 4 fabric cores (2 links x 2 directions).
- Remaining cores: 4 fabric, 1 KV broadcaster, 1 unused.

| stage (per layer) | cores | tile matmuls per tile row | bytes from DRAM (bfp8) |
|---|---|---|---|
| q, k, v, gate columns | 96 | 14976 | 16.3 MB |
| attention | 96 (+ 1 broadcaster) | 64 per visible KV tile row | 34816 B per KV block |
| o_proj | 104 | 6656 | 7.2 MB |
| gate + up | 104 | 64896 | 70.6 MB |
| down | 104 | 32448 | 35.3 MB |
| 2 all-reduces | 4 fabric cores | - | - |

## Serving interface

`Prefill.warmup(trace)`, `submit(rows, last_row)`: see the docstrings. Checked by `tests/test_prefill_serve.py` and
`tests/test_generator.py`: traced and untraced runs, any chunking, and rows alone or together give the same bits. The rope
table for 1M positions takes 268 MB of DRAM per chip.

## The drafter's context (option `draft`; `tests/test_prefill_draft.py`, commit dfdc26802cf)

DFlash's drafter reads, at every prompt position, k and v of c = hidden_norm(fc(residual after layers 1, 13, 25, 37, 49)) in
each of its 5 layers (reference/DRAFTER.md). `Prefill(..., draft=draft_weights(mesh, cache) | {"cache": 5 x 2 KV tensors})`
fills them for all positions, through the target's physical blocks. Off by default; without it all kernels compile to the same
machine code as before (buckets 1x1 and 2x2 compared).

- The layers' program also writes the five residuals to DRAM as fp32 tiles. Only its data-movement kernel (dm.cpp) changes.
- A second program in the same trace (ctx_dm.cpp, ctx_compute.cpp) runs fc over the team ring, one tap after the other, summed
  in fp32. Chip q computes column pair q of each core's 8 columns, so an all-gather completes c. After the norm one ring pass
  makes k and v of all 5 layers: 20 streams with one KV head's k or v each. HiFi3, bfp8 weights (115 MB per chip, padded).

Measured on agent_requests (2083 tokens):

| check | result |
|---|---|
| K, V from the fp32 features against fp32, rel. error by layer | K 0.87-0.96 %, V 0.88-1.14 % (formats alone, CPU simulation: 0.84-0.93 %, 0.88-1.14 %) |
| K, V behind the layers against fp32 | K 10-14 %, V 17-21 %; median token 1.7-4.2 %, p99 52-98 % |
| target's hidden states (every 512-token chunk), K and V of 52 layers, with and without the option | same bits |
| buckets of 128, 256, 512; other blocks; two rows in a call | same bits |

Behind the layers the error is that of the target's own residual on the device: over positions 2048 to 2082 the taps are off by
0.7, 1.1, 4.3, 19 and 22 % after layers 1, 13, 25, 37, 49. A few tokens carry most of it. The long golden shows the same size at
the last layer, on the device and in the CPU control; this text has no such control, and the effect on acceptance is not measured.

Time, traced, option off and on in turn, median (minimum), ms. The clock moves with the load, so differences of 1-2 % are noise:

| tokens | off | on | added |
|---|---|---|---|
| 128 | 24.25 (21.97) | 24.75 (22.39) | 0.5 (0.4) |
| 256 | 34.22 (31.60) | 36.06 (31.70) | 1.9 (0.1) |
| 512 | 61.01 (57.31) | 61.58 (59.06) | 0.6 (1.8) |
| 4096 | 505.6 (495.5) | 512.6 (506.7) | 7.0 (11.2) |
| 32768 | 4559 (4547) | 4695 (4634) | 136 (88) |

The second program alone takes 0.30, 0.42 and 0.83 ms (stamps, at 1350 MHz) in the three buckets, so 6.6 ms per 4096 tokens.

DRAM with a pool of 1048576 tokens for target and drafter: 754 MB of 4247 free per bank (6.0 GB per chip), largest piece 729 MB.
Counted: both KV pools, target weights and head, embedding, the context's weights, the prefill's own tensors. Not counted: what
decode, the sampler and the drafter's own program allocate.

## Ring version: acceptance against the multicast version

Measured, commits d6471808165 to 60bd97f3657: test_prefill_serve.py passes (traced = untraced bits, chunks of 128 = 512, two
rows = alone, chips equal); buckets bit-identical (final x, KV of layers 0, 3, 51); 100 repeated chunks per bucket, 0 differ.
Traced wall time from tokens to the hidden row, ms (best of 5 up to 512 tokens, else one run; clock not sampled):

| tokens | multicast | ring, fast exp | ring, accurate exp |
|---|---|---|---|
| 128 | 35.3 | 22.5 | 21.7 |
| 256 | 48.5 | 31.0 | 30.7 |
| 512 | 88.5 | 54.2 | 54.6 |
| 4096 | 746 | 466 | 480 |
| 32768 | 6563 | 4188 | 4306 |

KL against fp32 (final norm and head on the host in fp32), mean / p95 / top-1:

| text | multicast | ring, fast exp | ring, accurate exp |
|---|---|---|---|
| short golden, 256 positions | 5.5e-4 / 2.1e-3 / 0.996 (rerun at R = 2) | 1.0e-3 / 1.7e-3 / 0.988 | 3.8e-4 / 1.5e-3 / 1.000 |
| long golden, last 512 of 3008 | 0.183 / 1.02 / 0.895 | 0.125-0.136 / 0.52-0.60 / 0.932 | 0.201 / 1.17 / 0.906 |
| 14 short texts, 5477 positions | 3.69e-3 / 8.13e-3 / 0.9883 | 3.03e-3 / 7.61e-3 / 0.9892 | 3.10e-3 / 7.86e-3 / 0.9879 |

The first bound was 4.6e-4 / 0.996 on the short and 0.183 on the long golden: the fast exp misses the short one, the accurate
exp the long one, multicast its own mean on the short one. The two texts rank the variants in opposite order. The ring was
promoted once with the fast exp (f0cf6315eb4) against that bound and taken back (10e08c99eda).

Variant and rule since then (the lead's decision, made before the runs it applies to): accurate exp, because it is closer to
fp32; the two golden texts are diagnostics. The ring replaces multicast if (a) on the 14 texts and (b) in
test_long_accuracy.py on long32k KL mean and p95 are at most 10 % above multicast's and top-1 at most 0.2 points below, and
(c) test_generator.py passes, resumed = full bit for bit, and K and V after 32768 tokens are no worse than multicast's per
layer. The ring at HiFi2 meets (a) with the numbers above (mean -16 %, p95 -3 %, top-1 -0.04 points).
Candidate, fixed before the runs: attention (q, k, v, gate columns, scores and values, o) at HiFi3, feed-forward at HiFi2; the
ring at HiFi2 runs along for comparison, HiFi3 everywhere only if the candidate misses the rule. Runs from snapshots of
7276fcdc7cd or later (prefill sources as in d4d273ecfd2).

(b), multicast, written down before any run of the ring (test_long_accuracy.py, long32k, prefill + decode, 7276fcdc7cd):

| positions | n | KL mean | KL p95 | KL max | top-1 % |
|---|---|---|---|---|---|
| 8853.. | 703 | 0.00075 | 0.00429 | 0.029 | 99.29 |
| 17069.. | 636 | 0.00115 | 0.00457 | 0.039 | 98.58 |
| 32768.. | 741 | 0.00249 | 0.01227 | 0.250 | 98.11 |
| all | 2080 | 0.00149 | 0.00659 | 0.250 | 98.65 |

Limits from it: KL mean <= 0.00164, p95 <= 0.00725, top-1 >= 98.45.

Results (KL mean / p95 / top-1 %). The ring with HiFi3 attention meets every condition and replaced multicast:

| condition | multicast | limit | ring, attention HiFi3 | ring, HiFi2 |
|---|---|---|---|---|
| (a) 14 short texts, 5477 positions | 0.00369 / 0.00813 / 98.83 | 0.00406 / 0.00894 / 98.63 | 0.00260 / 0.00629 / 98.65 | 0.00310 / 0.00786 / 98.79 |
| (b) long32k, 2080 positions | 0.00149 / 0.00659 / 98.65 | 0.00164 / 0.00725 / 98.45 | 0.00135 / 0.00551 / 99.09 | 0.00161 / 0.00633 / 98.85 |
| (c) test_generator.py | pass | pass | pass | not run |
| (c) resumed = full, bit for bit | yes | yes | yes | yes |
| (c) K, V after 32768 tokens, layers worse than multicast | - | 0 of 52 | 0 of 52 (error 11-12 % lower on average) | 19-22 of 52 |

Close to a limit: top-1 in (a), 10 positions fewer than multicast where 10.95 are allowed. Diagnostics, not conditions, HiFi3
attention: short golden 6.3e-4 / 1.9e-3 / 99.61 (multicast 5.5e-4 / 2.1e-3 / 99.61), long golden 0.164 / 0.939 / 89.26
(multicast 0.183 / 1.02 / 89.5).

## Floors (computed, `tt/prefill_floor.py`)

Per chip, 52 layers, bfp8 weights, feed-forward at HiFi2 (32 cycles per tile matmul), attention's matmuls at HiFi3 (48), 110
cores at 1350 MHz, 510 GB/s (measured rate), weights read once per 512-token chunk (128-token chunk for the first line).
floor = max(FPU, DRAM), ms. The program itself reads the weights once per half-chunk, so twice for 512 tokens.

| tokens | floor, as built | floor, HiFi2 everywhere |
|---|---|---|
| 128 | 13.2 (DRAM) | 13.2 |
| 4096 | 193.3 | 175.4 |
| 32768 | 1681.9 | 1493.6 |
| 131072 | 8424.5 | 7105.6 |
| 1048576 | 193740.6 | 141074.6 |

Parts at HiFi2:

| tokens | FPU weights matmuls | FPU attention | weight reads | KV reads | floor = max(FPU, DRAM) |
|---|---|---|---|---|---|
| 128 | 5.3 | 0.0 | 13.2 | 0.0 | 13.2 |
| 4096 | 170.6 | 4.8 | 105.6 | 0.3 | 175.4 |
| 32768 | 1365.2 | 128.4 | 844.7 | 9.8 | 1493.6 |
| 131072 | 5460.7 | 1644.9 | 3378.8 | 126.7 | 7105.6 |
| 1048576 | 43685.4 | 97389.2 | 27030.3 | 7528.1 | 141074.6 |

LoFi halves the FPU columns and HiFi4 doubles them. The exp of the attention weights (8 tiles per query row and KV tile
row) is not in the table. The program has 104 matmul cores, so its own FPU bound is 110/104 = 1.06x the floor.

## Ethernet link (measured, `tests/test_prefill_link.py`)

GB/s per direction and link, one worker core per direction.

| packet | write only | write + atomic, flush=0 | write + atomic, flush=1 |
|---|---|---|---|
| 8 KB | 21.5-22.7 | 22.4 | 14.7 |
| 4 KB | ~18 | 15.5 | 9.1 |

One worker driving both directions gets ~18 GB/s each. Multicasting whole partials costs 3 units of traffic per link
against 1.75 for reduce-scatter + all-gather, hence the choice above.

## Clock: the board power limit sets it (measured, `tests/test_prefill_power.py`, 1b64942970f)

512-token chunks at start 0 back to back, traced, 52 layers, short exp, driver readings every 10 ms (hwmon and tt_aiclk, the sources behind
tt-smi's numbers). Limits per chip: 125 W, 500 A, 900 mV, 90 C. Ranges are the means of the four chips.

| run | ms per 512 tokens | J per chunk, 4 chips | MHz | W | A | C |
|---|---|---|---|---|---|---|
| as built | 61.2 | 29.6 | 963-1022 | 114-125 | 161-174 | 67-72 |
| 60 ms pause after every chunk | 54.6 while busy | 47.5 with the pauses | 1185-1210 | 99-107 | 128-141 | 65-70 |
| half the chunk (2x1, 256 tokens) | 71.1 | 33.6 | 1037-1137 | 115-121 | 154-163 | 67-72 |
| HiFi2 everywhere | 60.3 | 28.6 | 958-1041 | 116-124 | 163-172 | 68-73 |
| no weight stream | 51.7 | 25.6 | 1020-1235 | 117-128 | 152-179 | 69-74 |
| no weight products | 40.1 | 15.8 | 1346-1349 | 94-105 | 113-128 | 65-70 |
| weight stream alone | 30.6 | 11.2 | 1349 | 87-98 | 106-119 | 64-69 |

- Cause: power. The runs without pauses whose mean power is at 114-128 W, about the limit, clock at 960-1235 MHz; the two at 87-105 W stay
  at 1346-1349. The paused run's 99-107 W include the pauses (samples 46-221 W), so it says nothing for or against. Current is at a third of its limit and temperature 17 C or more below. The firmware lowers voltage and clock together (about 715 mV against 830).
- At the limit a chunk cannot be faster than its energy / 500 W: 29.6 J -> 59 ms, measured 61. So at short starts, where the clock is
  low, hiding a wait gains only the static power of the time saved, and the clock then drops further. That fits the shorter exp giving nothing at 32768.
- What the program can change is energy per chunk. The weight products and what goes with them (unpack, DEST, packs) are 13.8 of the
  29.6 J, static power for 21 ms included; the fidelity hardly matters (HiFi2: -1.0 J); the weight stream is about 4 J, and the
  program reads every weight twice per 512 tokens, once per half-chunk. Reading once: next paragraph.
- Spreading the same work over time does not help: with pauses the busy part is 11 % faster and the whole takes about twice as long.
- Waiting is almost free (tests/probe_poll_power.py, 42150331869+; the whole grid, 1350 MHz, 0.84 V, mean of the chips): all RISCs asleep 65.4 W, all polling L1 as
  cb_wait_front does 67.0 W (data movement 0.2, compute 1.0), with 32 nops between polls 65.9, 256 nops 65.5. Quieter waits could give 1.6 W of 125, so about 1 %:
  not built. The other result: 65 W per chip are base power at full clock, before any work.
- **Behind real keys and values** (2026-12-27, START=1047552: the last 512 tokens of a 1M prompt; all four chips at 121 to 131 W; two values: measured twice, zeros and real in turns; 64 to 79 C, the later run 3 % slower):

| run | ms per 512 tokens | J per chunk | slowest chip, MHz |
|---|---|---|---|
| cache of zeros | 316, 321 | 155, 158 | 1252, 1229 |
| real keys and values | 414, 426 | 206, 211 | 951, 925 |
| scores and value sums at HiFi2 | 366 | 184 | 993 |
| no exp | 390 | 200 | 920 |
| no score products | 325 | 158 | 1086 |
| no value sums | 337 | 168 | 1055 |
| blocks only received | 218 | 101 | 1291 |
| no blocks (cache of zeros) | 68 | 33 | 992 |

  So at 1M the energy counts too: score products about 50 J, value sums 40, carrying the blocks 68, everything that does not depend on the position 33.
- **Products with K and V at HiFi2 (`ATT`): the default since 2412d60223f (build b15).** The all-HiFi2 ring above was turned down with q, k, v and o at HiFi2 as well; alone this change had not been tried. HiFi2 cuts the eighth mantissa bit of the queries and
  of the attention weights (bf16 on srcB); K and V are bfp8 and lose nothing; the row sums that divide the values are at LoFi and see the same cut weights. Measured in turns, real keys and values, ms per 512 tokens, HiFi3 -> HiFi2: at 31744 73.4, 73.6 -> 72.3, 72.9; at 130048 104.0, 105.1 -> 98.4, 99.2; at 1047552 414, 426 -> 366. Whole prompts,
  expected from that: 131072 -3 %, 1048576 -11 %. Accuracy, the same 4886 positions to 395K in both (32-position blocks, 95 %): KL 0.00124 -> 0.00118 [-0.00021, +0.00008], p95 0.00529 -> 0.00561 [-0.0003, +0.0009], top-1 98.94 -> 98.98 % [-0.16, +0.27]; none of the seven stretches is worse beyond its interval.
  14 short texts: 0.00209 / 0.00392 / 99.25 -> 0.00238 / 0.00399 / 99.10, within the bounds.
  Whole prompts, HiFi3 -> HiFi2, in turns (two rounds of two runs, 2026-12-27): 32768 tokens 4.39, 4.48, 4.52, 4.53 -> 4.31, 4.36, 4.46, 4.46 s (-1.8 %); 131072 tokens 21.89, 21.98, 22.39, 22.38 -> 21.64, 21.75, 21.62, 21.60 s (-2.3 %, expected -3 %).
  The board's state moves these times by up to 6 % (clock 959 to 1007 MHz here; 4.28 s at 1022 MHz on 2026-12-26), so only runs in turns compare. 1048576 tokens, the same day but not in turns: 513, 518 -> 453, 458 s (-11.7 %, expected -11 %). Accuracy of the new default: long32k 2080 positions 0.00132 / 0.00554 / 99.28, long128k 4075 positions 0.00123 / 0.00596 / 99.04.
  The drafter reads features that this prefill computes, so its drafts could have got worse: tokens per user and cycle over the soak's 315 requests (the same prompts, 92,597 tokens) 2.297 on b14, 2.286 on b15; over the sweep 2.67 and 2.75 (unseeded). No effect on served decode.
- One pass over the KV blocks per 512 tokens instead of two (plan 4x1): expected up to 34 J less per chunk at 1M; measured 220 J and 438 ms against 206 and 414. Its buffers leave a KV ring of 4 blocks instead of 6 and the cores wait; most of the "blocks only received" energy is what the chips use while they wait. Dropped. Estimated 0.3 h, took 0.2 h.
- Earlier guess (499432b1142), power limit "not proven": now settled for this load.

Reading each weight once per 512 tokens (estimate, not built). One pass is 6.73 GB per chip, 13.2 ms. What it costs in energy, four chips:

| from | J per pass |
|---|---|
| the stream alone (87-98 W for 30.6 ms, two passes), static power taken as 50 to 70 W, scaled to 715 mV | 1.0-1.9 |
| the run without the stream (-4.0 J), less 1.7 J static for the 9.5 ms it saves, halved | 1.2 |

So 1.0-1.9 J of 29.6, 3-6 % before its price. Static power was not measured apart; it is the main uncertainty. The price: a weight tile that is read once has to meet both half-chunks at the same time, so
their all-reduces fall together and nothing hides them. In the one version that worked like this (4 rows per core, multicast) the two took
413 us per layer against about 110 us of exposed waits now: 300 us x 52 layers at about 180 W static = 2.8 J, more than the pass saves. It
also needs L1: 4 rows per core leave 4 weight slots, with a KV ring of 4 blocks. Expected net: a loss. Not worth building by the 3 % rule. A
power run of that plan (`joint:4x1`, starved to 4 slots, so not a fair time) can check the energy.

## Where the error of a layer comes from (CPU simulation from the fp32 goldens, long text, first 2560 tokens)

Simulated: bfp8 weights and KV as tt_metal packs them, bf16 activations into every weight matmul, at HiFi2 with the lowest of
their 8 mantissa bits cut (srcB takes 7), the all-reduce in bf16. Not simulated: norms, rope, activation functions and the
attention's own q and e, all exact here. The simulation with everything in fp32 gives the reference to 2e-7. Output rel. error:

| layer | HiFi2, bf16 all-reduce (as built) | device | HiFi3/4 | HiFi3/4 and exact all-reduce |
|---|---|---|---|---|
| 0 | 4.99e-3 | 5.26e-3 | 4.63e-3 | 4.11e-3 |
| 3 | 4.50e-3 | 4.50e-3 to 4.55e-3 | 4.17e-3 | 3.96e-3 |

So in these layers the formats explain the device's error, and bfp8 weights and KV are most of it. The cut bit shrinks each
product by 0.28 %: V has gain -2.7e-3 to -3.1e-3 on the device. The post norms remove most of it. Layer 0's remaining
difference (about 1.7e-3 if independent) is not attributed. Predicted before the run: HiFi4 everywhere lowers layer 3 to
about 4.17e-3 and layer 0 by about 0.36e-3. Measured (f883f2d7c6f, output error x 1e-3, 2560 tokens of the long text):

| layer | multicast | ring, HiFi2 | HiFi3 attention | HiFi3 everywhere | HiFi4 everywhere |
|---|---|---|---|---|---|
| 0 | 5.25 | 5.24 | 4.94 | 4.63 | 4.61 |
| 3 | 4.52 | 4.52 | 4.29 | 4.12 | 4.13 |
| 7 | 4.49 | 4.48 | 4.30 | 4.12 | 4.13 |
| 27 | 6.66 | 6.66 | 6.38 | 6.23 | 6.22 |
| 51 | 6.60 | 6.60 | 6.31 | 6.10 | 6.10 |

Layer 3 came out as predicted. Layer 0 improved by 0.63e-3, not 0.36e-3: the simulation misses something there. HiFi4 gives
nothing over HiFi3.

## Attempts

| what | expected | measured |
|---|---|---|
| compute kernel at O2 instead of O3 | fits the 69 KB kernel-config ring (O3: 80 KB program) | fits; speed at O3 unknown |
| linked multicasts behind a barrier | no hang | no hang; R = 4: 135 -> 93 ms, R = 2: 79 -> 51, R = 1: 56 -> 37 per chunk |
| ring of unicasts instead of multicasts, gate and up in one pass, two half-chunks in flight (R = 2 x 2) | 512 tokens: about 770 us per layer | layer 0: 1184 us per 512 tokens (from about 1780 at R = 4), same accuracy |
| two ring blocks per DEST section (fewer fp32 packs) | down from 133 to about 90 us | 121-128 us: the pack is not the limit |
| exp of the attention on the pack thread, 21-bit exp | attention from 57 to about 35 us | 46-49 us |
| 10-instruction exp (quadratic, 2.1e-3 rms after bf16) | less | 42-43 us, output error unchanged (5.27e-3) |
| bound: no products, no weights | - | q, k, v, gate columns still 80 us: the ring's hops are the limit. Eight flows (two hops of each team) shared one NoC row |
| bound: no products | - | the feed-forward half still 294 us: the weight stream runs at about 360 GB/s there, not 510 |
| teams of one left and one right column, turned by a row per team; ring order without shared links | weight stream near 510 GB/s, shorter waits | stream alone 455 GB/s by the last core (388 before); 4 layers of 512 tokens: 3945 -> 3489 us |
| trids 6, vc 1 | faster stream | 448-455 GB/s in all of them |
| down in pairs of ring blocks per DEST section | fewer packs | down 95-100 -> 108-111 us: reverted |

## Multicast version (replaced; last commit f883f2d7c6f)

Buckets R = 1, 2, 4 in one piece. The owner of a K block multicast it to its team; gate and up were separate passes.

### Full model (measured, `tests/test_prefill_model.py`, commit 0ae70cef2ca)

Seconds are host wall time of the warmed-up program without trace, 1 user, no LM head, 512-token chunks (128 for the
first line).

| tokens | measured | floor (computed) | ratio |
|---|---|---|---|
| 128 | 0.037-0.038 | 0.0132 | 2.8 |
| 4096 | 0.764 | 0.175 | 4.4 |
| 8192 | 1.56 | | |
| 16384 | 3.20 | | |
| 32768 | 6.76 | 1.49 | 4.5 |

Accuracy against the fp32 reference, bfp8 weights and KV. "CPU control" is the fp32 reference with nothing changed but
bfp8 matmul weights and bfp8 KV, on the same text.

| text | positions scored | | KL mean | KL p95 | KL max | top-1 | last hidden rel. error |
|---|---|---|---|---|---|---|---|
| short (256 tokens) | 256 | device (commit c8d0fb80495) | 4.6e-4 | 2.2e-3 | 1.2e-2 | 0.996 | 2.6e-2 |
| long (3008 tokens) | last 512 | device | 0.183 | 1.02 | 6.8 | 0.895 | 0.178 |
| long (3008 tokens) | last 512 | CPU control | 0.158 | 0.78 | 5.3 | 0.918 | 0.160 |

The long text amplifies small errors at a few tokens (1432, 1510, 1799, 2389: from layer 14-20 on), on the device and in
the control alike. Every layer checked alone from the reference's input (0-3, 7-27, 51) is within 4.2e-3 to 6.9e-3 with
no outlier token (worst 1.8e-2). One text, so the gap between device and control is not attributed. The LM head was fp32
in both.

Checks: buckets R = 1, 2, 4 give the same bits (final x, KV of layers 0, 3, 51), so chunking and resuming change nothing;
two rows of different length and start in one call equal the same rows alone (R = 2 and 4); 300 repeated chunks per
bucket: no hang, no differing bit.

### Hang on multicasts (fixed)

The first version hung with full chunks (R = 4 within 6 chunks, once R = 2): multicast writes never acknowledged on NoC1.
Cause: several unlinked multicasts in flight from one sender (64 KB = 4 packets, then the second rectangle, then the
flags); cq_dispatch.cpp has a barrier against the same path-reservation hang. Fix: data and flag as one linked chain per
rectangle, a write barrier before each chain (activations, norms, KV broadcaster). Letting only one core of a team send
at a time did not cure it alone; it is still in. R = 4 went from 135 to 93 ms per chunk. Unexplained: in the first of the
three hangs the triage tool also reported 14 differing bytes in one core's kernel text; not seen in the other two.

### Accuracy of one layer (measured, `tests/test_prefill_layer.py`)

bfp8 weights and KV, HiFi2 matmuls, fp32 residual, bf16 activations, input = the reference's layer input. The four chips
return identical bits. "Update" is output minus input. K and V are read back from DRAM, worst of chips 0 and 2.

| layer | tokens | R | output rel. error | gain - 1 | update rel. error | K | V |
|---|---|---|---|---|---|---|---|
| 0 (sliding) | 256 | 2 | 5.6e-3 | -6e-4 | 5.4e-3 | 1.0e-2 | 9.9e-3 |
| 1 (sliding) | 256 | 2 | 5.7e-3 | -7e-4 | 8.1e-3 | 8.2e-3 | 1.1e-2 |
| 3 (global) | 256 | 2 | 4.9e-3 | -6e-4 | 8.4e-3 | 8.4e-3 | 1.1e-2 |
| 7 (global) | 256 | 2 | 4.4e-3 | -4e-4 | 6.6e-3 | 9.9e-3 | 1.2e-2 |
| 27 (global) | 256 | 2 | 5.7e-3 | +2e-4 | 1.5e-2 | 1.2e-2 | 1.1e-2 |
| 51 (global) | 256 | 2 | 6.0e-3 | +5e-4 | 1.2e-2 | 1.1e-2 | 1.6e-2 |
| 0 (sliding) | 3008 in 6 chunks | 4 | 5.3e-3 | -7e-4 | 5.7e-3 | 9.7e-3 | 9.7e-3 |
| 3 (global) | 3008 in 6 chunks | 4 | 4.6e-3 | -4e-4 | 8.6e-3 | 8.9e-3 | 1.2e-2 |

Not separated yet: how much of this comes from bfp8 weights and how much from HiFi2 and bf16.

### Serving interface (measured, `tests/test_prefill_serve.py`, commit 46f6126acc7)

`Prefill.warmup(trace)`, `submit(rows, last_row)`. Traced and untraced runs give the same bits, chunks of 128 and 512
tokens too, and two rows in one call equal each row alone. Logits of decode's head-only program on the hidden row:

| prompt | KL against the reference | top-1 |
|---|---|---|
| short, 100 tokens | 4.5e-4 | right |
| short, 256 tokens | 6.4e-5 | right |
| long, 2777 tokens | 6.3e-5 | right |
| long, 3008 tokens | 8.6e-4 | right |

Wall time from tokens to the hidden row on the device, traced, no head: 128 tokens 35.3 ms, 256: 48.5, 512: 88.5,
4096: 746, 32768: 6563. K of layer 0 at positions 1048064 to 1048575: rel. error 9.7e-3 (logits near 1M not checked).
The rope table for 1M positions takes 268 MB of DRAM per chip.

### Stage times, before the multicast fix (measured, layer 0, median over the cores, us)

R = 4: last chunk of 3008 tokens. R = 1: second chunk of 256 tokens. FPU = the stage's tile matmuls per core x 32 cycles.

| stage | R = 4 | FPU, R = 4 | R = 1 | FPU, R = 1 |
|---|---|---|---|---|
| pre-attention norm | 16 | - | 8 | - |
| q, k, v, gate columns | 457 | 59 | 109 | 15 |
| scatter to the attention cores | 14 | - | 4 | - |
| attention, KV write and read | 157 | | 114 | |
| o_proj | 128 | 24 | 44 | 6 |
| all-reduce | 116 | - | 72 | - |
| post + pre norm | 45 | - | 11 | - |
| gate | 491 | 118 | 162 | 30 |
| up | 472 | 118 | 221 | 30 |
| down | 451 | 118 | 187 | 30 |
| all-reduce | 215 | - | 73 | - |
| post norm + output write | 57 | - | 14 | - |
| layer | about 2620 | | about 1019 | |

### Stage times after the multicast fix (measured, layer 0, last chunk of the long text, median over the cores, us)

| stage | R = 4 | FPU | R = 2 | FPU |
|---|---|---|---|---|
| pre-attention norm | 16 | - | 11 | - |
| q, k, v, gate columns | 207 | 59 | 124 | 30 |
| scatter | 39 | - | 6 | - |
| attention, KV write and read | 142 | | 91 | |
| o_proj | 73 | 24 | 48 | 12 |
| all-reduce | 174 | - | 78 | - |
| post + pre norm | 44 | - | 16 | - |
| gate | 244 | 118 | 163 | 59 |
| up | 280 | 118 | 160 | 59 |
| down | 250 | 118 | 163 | 59 |
| all-reduce | 239 | - | 73 | - |
| post norm + output write | 64 | - | 26 | - |
