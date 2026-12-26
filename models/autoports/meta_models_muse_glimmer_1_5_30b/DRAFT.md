# DFlash-2 drafter on the device: one fused program per chip and cycle

Semantics: reference/DRAFTER.md. Code: tt/draft.py, tt/kernels/draft/. Tests: tests/test_draft*.py. Structure and weight streams are
those of the decode program (DESIGN.md); this page says what differs. 16 rows, 1 x 16, 2 x 8, 4 x 4 or 8 x 2 consecutive positions; 8 rows; 32 rows, 8 x 4 or 16 x 2.

## Work per chip and cycle (bfp8 weights, TP 4)
| stage | MB | us at 512 GB/s | tile matmuls of a stream core (16 rows) | us at LoFi / HiFi2 (16.4 / 24.4 cycles) |
|---|---|---|---|---|
| A: fc 260 x 208 (each chip takes a quarter of K, all-reduce) | 58.8 | 115 | 2080 | 25 / 38 |
| A: context k, v of 5 layers, 208 x 80 | 18.1 | 35 | 832 | 10 / 15 |
| B: 5 x convolution kernels, 2 x 208 x 52, on every chip | 117.7 | 230 | 4160 | 51 / 75 |
| B: 5 x q, k, v 208 x 48 | 54.3 | 106 | 2080 | 25 / 38 |
| B: 5 x o 32 x 208 | 36.2 | 71 | 1280 | 16 / 23 |
| B: 5 x gate, up 208 x 312 | 353.0 | 690 | 12480 | 152 / 226 |
| B: 5 x down 156 x 208 | 176.5 | 345 | 6240 | 76 / 113 |
| selector projection 208 x 8 | 1.8 | 4 | 208 | 3 / 4 |
| LM head 208 x 1600 (the target's tensor) | 362.1 | 707 | 13312 | 162 / 241 |
| K, V of the context, 2 heads x 5 layers x 17 blocks, one group (4 groups: x 4) | 5.9 | 12 | - | - |
| **all** | **1179** | **2302** | 42672 | 518 / 771 |

**Floor 2.30 ms** (DRAM). The 1.4 ms of the task is the drafter's own 0.74 GB; the head adds 0.71 ms, fc and the context 0.15.
The convolution kernels are 10 % of the bytes because every chip computes all of them: a quarter each would save 172 us of DRAM but put
10 more all-reduces of ~10 us on the critical path. Later options by gain: feed-forward weights in bfp4 -0.49 ms, a bfp4 copy of the
head -0.33 ms (192 MB more DRAM), post-convolution kernels summed over the chips with the o / down partials (-0.09 ms).

## Data flow
Stream cores (26, 8 hidden columns each) as in decode. Rows of a tile are tokens, so attention needs no transposition: q columns of
head h (4 tiles, 16 rows) go to the prep core of head h.

**Stage A.** Tiles 2 c, 2 c + 1 of each tap and stream (chip c) -> collector -> strips (260 tiles) -> fc -> all-reduce -> c -> strips ->
k, v of layer s / 4, kind s % 4 (K of head 2c, of 2c + 1, V, V) on streams 0-19. K: RMS norm, gain, RoPE at the verified positions on the
stream core itself; 1 / rms(c) enters after the matmul. bfp8 rows go to the SDPA cores that hold their blocks (22 KB for the 5 layers).
Slices land on the collector where the slices before them lay, so the last group's counter goes to the strips only when both have been sent all data:
stream 24 has nothing to do in stage A but to wait, and until 2026-12-26 its embedding slice could replace its slice of c before strip 1 had been
sent that one. Then K, V of layers 1 and 3 (the streams of strip 1) were a little wrong for one cycle's rows, about once in 1000 launches; the texts were right.
**Context K, V.** Block j of group g (KV head x of the chip) is on SDPA core x * 24 + (j + 6 g) % 24. All its blocks of the 5 layers are read
into L1 at the start of the launch (at most 4 per layer, 680 KB; 5 to 8 groups: see below), the core that holds the rows' block puts the new rows in, writes the
touched tiles back and then serves the 5 layers from L1. Only rows below the group's next anchor are written: rejected rows are never
read, so storing them buys nothing (interface point 2 allows it).
With more than 4 groups (8 of 2 rows) the groups lie end to end on the 24 cores, 17 places each (the most blocks a window touches), so no
core gets more than ceil(8 x 17 / 24) = 6 blocks of a layer wherever the contexts are (tests/test_draft_blocks.py goes over all of them, with
the kernels' own header). The same 20 places then hold 3 layers of 6; layers 3 and 4 are read when layers 0 and 1 are done with. With up to 4
groups nothing changed. Until 2026-12-26 the 8 groups had the placement of 4: up to 8 blocks on a core with room for 4, which overwrote its
neighbours in L1; the boards hung. A group's sum over the cores is rounded by which cores are added in pairs: with more than 4 groups the
pairs are fixed (prep_c.cpp), so a request's drafts do not depend on the others'; with up to 4 they can, in the last bits. In the lane of 32 rows
they are fixed always: 8 groups of 4 are 4 in each half, and there the last bits changed 1 draft in 40 cycles of 8 requests.
**Stage B**, one half layer (attention; feed-forward the same with gate, up, down):
1. x (bf16, not normalized) to all strips, row sums of squares to the root -> 1 / rms.
2. Convolution kernels d = x @ KP (2 columns per stream core: exactly its own 16 channel groups x 2 sides x 2 taps), times 1 / rms.
3. First convolution on the core's own 256 channels: c_tap = d_tap @ E + S @ B, E = each group to its 16 channels, B = base kernels and
   norm gains as rows of a tile, S = the row selector (zero on group leaders for tap 1). h[t - 1] is the same tile read one row (32 B)
   lower: rows of a face are contiguous, and the row that crosses a face is a leader's or the previous face's last one.
4. The result to all strips: the collector waits for all 26 slices, because it lands in the same buffer the d matmul has just read.
5. q, k, v matmul -> prep cores: RMS norm, gains, RoPE of q and k; Q through the collector to the SDPA cores; block-internal attention (both directions, same
   group) on the prep core while the SDPA cores do the context.
6. SDPA: exp(q k), row x token mask made once per launch (window start per row, `starts`, the anchor, the group's rows), e @ V and sums
   for the 4 heads; partial sums straight to the 8 prep cores (up to 24 x 5 tiles), division there. An empty context gives no block:
   the block's own keys keep the sum positive.
7. o matmul -> all-reduce -> second convolution -> residual.
|q . k| / sqrt(128) <= 42.5 from the norm gains, so exp needs no maximum.
**Head.** x * norm_draft / norm_target to the strips (the head tensor has the target's norm folded in), selector projection g on streams
0-7, then the head, 8 columns at a time. After each 8 columns the SFPU makes every tile row's maximum and the row's owner (16 cores)
updates its best 16 while DRAM streams the next columns, so only the last block's selection is on the critical path.
**Selector.** The chips exchange 16 candidates x 16 rows (2 KB, one packet per hub); the owner of row r reads 16 successor rows of its
candidates and 16 predecessor rows of row r - 1's, tilizes them together (rows 0-15 / 16-31 of 8 tiles), scores = (P * g) @ T^T + unary (raw logits:
no softcap, no multiplier; 4.84 against 3.56 tokens per step at K = 15 in fp32)
-> best successor of every predecessor (16 bytes). Core (5, 9) walks 15 tables and writes the record and `tokens`.

## Cores (110)
26 streams, 2 hubs (fabric; collector, norm root) as in decode; 8 prep (one per q head), 1 for the RoPE tables of both position sets,
48 SDPA, 16 row owners, (5, 9) walk; 8 spare.

## L1 (KB; 1296 free below decode's persistent buffers, less 40 for the taps and ~6 for this program's words)
Stream core: activations 364 (hidden 208 + feed-forward 156, which also hold the taps' 260, the attention output and the
logits), Q 32 (every core), landing 64, residual and sums 60, gate / up 24, convolution constants 60, context k, v and RoPE 20 ->
~625, weight ring ~620. SDPA: 364 (strip) + 32 + 680 K, V + 22 rows + 80 masks, exp and sums = 1180. Prep: sums 125. Owners < 100.
Persistent (class Shared): 4736 B of sync words, 4096 B of the norm root's sums on (5, 0), `starts` 128 B on (6, 0); the allocator takes an
address on every core at once, so 8.8 KB per core, for all drafter programs of a mesh together. It was 8.9 KB for each program, 17.9 KB per
lane. Everything else is program buffers, shared with the other lanes.

## 32 rows in one launch
Two launches of 16 rows read every weight twice, 2.3 ms of DRAM time at bfp8. One launch needs twice the activations. Stream cores, hubs and the root have tiles of
32 rows; the attention's cores and the row owners do rows 0-15 and then 16-31 with the arithmetic of a 16-row program (PIECES, common.hpp), so the
drafts are those of two launches bit for bit. No group crosses row 16: groups have 2 or 4 rows.
- Stream core: what is not needed at the same time shares its place: gated values and attention output lie in the hidden states' place (so the
  collector waits for all slices before it sends the next ones), logits behind it over Q, the kernels, gate / up and the landing buffers, the residual over the RoPE table.
  824 KB + 32 of constants, weight ring ~335 KB instead of ~580.
- A partial of an all-reduce is 16 KB: two fabric packets, the second one counts it.
- SDPA core: up to 12 blocks of a layer (6 for each half), one layer at a time: 408 KB.
- Owner o has rows 2 o and 2 o + 1. Both rows' candidates go on to the next rows' owner before any row is scored, so the walk waits for two scores and not for a chain.
- The taps are read from DRAM, the root's tiles are the decode program's.
- Leaders' rows get no draft; since this version no program looks for their candidates.

## 8 rows beside 16, one state
`Drafter(rows=8)` and `Drafter(rows=16)` are four programs (A + B and B of each). They share weights, RoPE tables, cache, `starts` and Shared,
and any may follow any other, or a decode step. What a launch leaves behind: the cache, the record, its counters, and old values in DEST (below).
- Counters only grow, and other chips increment some of them, so a program cannot start them anew. A launch with stage A counts 2 gathers,
  1 norm and 1 all-reduce more than one without. Every RISC therefore keeps two numbers, its launches and those with stage A, and derives
  each counter from them. The owners of rows 8-15 run in the 8-row programs too, only to count.
- The root's tiles have another layout at 8 rows. After use it sets all 32 columns to "empty", and clears the 6 that no core sends just
  before the row sum, so both layouts find the same state.
- At 8 rows the block's k needs a packer init for 32-row tiles, not only a format change.
- The packer writes 16 exponents per face at any tile height, so a bfp8 tile of 8 rows does not fit its page. The context's k, v are packed as
  tiles of 16 rows and the data movement core closes the gaps. (Before: K, V off by more than 100 %; after: 0.9-1.3 %, run draftP2.)
- The math loops move 16 rows of every face at any tile height. Rows 8-15 of DEST are leftovers of earlier work, which matters where a
  taller tile is packed: the block's k, whose stale keys could make exp(score) infinite, which a mask of 0 does not cancel. They are now
  cleared (clear_rows.hpp). The same test with the same arguments gave 1 of 40 drafts before (draftP2) and 36 of 40 after (draftP4). In between,
  another order of programs had passed without the fix (draftD1, 26 of 28): what the registers held decided.
- Faces 2 and 3 of that k were still taken for zeros, because nobody writes them. They are not: releasing DEST only marks its rows as
  empty, and copy_tile of an fp32 tile to DEST t marks all four faces of tile t % 4 as filled again, whatever the tile's shape. The RoPE copies
  to DEST 4 and 5 thus showed the packer what the last program with 32-row tiles had left in tiles 0 and 1. After a decode step with live
  rows every draft was wrong until the next prefill: served, the 8-row lane made 1.02 tokens per cycle. Texts stayed right, and the tests
  above never ran a decode step. Run draftL6 (2cf11570beb): decode alone does it (7 of 7 drafts right before, 0 after), not the sampler,
  accept or stage A; of the k tiles in L1 only the lower halves of 0 and 1 differed. Now cleared too (4bd46b12519).
  Run draftL7 (tests/test_draft_lane.py, one greedy prompt of 9000 tokens, 16 cycles): 4.75 tokens per cycle at 8 rows, 4.00 at 16 counting at
  most 8; the same drafts before and after a decode step.
- The mask is now an assignment of 0 and no product (mask.hpp, 2887f782b88), so an exp that overflows in a masked place cannot become NaN. With
  keys 10000 x too large in the masked places (tests/test_draft_mask.py) the product gave NaN in 5 of 5 cases (draftK1), the assignment the
  bits it gives with ordinary keys, which are also the product's (draftK2). No cost: 2.736 / 2.569 ms per launch at 16 rows (A + B / B alone)
  before and after, 2.572 / 2.402 before and 2.571 / 2.400 after at 8.
- Run draftK3 (tests/test_lanes.py 200 1, 2887f782b88), tokens per cycle with the lane held fixed, in brackets counting at most 8:

  | prompt | 16 rows | 8 rows | 8 rows before (lanes5, a62d2eb67dd) |
  |---|---|---|---|
  | 37 | 2.36 (2.17) | 2.32 | 1.06 |
  | 9000 | 6.88 (4.88) | 5.15 | 1.09 |

- Other places that pack rows nobody wrote, by reading (decode, draft; the sampler and accept have no compute kernels): decode/sdpa_c.cpp 53
  and 161, decode/prep_c.cpp 200, draft/stream_c.cpp 256 and 328. None of those rows is read.
- Keys that went through the norm cannot do this: the largest |score| the gains of the five layers allow is 37, exp overflows above 88.

Run draftP4 (b267b811617, tests/test_draft_pair.py, all bfp8, fp32 taps): 30 launches of the four programs in mixed order, 12 of them from traces
after 1000 random launches; every repeated case gave the same drafts and residual bit for bit. Rows stored by 16 rows served the block of
8 and the other way round. 319 of 344 drafts equal fp32's. Persistent L1 of both Drafters: 8064 B per core, measured.

| rows, weights bfp8 / bfp4 / bfp4 LoFi | drafts equal to fp32's, goldens (bfp8) | steps K = 3 / 7 / 15 | uniform | ms per launch, A + B; B alone |
|---|---|---|---|---|
| 16 | 65 of 70 | 2.77 / 3.50 / 3.96 | 2.95 / 4.22 / 5.31 | 1.90; 1.75 |
| 8 | 36 of 40 | 2.77 / 3.51 / - | 2.95 / 4.22 / - | 1.74; 1.57 |

Run draftM repeated the goldens (101 of 110) and the test of both Drafters on the merge with `bringup` (8713f09e6a7), whose weight streams wait
more strictly: same counts, no launch differs, same times. The acceptance (steps, uniform) is draftP4's.
- Not covered: a program with stage A alone has no owners, so it needs a Shared of its own (plain lanes).

## Schedule (us, from the decode program's measured gathers, landings and hand-offs; 650-tile ring = 36 us of DRAM)
| part | DRAM alone | expected |
|---|---|---|
| A: taps gathered 20, fc (DRAM bound) 115, all-reduce 10, gather 15, k v 10, rows stored | 150 | 180 |
| B: 5 layers. Critical path without DRAM 250 per layer: 4 gathers of h 60, conv kernels 15, convolutions 16, q k v 8, prep + SDPA 25, o 5, attention and gated gathers 20, 2 all-reduces 30, gate up 45, down 23 | 5 x 289 | 5 x 340 |
| head | 711 | 740 |
| last selection, exchange, lookups, scores, walk | - | 30 |
| **program** | **2313** | **2.65 ms** (0.87 of the floor); feed-forward in bfp4 ~2.2 |

The DRAM idles where the ring is full: before o, before the second convolution kernels, ~50 us per layer. If that is what the timeline
shows, SDPA cores can take part of gate / up as in decode.

## Stage A alone (for the plain lanes)
The same kernels with STAGE_B off: taps -> KV, ~0.2 ms and 0.09 GB per step. The tile height is a constant of the kernels as in decode, so 1, 4 and
8 rows are builds of the same code; the all-reduce and fc are DRAM bound (0.15 ms) at any row count. Cheap in code, one more program per lane.

## Order of work, hours
Actual: agent time from the first line of code, waits for the boards (shared with a server and the prefill work) included where they held
the work up.
| step | estimate h | actual h |
|---|---|---|
| this page | 0.3 | 0.3 |
| kernels, host side, goldens and tests written | - | 0.3 |
| stage A against c, k, v and the stored KV | 0.8 | matched on its first launch |
| attention half, feed-forward half, 5 layers | 1.2 | 0.15: one fault, the norms' gains were missing in the convolution kernels' projections |
| head, candidates, selector, walk, whole program | 1.3 | 0.2: the test re-used a record that already held drafts; the stream kernel was 13 KB too large with stage A in |
| acceptance on the texts | in the above | 0.1 |
| speed | 0.8 | 0.5 (04:47-05:18Z): 2.83 -> 1.90 ms, most of it by bfp4 weights; ended by the coordinator with ~0.3 ms of idle DRAM left |
| a fault of my own: the edits for 8 rows (5a15e5dd883) packed the block's k through a CB of 32-row tiles; a format change does not re-program the packer's loop, so rows 16-31 kept old L1. Committed unmeasured with a speed change on top, first blamed on that one. Since then: branch `draft`, tests with exit codes | - | 0.4 |
| 8 rows and both Drafters on one state | not estimated apart | 3.0 (05:42-08:43Z), ~2 of it waits for the boards, one of them after a failed reset. Three faults: the root's tile layout, bfp8 exponents at 8 rows, stale rows in the block's k |
| mask as an assignment, siblings of the fault, both lanes together | none given | 0.4 (10:42-11:03Z), 3 board jobs. No gain in speed or drafts expected or measured; a safeguard |
| wrong drafts of the served 8-row lane (above) | 1.5 more (the coordinator's budget, set at 10:02Z) | 1.2 to the fix (09:31-10:42Z), 6 board jobs of ~3 min. First blamed on stage A, then cleared the programs before it by launching them with idle rows only, which leave harmless values |

## Results
**Against fp32 goldens** (tests/test_draft.py; relative error per row, mean / worst; 1 x 16, 2 x 8, 4 x 4, an empty context, the 2048
window; bfp8, HiFi2): context c 0.6 / 0.7 %, k 1.0 / 1.6 %, v 1.0-1.3 / 1.9 %; residual after layer 0 1.2 / 1.7 %, after layer 4 2.6-4.1 /
7.5 %, that residual normed 0.9-3.4 / 6.1 %; raw logits 0.3-1.9 / 4.3 %. The four chips agree bit for bit.

**Tokens per step** (tests/test_draft_accept.py: the program drafts at 1920 positions of 10 GPQA replies the target wrote, with fp32 taps
and its own context K, V; reference/draft_accept.py report --skip 300: `steps` is what a run gets that goes on where each step ended,
`uniform` the mean over all positions, which has less noise). Time: 100 launches from a trace (tests/test_draft_time.py), 1 x 16.
| weights: rest, feed-forward, head | steps K = 3 / 7 / 15 | uniform | drafts equal to fp32's at K = 15 | ms |
|---|---|---|---|---|
| fp32 | 2.78 / 3.53 / 4.07 | 2.95 / 4.22 / 5.36 | | |
| bfp8, bfp8, bfp8 | 2.77 / 3.50 / 4.07 | 2.95 / 4.23 / 5.37 | 90-99 % by text | 2.83 |
| bfp8, bfp4, bfp8 | 2.77 / 3.54 / 3.97 | 2.94 / 4.21 / 5.33 | 75-98 % | 2.35 |
| bfp8, bfp8, bfp4 | 2.77 / 3.48 / 4.11 | 2.97 / 4.22 / 5.35 | 68-98 % | - |
| bfp8, bfp4, bfp4 | 2.78 / 3.51 / 3.93 | 2.95 / 4.23 / 5.32 | 64-97 % | 2.03 |
| the same, LoFi | 2.77 / 3.50 / 3.96 | 2.95 / 4.22 / 5.31 | 81 % (mean) | 2.01 |
| bfp4, bfp4, bfp4 (LoFi and HiFi2 give the same drafts) | 2.74 / 3.46 / 3.96 | 2.94 / 4.19 / 5.29 | 76 % (mean) | 1.85 with the queries' change below |

`steps` at K = 15 moves by +-3 % from noise (10 texts). By tokens per time, over a verify cycle of 19.3 ms plus the drafter: bfp8 / bfp4 / bfp4
is best at K = 3 and 7 (+4 % over all bfp8) and level at K = 15; all bfp4 loses more than it saves. **Recommended: bfp8, bfp4, bfp4, LoFi.**

**Where 2.83 ms go** (bfp8, us; floor: DRAM at 512 GB/s)
| part | measured | floor |
|---|---|---|
| launch start to stage A's end (x of layer 0 out; the rows' K, V are stored behind it) | 195 | 150 |
| 5 x attention half | 5 x 115-140 | 5 x 61 |
| 5 x feed-forward half | 5 x 245 | 5 x 230 |
| head | 695 | 707 (its first tiles wait in the ring) |
| last tile maxima, 16 best, exchange | 20 | - |
| codebook rows, scores, walk | 20 | - |
| end to the next launch's start | 55 | - |
| **all** | **2831** | **2302** |

Stage A alone: 0.33 ms per launch.

**The same with bfp8 / bfp4 / bfp4, LoFi** (us; timeline of run draftFixT, whose drafts were wrong for a reason that costs no time)
| part | measured | floor |
|---|---|---|
| launch start to x of layer 0 out | 195 | 150 |
| attention half: layer 0; layers 1-4 | 143; ~103 | 61 |
| 5 x feed-forward half | 5 x ~141 | 5 x 122 |
| head | 375 | 375 |
| last tile maxima to the walk's end | 38 | - |
| end to the next launch's start | 78 | - |
| **all** | **1945** | **1440** |

The attention half is a chain of gathers and small products; the weight streams read ahead meanwhile until their rings are full (755 KB a core,
38 us of DRAM). What the streams idle in the five layers is ~0.3 ms, 1.5 % of a cycle of 21 ms: the most that work on the layers can bring.

**Attempts at speed** (expected / measured, ms)
| change | expected | measured | kept |
|---|---|---|---|
| bfp4 feed-forward weights | -0.49 | -0.48 | yes |
| bfp4 head copy (192 MB of DRAM) | -0.33 | -0.32 | yes |
| LoFi for the weights' products, bfp8 | small, DRAM bound | +0.01 (noise) | no |
| queries in one flight from the collector; the prep cores' eight multicasts blocked each other for up to 55 us | -0.05 to -0.2 | -0.07 bfp8, -0.08 bfp4 | yes |
| 1 / rms applied after the first convolution, so the normed input is made while the slices travel (98ef77c5bd2) | -0.02 per layer | none; wrong besides: the convolution mixes rows r and r - 1, each with its own rms | no |
| fc, context, convolution kernels, q k v, o in bfp4 too | -0.26 by DRAM | -0.07: the layers are latency bound then | no |
| K, V of all layers read at once; owners scan the best tiles first (98ef77c5bd2) | -0.02 | not told apart from noise (1.92-1.95) | yes |
| layer 0's SDPA waits for its own K, V blocks only, not for those of five layers | -0.035 | not measured: its run was withdrawn when work on speed ended | yes |
| LoFi with bfp4 feed-forward and head | -0.1 | -0.02 | yes |
