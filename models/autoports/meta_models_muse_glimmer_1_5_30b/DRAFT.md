# DFlash-2 drafter on the device: one fused program per chip and cycle

Semantics: reference/DRAFTER.md. Code: tt/draft.py, tt/kernels/draft/. Tests: tests/test_draft*.py. Structure and weight streams are
those of the decode program (DESIGN.md); this page says what differs. 16 rows, 1 x 16, 2 x 8 or 4 x 4 consecutive positions.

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
stream core itself; 1 / rms(c) enters after the matmul. bfp8 rows are multicast to the SDPA cores (22 KB for the 5 layers).
**Context K, V.** Block j of group g (KV head x of the chip) is on SDPA core x * 24 + (j + 6 g) % 24. All its blocks of the 5 layers are read
into L1 at the start of the launch (at most 4 per layer, 680 KB), the core that holds the rows' block puts the new rows in, writes the
touched tiles back and then serves the 5 layers from L1. Only rows below the group's next anchor are written: rejected rows are never
read, so storing them buys nothing (interface point 2 allows it).
**Stage B**, one half layer (attention; feed-forward the same with gate, up, down):
1. x (bf16, not normalized) to all strips, row sums of squares to the root -> 1 / rms.
2. Convolution kernels d = x @ KP (2 columns per stream core: exactly its own 16 channel groups x 2 sides x 2 taps), times 1 / rms.
3. First convolution on the core's own 256 channels: c_tap = d_tap @ E + S @ B, E = each group to its 16 channels, B = base kernels and
   norm gains as rows of a tile, S = the row selector (zero on group leaders for tap 1). h[t - 1] is the same tile read one row (32 B)
   lower: rows of a face are contiguous, and the row that crosses a face is a leader's or the previous face's last one.
4. The result to all strips: the collector waits for all 26 slices, because it lands in the same buffer the d matmul has just read.
5. q, k, v matmul -> prep cores: RMS norm, gains, RoPE of q and k; Q to the SDPA cores; block-internal attention (both directions, same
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
candidates and 16 predecessor rows of row r - 1's, tilizes them together (rows 0-15 / 16-31 of 8 tiles), scores = (P * g) @ T^T + unary
-> best successor of every predecessor (16 bytes). Core (5, 9) walks 15 tables and writes the record and `tokens`.

## Cores (110)
26 streams, 2 hubs (fabric; collector, norm root) as in decode; 8 prep (one per q head), 1 for the RoPE tables of both position sets,
48 SDPA, 16 row owners, (5, 9) walk; 8 spare.

## L1 (KB; 1296 free below decode's persistent buffers, less 40 for the taps and ~6 for this program's words)
Stream core: activations 364 (hidden 208 + feed-forward 156, which also hold the taps' 260, the attention output and the
logits), Q 32 (every core), landing 64, residual and sums 60, gate / up 24, convolution constants 60, context k, v and RoPE 20 ->
~625, weight ring ~620. SDPA: 364 (strip) + 32 + 680 K, V + 22 rows + 80 masks, exp and sums = 1180. Prep: sums 125. Owners < 100.
Persistent: 4 KB of sync words per core, `starts` 64 B on (6, 0). Everything else is program buffers, shared with the other lanes.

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
| step | estimate h | actual h |
|---|---|---|
| this page | 0.3 | 0.3 |
| stage A against c, k, v and the stored KV | 0.8 | |
| attention half of a layer | 0.8 | |
| feed-forward half, 5 layers | 0.4 | |
| head, candidates, selector, walk | 0.8 | |
| whole program, acceptance on the texts | 0.5 | |
| speed | 0.8 | |

## Results
