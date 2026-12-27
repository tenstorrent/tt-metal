# Muse-Glimmer-1.5-30B on QB2: design and shared contracts

1×4 mesh (ring, 2 links per neighbour), TP=4. H = 6656 (208 tiles), FFN 19968, 32 Q heads / 2 KV heads × 128.
Per chip: 8 Q heads (chip c: heads 8c..8c+7), one KV head (chips 0,1: head 0; chips 2,3: head 1; K and V replicated on
the pair), FFN 4992 (156 tiles). All layers use paged KV with one shared page table (sliding layers read the window's
pages), so vLLM prefix caching works without extra state.

## Measured inputs (tests/probe, 2026-12-25)
- DRAM: 16 KB sequential bursts on NoC0, 1..3 readers per bank at the bank's column: 510 GB/s per chip (data checked,
  AICLK 1.35 GHz checked against the host clock). NoC1 alone 342; NoC1-heavy mixes 410-440. -> weights on NoC0 only.
- Matmul, 1 tile row × 8 columns accumulated in fp32 DEST (full sync), cycles per weight tile at 8 / 16 / 32 rows:
  LoFi 16.4 / 16.4 / 17.6, HiFi2 22.4 / 24.4 / 34.6, HiFi4 46.4 / 48.4 / 66.6 (bfp8 and bfp4 alike; the unpacker's
  ~16 is the lower limit). Relative error against fp64 with bfp8 weights: 1.9e-2 / 4.0e-3 / 3e-4; LoFi with bfp4: 4e-3.

- Ring exchange (each chip's data to the 3 others, 2 lane cores, one per link, range 2 + 1; tests/probe/ring.py, contents
  checked), µs per exchange by packets × bytes per lane: 1 × 64 B 1.7, 1 × 6656 2.2, 2 × 6656 2.6, 13 × 512 4.9,
  13 × 4096 5.4, 13 × 8192 8.7, 26 × 8192 15.9. A small packet costs ~0.25 µs, each further 8 KB packet 0.55 µs (~15 GB/s of own payload per lane).
  Lane position (top / middle / bottom of the grid) changes < 0.2 µs. -> all-reduce through 2 hub cores with few large
  packets, not packets addressed to the 26 stream cores. One user: 6.5 KB per lane in bf16, 13 KB in fp32.

## Weight streams (tt/layout.py) — shared by decode and prefill
26 stream cores (6656 = 26 × 8 tiles; 156 = 26 × 6). Each owns a stream: the tiles it multiplies, in the order it
consumes them. Per layer two DRAM tensors, WIDTH_SHARDED over the 8 banks, one tile wide per bank:
  A (attention): [QKVG: 208 K-tiles × 3 columns, streams 0..23 only] then [O: 32 K-tiles × 8 columns + 8 pad tiles]
  M (FFN):       [GATE 208 × 6] [UP 208 × 6] [DOWN 156 × 8]
Tile order inside a phase: K-major (k, then column). Unit: a GROUP of 24 tiles (no 3 / 6 / 8-column row of tiles
straddles a group). QKVG columns: 72 = q 32, g 32, k 4, v 4; stream s has columns 3s..3s+2.
Streams 0..23: contiguous in bank s % 8 at region s // 8. Streams 24, 25: group g in bank (s - 24) * 4 + g % 4, region 3,
row g // 4. Every bank holds the same number of bytes per layer.
Weights are stored as [K, N] = HF weight transposed; (1 + w) of input_layernorm is folded into q, k, v, g and of
pre_feedforward_layernorm into gate, up (constant inside a bfp block, so quantisation is unchanged); final norm's w into
the LM head. The 1/rms factor is applied after the matmul (a matmul is linear in it).
O and DOWN outputs are partial sums, all-reduced over the 4 chips.
LM head: chip c holds vocab ids [51200 c, 51200 (c + 1)): streams 0..23 64 tile columns, 24 and 25 32 each.

## KV cache — shared
A block = 128 tokens. Per layer one DRAM tensor over the 8 banks; physical block p: bank p % 8, row p // 8, 32 bfp8 tiles
(34816 B): tiles 0..15 = K in DIM-major order, tile d * 4 + j = dims [32 d, 32 d + 32) of tokens [32 j, 32 j + 32);
tiles 16..31 = V in token-major order, tile 16 + j * 4 + d. In every tile rows are tokens, columns dims (K is transposed
by the unpacker, so q @ K^T and e @ V both run as 4-column matmuls over contiguous tiles). K is stored after RMS norm (and RoPE on
the sliding layers), unscaled; Q carries the 3.87. Scores are bounded: |q·k|/sqrt(128) ≤ 3.87·sqrt(128) = 43.8, so
exp() fits fp32 without a max subtraction, and exp-sums and exp-weighted sums from any split of the tokens just add.
A token's row in a bfp8 tile is self-contained (one exponent byte + 16 mantissa bytes per face row): appending a token
copies bytes.

Determinism: a request's numbers may not depend on its slot, its physical blocks or the rest of the batch. Which core
handles a KV block, and the order partial sums are added in, depend only on the block's logical index.

## Decode program (tt/decode.py, one persistent program per chip, all 52 layers)
Tiles are 16 rows high (rows = users; 8 rows as a build option). Stream cores (26) hold 8 hidden columns each. Each bank's
three streams sit in the row where the bank's NoC0 traffic enters, columns 0-2 / 7-9 (tt/placement.py); activations are
multicast over these two strips. 2 of the other cores are fabric hubs, the rest do attention.
Measured, 52 layers of bfp8 weights (tests/probe/stream*.py; 253.3 µs per layer at 512 GB/s):
  placement in bank rows 253.8 µs per layer (510 GB/s, all streams finish together); compact 2 × 7 rectangles 277
  (streams share column links and finish between 8.8 and 14.4 ms). Matmuls beside the stream cost it nothing, up to HiFi4
  with bfp8. Products against fp32, real weights: bfp8 LoFi 2.2e-2, HiFi2 8.2e-3, HiFi4 7.2e-3; bfp4 1.2e-1 at any fidelity.
Per layer, on the stream cores:
  h (bf16) multicast to all 26 -> QKVG matmul (24 cores) -> rows to one prep core per user
  -> attention output multicast -> O matmul -> all-reduce over 4 chips -> post norm + residual (fp32)
  -> h multicast -> GATE, UP -> silu(gate) * up multicast -> DOWN -> all-reduce -> post norm + residual.
- Weights: BRISC / NoC0, one endless stream into a deep L1 ring; it waits for ring space only. The ring counts 64-B units,
  so bfp8 and bfp4 groups mix; a group never straddles the ring's end (both sides skip the rest).
- 1/rms of the pre-norms is applied after the matmul. It cancels in q and k except for the eps of their own norms.
- Attention: the prep core holds user u's 8 q heads and the k row in one 16-row tile row, so the RMS norm and RoPE of q
  and k are one pass. KV block j of a user goes to core j % N; KV reads need no activations and run ahead. Partial sums
  (exp sums and exp-weighted V) are reduced in a fixed order of j.
- All-reduce: partials in bf16, added in chip order 0, 1, 2, 3 in fp32 on every chip: replicas stay bitwise identical.
Estimate per layer (16 rows, HiFi2): matmul 83 µs, glue 30-40 µs, against 253 µs of DRAM time at bfp8, 134 at bfp4.

Activation all-gather (tests/probe/gather.py), 26 slices to both strips on NoC1, µs at 8 KB / 512 B per slice: every core
multicasts at once 77 / 73, one after the other 53 / 46, one collector that multicasts groups of 2 slices 18 / 12, of 26
slices 14 / 1.9. A multicast costs ~0.5 µs of path set-up whatever its size. -> hub 1's NCRISC collects.

### Attention half
Cores: streams 26, hubs 2, prep 16 (one per user, columns 3-4, rows 0-7), SDPA 64 (KV block j on core j % 64).
1. Streams: h @ QKVG, 3 columns each; the row of user u goes to prep core u (fp32).
2. Prep: q heads (rows 0-7) and k (row 8) of one 16-row tile row: RMS norm (eps scaled by the pre-norm's mean square), RoPE
   on sliding layers (cos / sin of the step's position made once per step from two 1024-entry tables), q * 3.87 / sqrt(128).
   v * inv, sigmoid(g * inv). Q (bf16, 8-row tiles) and the new K, V rows (bfp8) go to prep core 0, which multicasts all users' at once.
3. SDPA: the owner of the tail block inserts the new row in L1 and writes the touched tiles back to DRAM. e = exp(Q @ K^T),
   zeroed outside the window and behind the row's own token (first and last block); e @ V and the row sums of the same e. KV blocks are
   read ahead across layers, each 16 KB packet over the NoC that has fewer in flight.
4. Reduce in two fixed levels (8 x 8 by core index; partial sums in strips, reduce.hpp): leader u % 8 of each group, then prep core u: divide, gate, and the
   32 K-tiles of row u go through the collector to the strips.
5. Streams: O matmul, all-reduce, post norm, residual.

### Whole step, first complete version (commit f9590762446; bfp8 weights and KV, HiFi4)
Traced steps without the sampler, tests/test_decode_model.py; floor = weight + KV bytes / 512 GB/s:

| context | batch 1 ms | util | batch 16 ms | util |
|---|---|---|---|---|
| 128 | 15.46 | 0.896 | 22.79 | 0.610 |
| 4096 | 15.72 | 0.886 | 23.19 | 0.648 |
| 32768 | 15.95 | 0.885 | 27.00 | 0.674 |
| 131072 | 16.83 | 0.879 | 42.22 | 0.688 |
| 1048512 | 25.79 | 0.819 | 180.2 | 0.724 |

Teacher-forced from position 0 on the 14 short texts (5409 positions, 16 rows at once) against fp32: KL mean 0.0024, p95 0.0056,
top-1 98.85 %. The fp32 CPU model with bfp8 weights alone gives 0.0023 / 0.0062 / 98.7 % on 4 of these texts.

Bugs found on the way (each had a clean-looking symptom): tokens written past a 64-B L1 tensor into sync words (stale slices);
prep cores not counting the head's norm multicast (stale 1 / rms from the 2nd launch); masked garbage keys (inf * 0); SDPA
waiting for a tail block that could not land in a ring shorter than the user's blocks (hang at 131072).

### Speed attempts on the decode step
| change | expected | measured (ms per step, batch 1 at 128 / 32K; batch 16 at 128 / 32K) | accuracy | kept |
|---|---|---|---|---|
| base: HiFi4, ring 640 KB | - | 15.46 / 15.95; 22.79 / 27.00 | KL 0.0024, top-1 98.85 % | - |
| HiFi2 | -82 us per layer of matmul time where compute is critical | 14.85 at 4K / 15.06; 22.53 at 4K / 26.41 | KL 0.0043, p95 0.0079 (640 steps) | no |
| HiFi3 | -40 us | 15.04 / 15.52; 22.42 / 26.74 | KL 0.0020, p95 0.0052 (640 steps) | yes |
| ring 1100 KB at batch 1 (prefetch across the parts of a layer that wait) | up to the DRAM floor | 14.08 / 14.39 (0.984 / 0.981 of the floor) | same bits | yes |
| ring 300 KB | - | 16.15 / 16.62; 23.03 / 27.26 | same bits | no |

Served path (prefill 60 % of each reference text in scheduler chunks, teacher-forced decode of the rest at 16 rows,
tests/test_served_accuracy.py): KL mean 0.0025, p95 0.0041, top-1 99.25 % over 2790 positions. Greedy and seeded text of 16
rows equals the same requests alone in the 1-row lane, token for token (tests/test_generator_decode.py).

### Decode at 16 users: attempts after the first served build (ms per step without the sampler; hours estimated / actual)
| change | expected | measured, 16 rows at 128 / 4096 / 32K / 131K | hours | kept |
|---|---|---|---|---|
| start | - | 22.42 / - / 26.74 / 42.2 (HiFi4) | - | - |
| users rotated over the SDPA cores (block j of user u on core (j + 4u) % 64), last blocks no longer on the same cores | -2 | 20.31 / 21.63 / 25.76 / 42.58 | 0.5 / 0.3 | yes, same bits |
| helpers: 18 of 52 groups of gate and up are read and multiplied on 52 SDPA cores while the DRAM waits for the attention | -2.3 | 17.95 / 19.22 / 23.84 / 40.61 | 3 / 0.6 | yes; the three-part sum is used at every batch size |
| weight ring from the L1 that is really free (707 KB) | -0.3 | 17.61 / 18.88 / 23.54 / 40.27 | 0.2 / 0.2 | yes |
| every second KV block over NoC1 (probe: 377 -> 468 GB/s) | -1 / -4 | - / - / 22.55 / 37.47 | 0.5 / 0.5 | yes |
| attention chunk of half the KV ring, so that reads and compute overlap | -2 at 131K | 17.59 / 18.87 / 22.54 / 35.0 | 0.2 / 0.1 | yes |
| other KV bank orders (bank hash), windows of 6 and 8 | - | mixed: 22.9 / 36.7 and 22.8 / 35.9 | 0.2 / 0.1 | no |
| helpers for QKVG as well, reads as soon as the streams are idle | -1.2 | 20.7 / 21.9 / 25.3 / 38.0 | 1 / 0.4 | no: reads during the down matmul and the all-reduce slow the fabric's traffic (landing 16 -> 47 us) |
| the same, reads after the all-reduce | -1 | 19.2 / 20.4 / 24.0 / 36.6; without the QKVG part 18.9 / 20.1 / 23.7 / 36.3 | 0.3 / 0.2 | no: they slow the KV reads and the query hand-off; QKVG is not bound by DRAM (its weights wait in the ring, 7 us of matmul) |

Batch 1 after these: 14.07 / 14.18 / 14.34 / 15.08 / 23.17 ms at 128 / 4K / 32K / 131K / 1M (0.984 / 0.981 / 0.985 / 0.981 / 0.912 of
the floor). Batch 8: 15.4 at 128, 18.3 at 32K. The generator has lanes of 1, 4, 8 and 16 rows with identical logits bits.
The chips keep their clock in decode (1343 of 1350 MHz mean at 16 rows, ~90 W per chip; tools/clocks.py).

Timeline of a middle layer at 16 rows, context 128 (us after the layer's activations leave the stream cores; test_decode_model.py with
MUSE_MARKS=24): activations gathered 18, QKVG out 24, queries ready 35, sums done 56 (latest 94), attention output gathered 104,
all-reduce landed 134, post norm 149, activations gathered 174, gate and up out 227, gathered 245, down out 287, landed 301, end 324.

### Attention in 8-row tiles (2026-12-26)
Bounds before the build, by leaving parts out (MUSE_ABL, tests/probe/sdpa_ablate.py; 16 rows, ms per step; the program of 354f74dae9a):

| left out | 4K | 32K | 131K | 1M | without KV reads: 4K | 32K | 1M |
|---|---|---|---|---|---|---|---|
| nothing | 18.9 | 22.5 | 35.0 | 167-176 | 18.74 | 20.51 | 92.1 |
| exp | 18.6 | 22.3 | 34.8 | 163.6 | 18.36 | 19.23 | 52.0 |
| Q @ K^T | | | | | 18.50 | 19.96 | 79.7 |
| e @ V | | | | | 18.62 | 20.13 | 80.9 |
| row sums of e | | | | | 18.70 | 20.45 | 90.6 |
| these four | 18.5 | 22.1 | 34.8 | 169.0 | 18.21 | 18.52 | 28.0 |
| the leaders' sums | | | | | 18.34 | 20.18 | 91.8 |
| the prep cores' sums | | | | | 18.64 | 20.44 | 91.9 |
| all | 18.1 | 21.7 | 34.3 | 168.5 | 17.72 | 17.97 | 27.4 |

- With every row reading its own blocks the attention's compute costs at most 0.8 ms per step at any context: the reads bind. It
  binds where rows share their reads (speculation, 131K and up). 1M varies by 5 % between runs of the same program.
- Per KV block and row (2.75 us): exp 1.49, Q @ K^T 0.46, e @ V 0.42, row sums 0.05, inits, packs and waits 0.37.
- 8-row tiles alone halve the exp and the packs, not the products: an MVMUL that adds to the 8 DEST rows of the one before waits, so a
  weight tile costs the same as at 16 rows (tests/probe/mm.py). With dims 16-31 going to other DEST rows (tt/kernels/decode/attend.hpp) that
  wait should go. Estimate per block: 2.75 -> 2.0 us with 8-row tiles, -> 1.1 us with that order and the prefill's cubic exp.

Built, 16 rows, ms per step without the sampler, blocks of every row contiguous over the banks:

| | 4K | 32K | 131K | 1M | without KV reads: 4K | 32K | 131K | 1M | bits |
|---|---|---|---|---|---|---|---|---|---|
| 8-row tiles, tokens outside zeroed on the SFPU | 18.3 | 21.8 | 34.3 | 162.7 | 18.0 | 19.3 | 24.2 | 70.7 | same |
| products in halves, cubic exp, inits per chunk | 18.1 | 21.7 | 34.3 | 166.4 | 17.8 | | | 48.6 | new |
| partial sums in strips of 8 x 16: 9 copies for 8 members, not 40 | 17.9 | 21.5 | 34.0 | 166.2 | 17.6 | 18.3 | 21.0 | 48.4 | same |
| one multicast of all queries (16 x 2 followed each other for up to 25 us) and KV packets over the freer NoC, 8 in flight | 16.6 | 20.1 | 31.3 | 150.1 | | | | | same |

| before -> after, ms per step (floor) | 4K | 32K | 131K | 1M |
|---|---|---|---|---|
| 1 row | 14.15 -> 14.13 (13.9) | 14.34 -> 14.33 (14.1) | 15.06 -> 15.01 (14.8) | 23.2 -> 21.7 (21.1) |
| 4 rows | 14.99 -> 14.46 (14.1) | 15.94 -> 15.30 (14.9) | 19.37 -> 18.92 (17.6) | 51.4 -> 44.8 (43.0) |
| 8 rows | 15.64 -> 15.43 (14.4) | 17.48 -> 17.07 (16.0) | 23.90 -> 22.71 (21.4) | 95.2 -> 79.9 (72.1) |
| 16 rows | 18.89 -> 16.58 (15.0) | 22.50 -> 20.10 (18.2) | 35.06 -> 31.28 (29.0) | 175.3 -> 149.9 (130.4) |
| 16 rows, blocks in random order (before: with the 8-row tiles) | 18.22 -> 16.89 | 22.10 -> 20.34 | 34.90 -> 32.68 | 153.0 -> 143.3 |
| speculation, 1 request of 16 rows, KV ring of 5 (after only) | 16.9 | 17.7 | 20.8 | 48.8 |

Accuracy, before -> after, same 5443 positions (test_decode_model.py acc, 2048 steps): KL mean 0.00258 -> 0.00240, p95 0.00552 -> 0.00573, top-1
98.92 -> 98.97 %; served (test_served_accuracy.py, 2790 positions): 0.00206 -> 0.00210, 0.00397 -> 0.00395, 99.18 -> 99.25 %. p95 is a little
above the 0.0055 of the program before; resampled over the text, the difference is within the noise. At 8K to 32K (test_long_accuracy.py) see the bounds
below: the change is as large as that of changes that lose no precision.

#### Accuracy bounds
From the program before the 8-row tiles (425f99a9c64). The same version gives the same numbers in every run; another version does not, even at equal
precision. The spread comes from that program with the partial sums added in reversed order (at the leaders, at the prep cores, at both).

| test | positions | KL mean | KL p95 | top-1 % |
|---|---|---|---|---|
| short: test_decode_model.py acc (2048 steps), reference | 5443 | 0.00258 | 0.00552 | 98.92 |
| 32K: test_long_accuracy.py, reference | 2080 | 0.00135 | 0.00551 | 99.09 |
| 32K, reversed at leaders / prep cores / both | 2080 | 0.00143 / 0.00154 / 0.00142 | 0.00587 / 0.00615 / 0.00568 | 99.09 / 99.09 / 98.94 |

Rule at 32K: KL mean at most 0.00154, p95 at most 0.00615, top-1 at least 98.94 %; the test cannot resolve less. Beyond that, compare with the
reference position by position and find the cause. At short positions the spread is known from one sample only (table below): a value worse than the reference needs that
paired comparison (32-position blocks resampled; the attention in 8-row tiles: p95 +0.0002, interval -0.0005 to +0.0006).

KL mean / p95 / top-1 % by the exp of the attention. "Reversed" is the program before the 8-row tiles with its partial sums added in reversed order
at the leaders and the prep cores: exact exp, so what it changes is chance. Its short row is one sample: the order at the prep cores changes nothing there.

| | exp cycles, 4 tiles | bf16 results unlike the exact exp's | short, 5443 | 32K, 2080 | 131K, 4075 |
|---|---|---|---|---|---|
| before the 8-row tiles (exact exp) | | 0 | 0.00258 / 0.00552 / 98.92 | 0.00135 / 0.00551 / 99.09 | 0.00147 / 0.00589 / 99.07 |
| the same, reversed | | 0 | 0.00282 / 0.00567 / 98.88 | 0.00142 / 0.00568 / 98.94 | 0.00141 / 0.00591 / 99.04 |
| 8-row tiles, LLK's exact exp | 1076 | 0 | 0.00288 / 0.00527 / 98.90 | 0.00125 / 0.00511 / 99.13 | 0.00141 / 0.00593 / 99.04 |
| 8-row tiles, cubic (this code) | 493 | 0.95 % | 0.00240 / 0.00573 / 98.97 | 0.00145 / 0.00597 / 99.09 | 0.00142 / 0.00601 / 98.99 |
| 8-row tiles, quartic in 14 instructions (96f2fbb970e, not taken) | 493 | 0.02 %, by 1 ulp | 0.00302 / 0.00611 / 98.93 | 0.00142 / 0.00550 / 99.18 | 0.00142 / 0.00588 / 99.02 |

p95 by range at 131K (positions in K; the first two ranges are the same tokens as in the 32K test):

| | 8-12 | 12-24 | 31-49 | 49-82 | 82-123 | 123-160 | above the first row |
|---|---|---|---|---|---|---|---|
| before the 8-row tiles | 0.00356 | 0.00416 | 0.00651 | 0.00374 | 0.01003 | 0.00668 | |
| the same, reversed | 0.00430 | 0.00466 | 0.00702 | 0.00477 | 0.01052 | 0.00629 | 5 of 6 |
| LLK's exact exp | 0.00361 | 0.00427 | 0.00680 | 0.00411 | 0.01023 | 0.00648 | 5 of 6 |
| cubic | 0.00388 | 0.00500 | 0.00716 | 0.00456 | 0.01092 | 0.00688 | 6 of 6 |
| quartic | 0.00434 | 0.00402 | 0.00595 | 0.00458 | 0.01056 | 0.00621 | 3 of 6 |

So "no range above the program before" is a bound that the exact exp misses as well; these texts do not separate the exps. On the short text the quartic
is the highest of the five in mean and p95; paired with the exact exp: mean +0.00013 (-0.00033 to +0.00078), p95 +0.00084 (+0.00007 to +0.00128),
and the reversed order against the same exact exp: p95 +0.00040 (+0.00007 to +0.00128). Most of the mean comes from one text (agent_jinja).
Times of cubic and quartic are equal within 0.02 ms: 1 row 14.13 / 14.32 / 15.01 ms at 4K / 32K / 131K, 16 rows 16.59 / 20.09 / 31.27,
speculation lane 16.93 / 17.69 / 20.80.

The exp has no clamps. Scores of attended tokens are within 43.8 (|q| and |k| are bounded by the norms); the sequence is good to 87. Tokens a row does not
attend can hold stale or half-written K, whose score can be anything: beyond 87 the result is garbage, from about 1e30 on inf, also for negative scores.
It stays in that token's column (each output column of Q @ K^T uses the K of one token; probed with the quartic, tests/probe/exp8.py of 96f2fbb970e: no other lane changes), and
drop_columns then writes 0, by assignment, not by a product. The prefill's short exp (PF_EXP=1) is no substitute: it has the bits of LLK's exp for
16-bit DEST, a quadratic with relative error 2e-3, and differs from the exact exp in 20 % of the bf16 results (numpy model).

What separates 16 rows from the DRAM floor, worked out from the times above and the probe's rates, not measured part by part (7594f94443e):

| ms | 131K, contiguous / random blocks | 1M, contiguous / random blocks |
|---|---|---|
| floor: weights 13.8 + KV 15.2 / 116.6 at 512 GB/s | 29.0 / 29.0 | 130.4 / 130.4 |
| the rest of the step that no read hides, taken as the gap at 4K | 1.6 / 1.9 | 1.6 / 1.9 |
| KV slower than 512 GB/s: remainder | 0.6 / 1.8 | 18.7 / 11.1 |
| KV rate that this means, GB/s | 491 / 459 | 441 / 468 |
| KV rate of the probe, GB/s (32 blocks per row and core) | 502 / 470 | 502 / 470 |
| step | 31.3 / 32.7 | 150.7 / 143.3 |

With random blocks the program reads as fast as the probe: the loss is banks and NoC. With contiguous blocks at 1M it is 16 ms slower than the
probe predicts, cause unknown; the time test repeats 256 blocks, and a core stays on one bank for 128 blocks where the probe has 32.

Fault found on the way (four groups, 7 of 24 trials wrong on bringup): masked tokens were multiplied by 0 after the exp, and inf * 0 = NaN. Tokens
outside a row's range must be written as 0. That the inf came from a tail block read while another core rewrote it is inferred.

KV reads alone (tests/probe/kv_seq.py: 64 cores, 16 users, the program's order), GB/s with contiguous / random blocks: NoC0 only 371 / 387;
every second block over NoC1, 4 packets in flight (as before) 424 / 444, 8 in flight 402 / 441; the NoC with fewer in flight, 4 packets
472 / 456, 8 packets 502 / 470, 12 packets 499 / 475. A fixed share holds NoC0 to the pace of NoC1. Packets of 8.5 or 11.4 KB gain nothing.
A longer KV ring gains at most 0.2 ms at 16 rows (5 to 10 blocks).

## Speculative decoding with the DFlash-2 drafter (design; built only if the measured acceptance pays)
Semantics of the drafter: reference/DRAFTER.md. Estimate at 1 user, K = 15: verify 17.9 ms (16 rows) + accept 0.1 + drafter 3 ms, one
host exchange per cycle; at an acceptance length A the time per token is about 21 / A ms against 14.2 now.

One cycle, one trace, no host in between:
1. **Verify**: the decode program with GROUPS: rows of a request are its last committed token and its drafts, at consecutive positions,
   over the request's own blocks. Row r sees the K, V rows of its group up to itself, because the core that holds the last block inserts
   them before the query runs (sdpa_n.cpp). The bytes are the ones a one-row step would have stored, so the logits must be those of
   one-row steps bit for bit (tests/test_verify.py). K, V of rejected rows stay behind and are overwritten by the next cycle.
2. **Draw**: the device sampler as it is. A draw depends on (seed, token index) only, so row r draws what plain decoding would draw at
   that index: the text of a speculated request equals its plain text, token for token, sampled or greedy.
3. **Accept** (one RISC on the sampler's hub): drafts equal to the draws in a row, + 1. New anchor = the draw after them.
4. **Draft**: context K, V of the accepted rows from the taps (outputs of layers 1, 13, 25, 37, 49, written to DRAM by the verify),
   then 16 rows (anchor + masks) through 5 layers, the target's head, the best 16 per row, the pair selector and the walk.
   Writes the next cycle's tokens and positions where the verify reads them.
5. The host reads draws, counts and the next drafts: 48 words.

Rows: 16 = users x (1 + K): K = 15 for 1 user, 7 for 2, 3 for 3-4; from 5 users on the plain lanes. Requests that the host must sample
(penalties, logprobs, grammars) decode plainly, as now. Drafter K, V: paged beside the target's (same block ids, 5 layers x 2 heads per
chip), so prefix reuse and preemption need nothing new; a position without them only costs acceptance.
Plugin contract: custom_class drafter, accept_modes argmax_ids + logits, spec_ids_are_sampled, supports_narrow_decode, k_by_rows
((1, 15), (2, 7), (4, 3)); the verify is answered from the result computed at proposal time (section 4a).

Status 2026-12-26 03:28Z: steps 1-3 built and tested (tests/test_verify.py, all cases): 16 rows in groups of 3 to 16 at tile, block and window
boundaries give the logits of one-row steps bit for bit after rejected drafts were written at the same positions, the next token from the
stored KV too; acceptance right for greedy and seeded requests. Verify with the sampler at ~2400 tokens of context: 19.5 ms for 16 rows.
Steps 4-5 wait for the measured acceptance.

Served path, 2026-12-26 04:30Z, commit bef1fded215: tt/speculator.py (host) and SpecLane in tt/generator.py. The device's cycles give a request's
text as a stream (a draw depends on seed and index only), the plugin's verify steps take tokens from it, and the next cycle starts as soon
as a record arrives. tests/test_speculator.py on the boards, without a drafter: 114 requests in three random schedules (1 to 9 users, aborts,
host-sampled requests, greedy and sampled) all equal their plain text; the first run differed in 11 of 38 because the accepted anchor was not
left where the verify reads it (accept.cpp). Host step = device cycle: 19.3 / 19.0 / 18.8 ms at 1 / 2 / 4 users, so the host adds nothing.

**5 to 8 users (8c24fca0156): 8 groups of 2 rows, one draft each.** Verify step, ms, 8 groups of 2 / 4 groups of 4: 18.33 / 17.80 at 4K, 19.40 / 18.31 at 32K, 27.24 / 22.30 at 131K, 93.7 / 57.3 at 1M (8 users' KV); the drafter
adds about 2.4. Same bits as one-row steps at all positions tried, up to 1M (tests/test_verify.py). On GPQA replies 1.82 tokens per cycle and user (8 replies, 1.76 to 1.89), so per token and user, against
8 plain rows (expected above 4K):

| ms per token | 4K | 32K | 131K | 1M |
|---|---|---|---|---|
| plain, 8 rows | 15.4 | 17.1 | 22.7 | 79.9 |
| with one draft | 10.9 | 12.0 | 16.3 | 52.8 |

Off from 16:00Z on 2026-12-26 until the drafter had room for the blocks of 8 long contexts (DRAFT.md, Context K, V; tests/test_draft_groups.py, because texts stay right when only drafts are wrong).

**32 rows: 16 groups of 2 (9 to 16 users), 8 groups of 4 (5 to 8 users). Bound on paper, 2026-12-26.** From the measured timeline of the 16-row program without speculation at 4K (5e8010d65c4: 16.59 ms, a sliding-window layer 294.7 us;
8 rows 15.44 ms):

| | 16 rows, measured | 32 rows, expected | why |
|---|---|---|---|
| layer, us | 295 | ~395 | twice the activation bytes on the NoC and the links, twice the tiles in the FPU; the weights' DRAM time does not grow |
| verify, 52 layers and head, ms | 16.6 without sampler | ~21 | |
| sampler, acceptance | ~1 | ~1.1 | two samplers of 16 rows |
| drafter | 2.4 | ~4.6 | two launches of 16 rows |
| cycle at 4K | 19.8 | **~27 (25 to 29)** | limit to keep it: 27; break-even with 16 plain rows at 1.82 tokens per cycle: 30 |

So the bound does not exclude 27 ms and does not promise it: built. Hours for the bound: at most 1 estimated, 0.3 taken.

Measured, 2026-12-26 17:50Z (tests/test_lanes.py: whole cycles with the drafter, every request sampled, blocks of its own, all at the same position):

| ms per cycle | 4K | 32K | 131K | 1M |
|---|---|---|---|---|
| 32 rows, 16 groups of 2 | 27.9 | 30.7 | 43.6 | 156.8 |
| limit to keep it | 28 | 32 | 45 | - |
| 32 rows, 8 groups of 4 | 27.1 | 28.4 | 35.4 | 97.8 |
| 16 rows, 8 groups of 2 | 19.5 | 21.1 | 27.5 | 84.4 |
| 16 rows, 1 to 4 groups | 19.2 | 20.0 | 23.5 | 55.0 |

Taken. Per token and user, from 1.82 tokens per cycle with 2 rows and 2.9 with 4, not from served text: 9 to 16 users 15.3 / 16.9 / 23.9 ms at 4K / 32K / 131K against 16.6 / 20.1 / 31.3 of plain decoding;
5 to 8 users 9.3 / 9.8 / 12.2 / 33.7 with 4 rows against 10.7 / 11.6 / 15.1 / 46.4 with 2 rows. The host chooses the lane with the times of its number of groups (generator.py, spec_lanes). With 9 to 16 users
at 4K the margin is thin: the plain times are from before the root's change, which takes about 0.6 ms from them too, so there the lane gains about 4 %, and below about 1.74 tokens per cycle it loses
(tests/test_speculator.py saw 1.62 with 16 users and short prompts, where a cycle takes 25.2 ms). From 32K on it gains clearly.

Tests: tests/test_verify.py 32 (every row the bits of a one-row step, to 1M), tests/test_draft_groups.py 40 32:16 32:8 (drafts and residuals of a request as alone), tests/test_spec_deep.py (24 cases of 1 to 16 users,
all texts the plain ones; 1.80 to 1.91 tokens per cycle with 10 and 16 users, 3.13 to 3.48 with 5 and 8). The lanes of 1 to 16 rows give the same logits and texts as before, 16 plain rows in 15.9 ms instead of 16.5 (the root, below).

Against the bound, at 4K: the verify without sampler takes 22.0 ms (21 expected), layer 1, a sliding-window one, 381 us (395 expected); about 2.2 ms are left for the longer reads of the 13 full-attention layers, the head (0.7 by DRAM alone) and the step's start and end (0.6 assumed). What stood in the way: the helpers read their activations at the wrong
place (NaN in every row), and the norms' root polled and cleared 832 words per norm: looking at the last row only saves 1.4 ms with 32 rows and 0.3 with 16. L1: buffers of different phases share space, two users per prep core,
the taps go to DRAM, the weight ring is 554 KB instead of 755. About 1.5 hours for the build, between the drafter's fixes; no estimate was written down before.

Second round for the 32-row cycle, from 2026-12-26 19:55Z. Bounds from the timeline of 97430cbba8a (4K, 32 rows: 22.0 ms, a layer 381 us, DRAM idle for 178 us of it); hours of code and host tests, estimated ones were not written down:

| attempt | expected at 4K, ms per cycle | measured | hours |
|---|---|---|---|
| 26bd5bde1a6: a collector's data and its counter on one linked path, so no wait for the data to leave before the counter goes | up to 1, less at 16 rows | the three together: 22.05 -> 19.69 ms per step at 32 rows, 16 rows 16.35 -> 16.32 (without sampler) | 0.1 |
| 65c8ee3627c: pairs of rows (4 in full-attention layers from 64 blocks on) share their KV reads in every layer, blocks end to end over the cores | 0.8 to 1.0 | | 0.15, and 0.2 for its fault (below) |
| the same commit: the queries of the two users of a prep core in two flights, and Q, K, V of both before the gates | 0.5 | | |
| c56f955f4ed: one drafter launch of 32 rows in place of two (DRAFT.md) | 1.2 to 1.5 (first bound 2.3, from bfp8 times) | whole cycle, all attempts: 16 x 2 27.60 -> 23.46 ms, 8 x 4 27.65 -> 23.13; about 1.8 to 2.2 of it is this one, by subtraction | 0.3 |
| outside the layers: 2.35 ms where 0.6 were expected | 1.1 not explained yet | not built: 0.95 ms at 16 and at 32 rows, about 0.7 of it the head's own DRAM time | 0.05 |

Whole cycles as in the table above (tests/test_lanes.py, b54c29d340d):

| ms per cycle, before -> after | 4K | 32K | 131K | 1M |
|---|---|---|---|---|
| 32 rows, 16 groups of 2 | 27.9 -> 23.8 | 30.7 -> 27.6 | 43.6 -> 40.2 | 156.8 -> 154.3 |
| 32 rows, 8 groups of 4 | 27.1 -> 23.3 | 28.4 -> 25.2 | 35.4 -> 32.2 | 97.8 -> 94.5 |
| 16 rows, 8 groups of 2 | 19.5 -> 19.3 | 21.1 -> 20.8 | 27.5 -> 27.3 | 84.4 -> 84.2 |
| 16 rows, 1 to 4 groups | 19.2 -> 18.9 | 20.0 -> 19.8 | 23.5 -> 23.3 | 55.0 -> 54.7 |
| 8 rows | 17.3 -> 17.2 | 17.7 -> 17.3 | 19.6 -> 19.1 | 35.4 -> 34.9 |

The 2.35 ms outside the layers came from taking layer 1's 381 us for all 52. Timeline of 00c3ee43468 at 32 rows: a sliding-window layer 352 us, a full-attention one 377, DRAM idle 107 us per layer (178 before), 0.82 of the floor. 1 / rms
reaches the strips 17 to 21 us after the sums at the first and third norm (3 at the others), behind the activations' multicasts; the products that need it end later, so nothing waits for it.

The collectors' order, after a review: strip 0 got the last counter of a gather before strip 1's data had left the collector, so a stream could in
principle have overwritten a slice on its way; only timing prevented it. Now both strips' data leaves first (cast_all, 9ad07ba5d52; the drafter had it
since c56f955f4ed). Expected up to 0.05 ms per step; measured on plain lanes 15.82 ms at 16 rows (15.85 before), 14.73 at 8 (14.73), same logits.
0.1 hours.

**K, V of decode and prefill.** tests/test_draft_lane.py found positions (3 of 95 at 9000 tokens, 7 at 8180) where the drafter's context differs by
more than 50 % between the two, and the model's own K, V as much. No fault: against fp32 (long32k, positions 8100 to 8299 and 30000 to 30199, the
13 full-attention layers, one token per step against prefill) both are equally far off, at mostly the same positions:

| against fp32 | median K / V | mean | positions with a layer over 0.5 | mean in layer 3 / 27 / 51 |
|---|---|---|---|---|
| 8100: decode | 0.017 / 0.020 | 0.056 | 25 of 200 | 0.012 / 0.050 / 0.128 |
| 8100: prefill | 0.016 / 0.019 | 0.051 | 25 of 200 | 0.011 / 0.038 / 0.123 |
| 30000: decode | 0.023 / 0.030 | 0.098 | 57 of 200 | 0.014 / 0.063 / 0.246 |
| 30000: prefill | 0.021 / 0.028 | 0.094 | 55 of 200 | 0.012 / 0.060 / 0.230 |

The error starts at 1 % and grows from about layer 20 on at these positions, the norm of K, V there is ordinary (0.7 to 1.2 of the median), and nothing
changes at 8192 (15 of 92 positions before, 10 of 108 after, on both paths). Prefill gives the same bits in every chunking tried. Decode is
the worse one by 5 to 10 % in the mean. The test's bound follows from this: the context may be off by 0.1 + twice the model's own difference. 0.5 hours.

**A fault in the storing of K, V**, found by tests/test_verify.py 32, there since the rows of a unit share their blocks (34d0fe80ae8, 2026-12-26 04:37Z). When a unit crossed a multiple of 64 blocks, the core of the block before it took the page
of its next entry, 64 blocks further on. Up to 16 rows this needs a full-attention layer and a group that starts in block 64 or later: 16384, 24576, .. tokens. Up to 3 rows were not stored, and the write went where the entry pointed: block 0 if
empty, but the host's table kept the blocks of a longer request that had had the rows before, so it could be a block of another request. In the lane of 32 rows the entry was not even read at multiples of 131072: a write anywhere, then NaN in
every row. Fixed in 11b3b1d6cbb (a5e089cf685 on bringup: the store takes its own block's entry) and 629768a6370 (a lane starts with an empty table). The tests had missed it: the right K, V of the run before were still there, and no text ran past 16384.

Long contexts, 2026-12-26 05:10Z. The 16 rows of a verify each read their request's KV blocks: 16 times the same bytes. Since 4bd35e30766 the
rows of a group share the reads in units of 4 in full-attention layers from 64 blocks (8192 tokens) on: a unit has one core order, each block is read
once and four rows attend to it. Units of 16 would need 160 KB for the rows' partial sums and gain nothing: without any KV read the step takes
27.3 ms at 131K, so the compute binds.

| 16 rows, ms per step with the sampler, 1 request | 4K | 32K | 131K | 1M |
|---|---|---|---|---|
| every row reads (as 16 users; without sampler) | 18.9 | 22.5 | 35.2 | 166.8 |
| units of 4 rows, KV ring of 6 blocks | 20.3 | 22.3 | 29.5 | 95.6 |
| the same, ring of 5 blocks (L1 for the drafter) | 20.3 | 22.2 | 29.9 | 99.2 |

Estimated 31 at 131K; hours 1.0 / 0.6. tests/test_verify.py (29 cases up to 1M, rejected drafts written before, idle rows): bits of one-row steps.
Drafter: 2.83 ms per launch (DRAFT.md). Expected ms per token at 1 user, K = 15, 4.07 tokens per cycle: 5.7 at 4K, 8.0 at 131K; at 1M 25
against 23.2 of plain decoding, so near the longest contexts a request should decode plainly.

**The rows of a unit as one tile, 2026-12-27 03:05Z** (tt/kernels/decode/attend_unit.hpp, `MUSE_JOINT`). In the full-attention layers from 8192 tokens on, 4 rows of a request shared their K, V reads, but the compute went over them one
after another and unpacked every K, V tile four times: about 1560 cycles per block and row, where the products need 384. Now the 4 rows are one tile of 32 rows: 32-row products (HiFi3, the same order of additions per element), the
scores' exp on the pack thread while the FPU works on the next two token tiles (DEST in two halves, each with a semaphore), and zeros instead of a shorter range for the tokens behind a row's own position. Same bits as one-row steps
(tests/test_verify.py). The compute is then faster than the reads of every 4 rows, so 8 rows of a request share them.

| 16 rows, 1 request, without sampler and drafter, ms per step | 4K | 32K | 131K | 1M |
|---|---|---|---|---|
| row by row | 16.41 | 17.18 | 20.30 | 48.23 |
| 4 rows as one tile, reads shared by 4 | 16.41 | 17.01 | 19.90 | 46.92 |
| reads shared by 8 (**kept**) | 16.41 | 16.80 | 18.64 | 34.52 |
| reads shared by 16, KV ring of 4 blocks instead of 5 | 16.41 | 16.78 | 18.65 | 36.08 |
| shared by 8, no K, V read at all | 15.70 | 16.22 | 17.79 | 33.56 |
| the same without exp | 15.69 | 15.98 | 17.07 | 27.48 |

**The other layers too (b179a4a3fc8).** In the sliding-window layers, and in the full-attention ones below 8192 tokens, every row still read its request's blocks for itself. Units of 4 rows there as well, the window's start cut by position. Expected 0.5 ms from 2K on
(no K, V read at all: 0.7); measured, same conditions:

| 16 rows, ms per step | 2K | 4K | 32K | 131K |
|---|---|---|---|---|
| 1 request, before -> after | - | 16.41 -> 15.99 | 16.80 -> 16.63 | 18.64 -> 18.40 |
| 4 requests | - | 16.28 -> 15.89 | 16.89 -> 16.71 | 19.84 -> 19.57 |
| 8 rows, 1 request, row by row -> now | 15.27 -> 14.84 | 15.35 -> 14.86 | 15.58 -> 14.99 | 17.05 -> 15.83 |

Whole cycles with drafter and sampler (tests/test_lanes.py, 94f69271dce; before: the table of b54c29d340d above):

| ms per cycle, before -> after | 4K | 32K | 131K | 1M |
|---|---|---|---|---|
| 16 rows, 1 request | 18.9 -> 18.4 | 19.8 -> 19.2 | 23.3 -> 21.2 | 54.7 -> 37.7 |
| 16 rows, 2 requests | 18.9 -> 18.5 | 19.8 -> 19.2 | 23.3 -> 21.1 | 54.7 -> 37.6 |
| 16 rows, 4 requests | 18.9 -> 18.6 | 19.8 -> 19.6 | 23.3 -> 22.7 | 54.7 -> 51.6 |
| 16 rows, 8 requests | 19.3 -> 19.0 | 20.8 -> 20.8 | 27.3 -> 27.1 | 84.2 -> 83.2 |
| 8 rows, 1 request | 17.2 -> 16.8 | 17.3 -> 17.0 | 19.1 -> 18.1 | 34.9 -> 26.4 |

This is how the fault of the window's start came to light (REPORT.md, Defects): the rows' own path did not cut the window at positions 2048 to 2174. Estimated 2 to 3 h for both steps, took 1.3 h, most of it for L1: the drafter's buffers leave no room, and a buffer given two
descriptors lay at two addresses (now a host test, tests/test_decode_blocks.py).

Expected 0.5 / 2.1 / 17 ms less at 32K / 131K / 1M; the first bound left out that the reads, once per 4 rows, would bind next. L1: with the drafter's buffers the sums (72 KB) have no room of their own; they lie in ACT_H, which the SDPA
cores do not need from the attention's activations to the feed-forward's.
Not built: an exp by SFPLOADMACRO as in prefill. The SFPU keeps 4 templates, which gives 18 to 20 issue slots for two vectors instead of 28: at most 0.3 ms at 131K and 2.5 at 1M, with 1 or 2 users only; 1.5 h. The 32-row lane keeps
the row by row attention: its L1 is full, and the reads bind there (at most 1.7 ms of 32 at 131K with 8 users).
