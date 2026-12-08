# shared_input_reuse — device reports

## Blackhole p150b, 11×10 = 110 Tensix cores — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores, firmware 19.7.0, AICLK 1350 MHz |
| build | Release |
| metric / method | DEVICE KERNEL DURATION [ns]; streamed: median of 10 rounds × 5 launches (`test_shared_input_reuse_device_perf`) or of 10 interleaved windows × 5 launches (`test_shared_input_reuse_regimes`, 3 passes); window sweep: median over 3 DRAM placements (a pad tensor shifts every buffer by a different page count) of the median of 3 interleaved windows × 5 launches, [min–max] = speedup range over the placements |

### Streamed shared input (`test_shared_input_reuse_device_perf`, CLI defaults)

- worker rectangle: 22 Tensix cores (2 × 11 grid); injector = top-left (0,0)
- shared input: a large matrix [R=9728, C=128] = 1216 tiles (2.38 MB bf16), streamed in 19 chunks of 16×4 = 64 tiles
  (cb_in holds one chunk — L1 can't hold the whole input)
- job: fold the whole stream into 1 running tile-sum/core in DEST (output = 22 tiles << input); rounds=10x5
- metric: DEVICE KERNEL DURATION [ns], median over rounds (±% = pstdev/median)
- baseline reads the whole 2.38 MB stream from DRAM on every core (22× = 52.2 MB of DRAM reads); mcast
  reads each chunk once on the injector and NoC-broadcasts it, so DRAM sees the stream once.

| variant | ns/op | ±% | vs per_core_dram |
|---------|-------|----|------------------|
| per_core_dram | 134895.0 | 0.2 | 1.00x |
| mcast | 76966.0 | 0.1 | 1.75x |

### Chunk-size sweep (same 1216-tile stream unless noted)

| chunk tiles | chunks | per_core_dram ns | mcast ns | speedup | source |
|---|---|---|---|---|---|
| 1 (`d_cols` = 1) | 1216 | 496 398 | 782 763 | 0.63x (0.634x, 3 passes) | regime `does_not_help_chunk1tile_1216tiles` (assert <= 1.0) |
| 2 (`d_cols` = 2) | 608 | 282 482 | 422 644 | 0.67x | `SIR_CHUNK_ROWS=1 SIR_D_COLS=2 SIR_CHUNKS=608` device_perf |
| 4 | 304 | 167 616 | 247 001 | 0.68x | `SIR_CHUNK_ROWS=1 SIR_CHUNKS=304` device_perf |
| 8 | 152 | 134 290 | 157 157 | 0.85x (0.854–0.855x) | regime `measure_chunk8tiles_1216tiles` (BH: does_not_help, assert <= 1.0) |
| 16 | 76 | 135 477 | 110 772 | 1.22x (1.222–1.225x) | regime `measure_chunk16tiles_1216tiles` (logged only — verdict differs by arch) |
| 32 | 38 | 135 395 | 87 522 | 1.55x | `SIR_CHUNK_ROWS=8 SIR_CHUNKS=38` device_perf |
| 64 | 19 | 135 031 | 76 977 | 1.75x (1.754–1.756x) | regime `helps_chunk64tiles_1216tiles` (assert >= 1.375) |
| 128 (1280 tiles) | 10 | 147 816 | 76 446 | 1.93x | `SIR_CHUNK_ROWS=32 SIR_CHUNKS=10` device_perf |

Regime rows: median over 3 passes of the median of 10 interleaved windows × 5 launches (speedup min–max over the
passes in parentheses).

### Reading it

- Crossover between 8- and 16-tile chunks on BH p150b, vs ~32 tiles on WH B0 n150: 16-tile chunks lose on
  WH B0 (0.93x) and win on BH p150b (1.22x).
- `per_core_dram` is flat at ~134–135 µs for 8- to 64-tile chunks: 22 readers × 2 490 368 B = 54.8 MB at
  ~405 GB/s regardless of chunk size. Below 8-tile chunks it is not (4 tiles 168 µs, 2 tiles 282 µs, 1 tile
  496 µs): with one chunk in flight per read barrier the per-core reads become latency-bound.
- `mcast` grows by ~0.55–0.61 µs per extra chunk (the per-chunk ack-and-broadcast handshake), about the same
  as WH B0 n150 (~0.48–0.60 µs). What differs is the injector's stream itself: ~66 µs for 2.49 MB on BH p150b
  vs ~180 µs on WH B0, leaving room for ~115 handshakes under the baseline instead of ~45.

### Resident window, one-shot broadcast

`out = x * w`: x [R, W] and w [1, W] are Layout::TILE bf16 in DRAM (TensorMemoryLayout::INTERLEAVED). x's
tile-rows are split over a rectangle of Tensix cores (contiguous tile ids per core; reader NoC 0, writer NoC 1,
8-tile blocks, 2 blocks deep); every Tensix core keeps all W/32 tiles of w resident in L1 (a 2048-byte tile per 32
elements of w). `r` = window bytes ÷ x bytes per Tensix core = 1 ÷ tile-rows of x per Tensix core.
`per_core`: every Tensix core reads w from DRAM after its first x block. `oneshot_mcast`: the top-left Tensix core
reads w in 32-tile chunks and multicasts each chunk to the rectangle, then multicasts a semaphore set (chunks
landed); no handshake. `lockstep_mcast`: the same with an ack-then-broadcast handshake per chunk, and the whole
window before the first x block.

Sweep (`test_shared_input_reuse_window_sweep`, 32-tile chunks; GB/s = x read + out write ÷ `per_core` time):

| Tensix cores | window tiles (bytes) | x MiB | x tile-rows per Tensix core | r | per_core ns | oneshot_mcast ns | lockstep_mcast ns | oneshot speedup | lockstep speedup | per_core GB/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 1 (2 048 B) | 16.0 | 512 | 0.002 | 122 778 | 112 904 | 110 686 | 1.09x [1.03-1.10] † | 1.11x [1.02-1.12] † | 273 |
| 16 | 1 (2 048 B) | 64.0 | 2048 | 0.000 | 379 121 | 360 556 | 354 644 | 1.05x [1.02-1.06] † | 1.07x [1.04-1.07] † | 354 |
| 16 | 8 (16 384 B) | 16.0 | 64 | 0.016 | 113 694 | 108 642 | 112 761 | 1.05x [0.98-1.05] | 1.01x [0.95-1.03] | 295 |
| 16 | 8 (16 384 B) | 64.0 | 256 | 0.004 | 370 196 | 363 976 | 358 256 | 1.02x [0.99-1.02] | 1.03x [1.00-1.04] | 363 |
| 16 | 32 (65 536 B) | 16.0 | 16 | 0.06 | 113 964 | 104 210 | 103 750 | 1.09x [1.09-1.12] | 1.10x [1.09-1.10] | 294 |
| 16 | 32 (65 536 B) | 64.0 | 64 | 0.016 | 363 288 | 352 505 | 347 881 | 1.03x [1.01-1.04] | 1.04x [1.03-1.05] | 369 |
| 16 | 128 (262 144 B) | 16.0 | 4 | 0.25 | 123 374 | 109 583 | 108 468 | 1.13x [1.13-1.17] | 1.14x [1.12-1.18] | 272 |
| 16 | 128 (262 144 B) | 64.0 | 16 | 0.06 | 369 520 | 352 306 | 347 393 | 1.05x [1.04-1.06] | 1.06x [1.06-1.06] | 363 |
| 16 | 256 (524 288 B) | 16.0 | 2 | 0.50 | 138 557 | 117 581 | 114 623 | 1.18x [1.15-1.20] | 1.21x [1.20-1.21] | 242 |
| 16 | 256 (524 288 B) | 64.0 | 8 | 0.125 | 382 582 | 356 747 | 351 239 | 1.07x [1.07-1.08] | 1.09x [1.09-1.10] | 351 |
| 32 | 1 (2 048 B) | 16.0 | 256 | 0.004 | 92 139 | 92 305 | 91 332 | 1.00x [1.00-1.01] | 1.01x [1.00-1.02] | 364 |
| 32 | 1 (2 048 B) | 64.0 | 1024 | 0.001 | 403 458 | 374 540 | 364 082 | 1.08x [1.06-1.08] † | 1.11x [1.10-1.11] † | 333 |
| 32 | 8 (16 384 B) | 16.0 | 32 | 0.031 | 92 748 | 93 755 | 91 916 | 0.99x [0.99-1.00] | 1.01x [1.01-1.01] | 362 |
| 32 | 8 (16 384 B) | 64.0 | 128 | 0.008 | 385 882 | 377 110 | 365 097 | 1.02x [1.00-1.06] | 1.06x [1.03-1.10] | 348 |
| 32 | 32 (65 536 B) | 16.0 | 8 | 0.125 | 96 603 | 92 867 | 91 191 | 1.04x [1.04-1.04] | 1.06x [1.06-1.07] | 347 |
| 32 | 32 (65 536 B) | 64.0 | 32 | 0.031 | 363 702 | 358 132 | 354 018 | 1.02x [1.01-1.02] | 1.03x [1.02-1.03] | 369 |
| 32 | 128 (262 144 B) | 16.0 | 2 | 0.50 | 109 452 | 95 170 | 96 616 | 1.15x [1.15-1.16] | 1.13x [1.13-1.14] | 307 |
| 32 | 128 (262 144 B) | 64.0 | 8 | 0.125 | 361 529 | 360 272 | 355 837 | 1.00x [1.00-1.00] | 1.02x [1.00-1.02] | 371 |
| 32 | 256 (524 288 B) | 16.0 | 1 | 1.0 | 132 298 | 106 302 | 107 494 | 1.24x [1.23-1.25] | 1.23x [1.23-1.23] | 254 |
| 32 | 256 (524 288 B) | 64.0 | 4 | 0.25 | 376 770 | 366 255 | 366 385 | 1.03x [1.02-1.03] | 1.03x [1.02-1.04] | 356 |
| 64 | 1 (2 048 B) | 16.0 | 128 | 0.008 | 83 507 | 83 970 | 83 682 | 0.99x [0.99-1.00] | 1.00x [0.99-1.00] | 402 |
| 64 | 1 (2 048 B) | 64.0 | 512 | 0.002 | 366 269 | 367 221 | 368 701 | 1.00x [0.98-1.00] | 0.99x [0.99-1.00] | 366 |
| 64 | 8 (16 384 B) | 16.0 | 16 | 0.06 | 84 179 | 84 055 | 84 204 | 1.00x [0.99-1.01] | 1.00x [1.00-1.01] | 399 |
| 64 | 8 (16 384 B) | 64.0 | 64 | 0.016 | 360 593 | 368 462 | 371 026 | 0.98x [0.97-0.99] | 0.97x [0.97-1.00] | 372 |
| 64 | 32 (65 536 B) | 16.0 | 4 | 0.25 | 88 844 | 85 060 | 84 536 | 1.04x [1.04-1.05] | 1.05x [1.05-1.05] | 378 |
| 64 | 32 (65 536 B) | 64.0 | 16 | 0.06 | 356 886 | 362 774 | 361 454 | 0.98x [0.98-0.99] | 0.99x [0.99-0.99] | 376 |
| 64 | 128 (262 144 B) | 16.0 | 1 | 1.0 | 116 993 | 91 359 | 93 169 | 1.28x [1.28-1.29] | 1.26x [1.25-1.26] | 287 |
| 64 | 128 (262 144 B) | 64.0 | 4 | 0.25 | 361 945 | 365 046 | 357 418 | 0.99x [0.99-1.00] | 1.01x [1.01-1.01] | 371 |
| 64 | 256 (524 288 B) | 32.0 ‡ | 1 | 1.0 | 233 016 | 187 668 | 190 016 | 1.24x [1.24-1.25] | 1.23x [1.22-1.23] | 288 |
| 64 | 256 (524 288 B) | 64.0 | 2 | 0.50 | 394 477 | 374 116 | 368 857 | 1.05x [1.05-1.07] | 1.07x [1.06-1.07] | 340 |
| 110 | 1 (2 048 B) | 16.0 | 74.5 | 0.013 | 77 469 | 81 436 | 81 133 | 0.95x [0.95-0.96] | 0.95x [0.95-0.96] | 433 |
| 110 | 1 (2 048 B) | 64.0 | 297.9 | 0.003 | 300 815 | 303 110 | 302 907 | 0.99x [0.99-1.00] | 0.99x [0.99-0.99] | 446 |
| 110 | 8 (16 384 B) | 16.0 | 9.3 | 0.11 | 82 621 | 84 625 | 81 966 | 0.98x [0.97-0.98] | 1.01x [1.00-1.01] | 406 |
| 110 | 8 (16 384 B) | 64.0 | 37.2 | 0.027 | 305 572 | 305 380 | 305 069 | 1.00x [1.00-1.00] | 1.00x [1.00-1.00] | 439 |
| 110 | 32 (65 536 B) | 16.0 | 2.3 | 0.43 | 91 676 | 85 423 | 82 156 | 1.07x [1.06-1.08] | 1.12x [1.11-1.12] | 366 |
| 110 | 32 (65 536 B) | 64.0 | 9.3 | 0.11 | 316 508 | 307 863 | 306 179 | 1.03x [1.03-1.03] | 1.03x [1.03-1.03] | 424 |
| 110 | 128 (262 144 B) | 27.5 ‡ | 1 | 1.0 | 191 494 | 143 418 | 148 027 | 1.34x [1.33-1.35] | 1.29x [1.29-1.30] | 301 |
| 110 | 128 (262 144 B) | 64.0 | 2.3 | 0.43 | 362 135 | 313 462 | 317 848 | 1.16x [1.15-1.16] | 1.14x [1.14-1.14] | 371 |
| 110 | 256 (524 288 B) | 55.0 ‡ | 1 | 1.0 | 385 022 | 289 298 | 296 605 | 1.33x [1.33-1.33] | 1.30x [1.29-1.30] | 300 |
| 110 | 256 (524 288 B) | 64.0 | 1.2 | 0.86 | 444 045 | 339 609 | 348 007 | 1.31x [1.29-1.31] | 1.28x [1.26-1.29] | 302 |

‡ the 16 MiB point is below one tile-row per Tensix core, so the sweep raised it to one tile-row each (the x MiB
shown).
On 110 Tensix cores the tile-rows do not divide evenly (e.g. 2.3 = 256 tile-rows over 110 cores); r uses the mean.
† not a window effect, see "Reading it".

Regimes (`test_shared_input_reuse_regimes`, 10 × 5 launches, one placement, median of 3 passes):

| regime | case | per_core ns | lever ns | speedup (min–max over passes) |
|---|---|---|---|---|
| `window_helps_fullgrid_w128_r050` (assert >= 1.05) | 110 Tensix cores, 128-tile window, x [7040, 4096] = 55 MiB, r = 0.5 | 320 322 | oneshot 276 603 | 1.16x (1.156–1.159x) |
| `window_does_not_help_fullgrid_w8_r0125` (assert <= 1.07) | 110 Tensix cores, 8-tile window, x [28160, 256] = 13.8 MiB, r = 0.125 | 72 375 | oneshot 74 455 | 0.97x (0.967–0.974x) |
| `window_does_not_help_32cores_w128_r0125` (assert <= 1.11) | 32 Tensix cores (4 × 8), 128-tile window, x [8192, 4096] = 64 MiB, r = 0.125 | 361 345 | oneshot 358 824 | 1.01x (1.005–1.008x) |
| `window_does_not_help_lockstep_chunk1` (assert <= 1.0) | 110 Tensix cores, 32-tile window in 1-tile chunks, x [7040, 1024] = 13.8 MiB, r = 0.5 | 86 396 | lockstep 117 971 | 0.73x (0.732–0.733x) |

Chunk size at 110 Tensix cores, x 16 MiB (32-tile window) or one tile-row per Tensix core (256-tile window, 55 MiB);
`test_shared_input_reuse_window_sweep` with `SIR_WIN_CHUNK` = chunk tiles, median of 5 × 5 launches at one placement.
Each chunk size is a separate session:

| window tiles | chunk tiles (handshakes) | per_core ns | oneshot_mcast ns | lockstep_mcast ns | oneshot | lockstep |
|---|---|---|---|---|---|---|
| 32 | 1 (32) | 96 060 | 92 744 | 127 467 | 1.04x | 0.75x |
| 32 | 4 (8) | 93 166 | 84 285 | 91 782 | 1.11x | 1.02x |
| 32 | 8 (4) | 91 953 | 83 938 | 86 117 | 1.10x | 1.07x |
| 32 | 32 (1) | 91 313 | 85 251 | 82 405 | 1.07x | 1.11x |
| 256 | 1 (256) | 409 351 | 392 437 | 657 741 | 1.04x | 0.62x |
| 256 | 4 (64) | 395 171 | 312 548 | 372 593 | 1.26x | 1.06x |
| 256 | 8 (32) | 396 488 | 298 471 | 325 956 | 1.33x | 1.22x |
| 256 | 32 (8) | 385 727 | 289 764 | 296 370 | 1.33x | 1.30x |

### Reading it

- **The deciding quantity is r, not the Tensix-core count.** `per_core` adds one window of DRAM reads to every
  Tensix core on top of that core's own x read and out write, so the expected gain is about
  1 + r/2 when the stream is DRAM-bound. Measured: r ≥ 0.5 gives 1.05–1.34x (1.16–1.34x on the full grid,
  1.05–1.28x on 16–64 Tensix cores); r = 0.43 on the full grid 1.07x (64 KB window) to 1.16x (256 KB);
  r = 0.25 gives 0.99–1.13x; r ≤ 0.125 gives 0.95–1.09x, never a gain worth having. On the full grid at r = 1
  (128-tile window) `per_core` moves x read + out write + 110 windows = 86.5 MB in 191 µs (≈ 450 GB/s) and
  `oneshot_mcast` moves 57.7 MB in 143 µs (≈ 400 GB/s): both run at about the DRAM rate, and the windows are
  the difference.
- **Few Tensix cores with a long stream do not gain.** At 32 Tensix cores and 8 tile-rows each (r = 0.125)
  `oneshot_mcast` is 1.00–1.01x; at 64 Tensix cores and 4 tile-rows (r = 0.25) 0.99–1.04x. The same windows on a
  short stream (r ≥ 0.5) gain 1.15–1.28x, so it is the window's share of each core's bytes, not the core count,
  that decides.
- **Windows ≤ 16 KB (8 tiles) never gain** on ≥ 64 Tensix cores: 0.95–1.00x.
- **Waiting for the whole window costs nothing; the handshake does.** Every Tensix core's first tile-row needs
  all W/32 window tiles, so the stream stalls until the whole window is resident in every variant. With one
  32-tile chunk, `lockstep_mcast` matches or beats `oneshot_mcast`. Each ack-then-broadcast round costs
  ≈ 0.9–1.1 µs on 110 Tensix cores (lockstep − oneshot at the same chunk size ÷ handshakes): 32 handshakes cost
  +35 µs (0.75x of `per_core`), 256 cost +265 µs (0.62x). Tiny chunks also slow `oneshot_mcast` (256-tile
  window: 1.04x with 1-tile chunks vs 1.33x with 8- or 32-tile chunks).
- **† Narrow streams on 16–32 Tensix cores are timing-sensitive.** With a 1-tile (2 KB) window, x is one tile
  wide, and `oneshot_mcast` was 1.05–1.09x faster than `per_core` on 16 Tensix cores (1.08x on 32 Tensix cores at
  64 MiB). A 2 KB read per core cannot cost several µs: the per-core read shifts when each core starts, and the
  latency-bound one-tile-wide stream amplifies it. This is not a byte-count effect, so the rule above ignores it.

## Wormhole B0 n150 — regime measurements

`test_shared_input_reuse_regimes`; 16 Tensix cores (2 x 8), injector (0,0); bf16; median of 10 interleaved windows x 5 launches. Same-stream chunk-size sweep (1216 tiles; ranges are min-max over the 10 windows):

| chunk tiles | chunks | per_core_dram ns | mcast ns | speedup |
|---|---|---|---|---|
| 1 | 1216 | 632497 (631672-633217) | 905974 (905624-906628) | 0.70x |
| 2 | 608 | 384640 | 541511 | 0.71x |
| 4 | 304 | 253944 (252902-254823) | 353620 (353418-353820) | 0.72x |
| 8 | 152 | 214490 (213272-215400) | 262540 (262352-262734) | 0.82x |
| 16 | 76 | 205610 (204783-207063) | 221500 (221252-221660) | 0.93x |
| 32 | 38 | 208500 (207125-209495) | 200334 (199982-200628) | 1.04x |
| 64 | 19 | 255839 (253145-258434) | 191315 (190979-191756) | 1.34x |
| 128 (1280 tiles) | 10 | 287511 (281953-292885) | 198901 (198451-199062) | 1.45x |

Stream-length sweep at 64-tile chunks: 1 chunk 17856 -> 15268 ns (1.17x); 2: 28522 -> 24874 (1.15x); 4: 54526 -> 44359 (1.23x); 8: 107834 -> 83630 (1.29x); 40: 528122 -> 395822 (1.33x).

Test runs (helps / does_not_help speedup): 1.32x / 0.82x; 1.34x / 0.82x; 1.34x / 0.82x.
