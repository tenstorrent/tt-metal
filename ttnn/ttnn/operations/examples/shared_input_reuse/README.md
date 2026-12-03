# shared_input_reuse — read once, share many (shared-input DRAM-read amortization via multicast)

**Problem type:** redundant reads  ·  **Concept(s):** redundant-DRAM-read elimination via NoC multicast — (1) a streamed shared input, chunk by chunk with a handshake (the `mcast_pipe` helper); (2) a one-shot broadcast of a small window every Tensix core keeps resident in L1 ([second situation](#second-situation--a-resident-window-one-shot-broadcast))
**Measured on:** BH p150b 11×10 = 110 Tensix cores (`bh-50-special-adamjanovic-for-reservation-188663`, fw 19.7.0, 1350 MHz: streamed + resident window) · WH B0 n150 (regimes + chunk sweep) · WH B0 n150 resident-window regimes (`bgd-lab-22-special-adamjanovic-for-reservation-180289`, 8×8 = 64 Tensix cores, min–max of 4 runs)

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
A grid of worker cores all need the **same** multi-MB input to do their work — here a large shared
matrix `[R, C]` (≈2.4 MB), which is far larger than L1, so it is streamed through L1 in fixed-size
chunks (a common stream-through-L1 loop). The obvious way is to let *every* core read the whole stream
from DRAM. With `N` cores that is `N ×` the unique bytes — the same input fetched from DRAM `N` times —
and at scale the DRAM interface saturates.

## What this isolates — and how
- **Concept:** how the cores obtain a shared, re-read stream — each reads it from DRAM, vs. one core
  reads each chunk once and NoC-multicasts it to the rest (via the `mcast_pipe` `SenderPipe`/`ReceiverPipe`
  helper with a per-chunk semaphore handshake — the production forwarding pattern).
- **Isolation setup:** *DRAM-read / NoC-contention* row of the rule — the input is DRAM interleaved, the
  per-core job is trivial and identical in both variants, and only the read path differs. Geometry is a
  fixed **2 × grid_x** rectangle used by both variants, so core placement is not a hidden variable
  (contrast `noc_placement`, which isolates exactly *where* a fixed-work line sits).
- **The job (identical, both variants):** fold the whole streamed input into one running **tile-sum** using
  `add_tiles(acc_to_dest=true)` — a genuine **fp32** accumulation of **bf16** data (the running sum stays
  in the fp32 DEST adder and never round-trips through a bf16 Src register). Output is **one tile per
  core** — negligible next to the multi-MB read — so the kernel stays **read-bound**.
- **Why it's kernel-level:** read-per-core vs read-once-and-broadcast is a dataflow-kernel decision.

## The methods being compared
| Variant | What it does | Why it should differ |
|---|---|---|
| `per_core_dram` *(baseline)* | every core streams the whole input from DRAM itself | `N ×` the unique bytes; contends for the DRAM interface at scale |
| `mcast` | the top-left injector reads each chunk once and `mcast_pipe`-broadcasts it to the rest (self-excluded); receivers ack per chunk (double-buffered flow control) | DRAM sees the stream once; the copies travel core-to-core over the NoC |

`cb_in` is double-buffered (2 chunks) so the injector/reader fetches chunk `c+1` while compute folds `c`.

## CLI — measure your own shapes/params
```bash
python -m ttnn.operations.examples.shared_input_reuse [--chunk-rows 16] [--d-cols 4] [--chunks 19] [--trials 10] [--report PATH]
```
The streamed mode runs `test_shared_input_reuse_device_perf`, which prints its table and writes nothing unless
`--report PATH` (the test's `SIR_REPORT`) names a file. For the resident window, see the
[second situation](#cli-resident-window).

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--chunk-rows` | int | 16 | tile-rows per chunk |
| `--d-cols` | int | 4 | input width in tiles (tile-cols) |
| `--chunks` | int | 19 | number of chunks (rows / chunk-rows) |
| `--trials` | int | 10 | profiled rounds; report shows median |
| `--report` | path | *(print only)* | also write the Markdown report to this path |

## Measured result
*Illustrative — re-run the CLI for your box.* Shared input = 19×16×4 = 1216 tiles ≈ 2.4 MB bf16,
streamed in 19 chunks, on 22 Tensix cores (2×11).

`bh-50-special-adamjanovic-for-reservation-188663` · BH p150b 11×10 = 110 Tensix cores · 1350 MHz · firmware 19.7.0

```
shared_input_reuse  box=bh-50-…188663  arch=Blackhole  cores=22 (2x11)  injector=top-left
  variant          ns/op      vs per_core_dram
  per_core_dram    134895     1.00x
  mcast             76966     1.75x
```

**Reading of the result:** reading a shared stream from DRAM on every core is `N ×` redundant; reading
each chunk once on the injector and NoC-broadcasting it wins **1.75× on BH p150b** at the realistic
~2.4 MB / 22-core operating point. Note the device-time win is *smaller than the DRAM-read-count reduction* —
reading each chunk once on the injector instead of on every core cuts the per-tile DRAM read count by roughly
the multicast fan-out (~11× on this 22-core grid), but the device time is capped because the single injector
reads the whole stream serially and the bytes still cross the NoC (the mcast fan-out isn't free). It grows
with core count and with more concurrent injectors (one per independent stream in the real full-grid case).

## Correctness (both gates pass)
- **delivery** (full 2.4 MB stream): `mcast` output == `per_core_dram` output — proves the multicast hands
  every core the exact bytes the DRAM read would. (This is the meaningful gate; both do identical compute.)
- **structural** (small depth vs torch): the tile-sum matches the torch reference. All-ones input sums to
  the exact tile count (1216) — the fp32 accumulation does not saturate (a naive bf16-Src accumulator
  stalls at 256; `add_tiles(acc_to_dest)` keeps the sum in the fp32 DEST adder, so it's exact).

```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_shared_input_reuse.py::test_shared_input_reuse_delivery
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_shared_input_reuse.py::test_shared_input_reuse_structural
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_shared_input_reuse.py::test_shared_input_reuse_device_perf
```

## When it helps / when it does not
**Rule:** multicast the shared stream only when each chunk (one multicast, one handshake) is large enough to
amortize the per-chunk ack-and-broadcast round trip; crossover **~32 tiles per chunk on WH B0 n150**
(16 Tensix cores), **between 8 and 16 tiles per chunk on BH p150b** (22 Tensix cores).

Same 1216-tile bf16 stream (d_cols = 4 tiles) in every row unless noted; a page is one 2048-byte tile; only
the chunk size changes. The worker rectangle is 2 × grid_x Tensix cores on every board, injector at (0,0).

| Regime (chunk size · `chunk_rows × d_cols × chunks`) | WH B0 n150 · 2×8 = 16 Tensix cores | BH p150b 11×10 · 2×11 = 22 Tensix cores |
|---|---|---|
| **Does not help:** 1 tile (2 048 B) · `1 × 1 × 1216` | 632 497 → 905 974 ns **0.70×** | 496 398 → 782 763 ns **0.63×** |
| **Does not help:** 2 tiles (4 096 B) · `1 × 2 × 608` | 384 640 → 541 511 ns **0.71×** | 282 482 → 422 644 ns **0.67×** |
| **Does not help:** 4 tiles (8 192 B) · `1 × 4 × 304` | 253 944 → 353 620 ns **0.72×** | 167 616 → 247 001 ns **0.68×** |
| **Does not help:** 8 tiles (16 384 B) · `2 × 4 × 152` | 214 339 (213 654–215 695) → 262 332 (262 167–262 390) ns **0.82×** | 134 290 → 157 157 ns **0.85×** |
| **Does not help:** 16 tiles (32 768 B) · `4 × 4 × 76` | 205 610 → 221 500 ns **0.93×** | 135 477 → 110 772 ns **1.22× — helps on BH** |
| **Boundary (WH):** 32 tiles (65 536 B) · `8 × 4 × 38` | 208 500 → 200 334 ns **1.04×** (flat) | 135 395 → 87 522 ns **1.55× — helps on BH** |
| **Helps:** 64 tiles (131 072 B) · `16 × 4 × 19` (CLI default) | 255 592 (251 866–258 115) → 191 246 (190 730–191 830) ns **1.34×** | 135 031 → 76 977 ns **1.75×** |
| **Helps:** 128 tiles (262 144 B) · `32 × 4 × 10` = 1280 tiles | 287 511 → 198 901 ns **1.45×** | 147 816 → 76 446 ns **1.93×** |
| **Boundary** (smallest chunk where `mcast` wins) | ~32 tiles per chunk | between 8 and 16 tiles per chunk |

Cells are `per_core_dram → mcast` DEVICE KERNEL DURATION (WH parentheses: min–max over the 10 windows). BH p150b
1-, 8-, 16- and 64-tile cells: the regimes test, median over 3 passes (speedup min–max over the passes 0.634×,
0.854–0.855×, 1.222–1.225×, 1.754–1.756×); 2-, 4-, 32- and 128-tile cells: one `test_shared_input_reuse_device_perf`
run each (10 × 5 launches). Stream length matters much less than chunk size once chunks are large (WH B0 n150,
64-tile chunks: 1 chunk 1.17×, 4 chunks 1.23×, 19 chunks 1.34×, 40 chunks 1.33×).

**Why the boards differ:**
- The per-chunk handshake costs about the same on both boards: the `mcast` time grows by ~0.55–0.61 µs per extra
  chunk between 4- and 64-tile chunks on BH p150b, and ~0.48–0.60 µs on WH B0 n150 (slope of the sweep).
- The `per_core_dram` baseline is DRAM-bound on both boards, but BH p150b moves about 2× the bytes per second:
  22 readers × 2.49 MB (1216 tiles × 2048 B = 2 490 368 B) = 54.8 MB in ~135 µs ≈ 405 GB/s, flat from 8- to 64-tile
  chunks (134.3–135.5 µs), vs 16 × 2.49 MB = 39.8 MB in 205–256 µs ≈ 155–195 GB/s on WH B0. Below 8-tile chunks the
  BH baseline is no longer flat (4 tiles 168 µs, 2 tiles 282 µs, 1 tile 496 µs): with one chunk in flight per read
  barrier the per-core reads become latency-bound.
- The single injector's stream is ~2.7× faster on BH p150b (estimated from the sweep after subtracting the
  handshake: ~66 µs vs ~180 µs for the 2.49 MB stream, ~38 vs ~14 GB/s; 64-byte vs 32-byte NoC flit,
  1350 vs 1000 MHz AICLK). So BH has ~70 µs of handshake budget under the baseline (~115 chunks → ~11-tile
  chunks), WH ~25 µs (~45 chunks → ~27-tile chunks): the crossover moves from ~32 tiles to 8–16 tiles.

- **Helps** when each chunk is large: the per-chunk handshake (injector waits for all N − 1 receiver acks,
  then broadcasts) is amortized, and DRAM sees 1/N of the reads (N = Tensix cores in the rectangle).
- **Does not help** when chunks are small: the fixed per-chunk round trip is paid once per chunk and exceeds
  the DRAM time saved, so `mcast` is slower than every Tensix core reading for itself. If you control the
  chunk size, enlarge it (CB depth and L1 permitting) before choosing between the variants.
- The gain grows with the number of Tensix cores sharing the stream (and with the board's single-injector
  stream rate): at 64-tile chunks 1.34× with 16 (WH B0 n150), 1.75× with 22 (BH p150b).

*How measured:*
- WH B0 n150: `test_shared_input_reuse_regimes` (helps 64-tile / does-not-help 8-tile rows) plus a
  same-stream chunk sweep with the same code; bf16; median of 10 interleaved windows × 5 launches.
  Ranges in [`report.md`](report.md).
- BH p150b 11×10: the regimes test (64-tile helps, 16-tile `measure`, 8- and 1-tile does-not-help; 3 passes) plus
  2-, 4-, 32- and 128-tile `test_shared_input_reuse_device_perf` runs (`SIR_CHUNK_ROWS` / `SIR_D_COLS` /
  `SIR_CHUNKS`, 10 × 5 launches); `bh-50-special-adamjanovic-for-reservation-188663`.

The 8-tile regime (`measure_chunk8tiles_1216tiles`) asserts does-not-help on BH p150b (0.85×) and only logs on
WH B0 n150 (0.82×); `does_not_help_chunk1tile_1216tiles` (1-tile chunks, `d_cols` = 1: WH B0 n150 0.70×, BH
p150b 0.63×) asserts on both.

Reproduce (same regimes on any board, median of 10 interleaved windows × 5 launches per variant). Each regime is
asserted against a bound derived from the speedup measured on the running board's architecture
(`perf_test_utils.regime_bound`: half the measured gain for "helps", ≤ max(1.0, 1.10 × the measured value) for
"does not help"), with one confirmation pass; an architecture with no measured number, and `measure` regimes, only
log:
```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_shared_input_reuse.py::test_shared_input_reuse_regimes
```

---

## Second situation — a resident window, one-shot broadcast

### The problem
Every Tensix core streams its **own** rows of a large input from DRAM and writes its own output rows (a DRAM-bound
read + write over the grid), and every Tensix core **also** needs the same small vector — a bias, a scale, a
window — resident in L1 for the whole run. Here: `out[r, c] = x[r, c] * w[c]`, x `[R, W]` split by tile-rows,
w `[1, W]`. Reading w on every Tensix core is `N ×` the window's bytes from the same DRAM pages. One Tensix core can
read it once and multicast it instead. Unlike the streamed case, the window's L1 is written once per launch, so the
multicast needs no "slot free" handshake.

### What this isolates — and how
- **Concept:** how w reaches each Tensix core's L1. x, the split, the compute (`mul_tiles_bcast_rows`, row 0 of w
  broadcast down each tile) and the writer are identical in every variant.
- **Setup:** x, w, out are `Layout::TILE` bf16 in DRAM, `TensorMemoryLayout::INTERLEAVED`. x's tile-rows go to a
  rectangle of Tensix cores (contiguous tile ids per core); the reader (NoC 0) and writer (NoC 1) move 8-tile
  blocks, 2 blocks deep. w is W/32 tiles (2048 bytes per tile, row 0 valid) in a circular buffer that is never
  popped. The window cannot be smaller than one 2048-byte tile in `Layout::TILE`.
- **Portable unit:** `r` = window bytes ÷ x bytes per Tensix core = 1 ÷ (tile-rows of x per Tensix core).

| Variant | What it does | Why it should differ |
|---|---|---|
| `per_core` *(baseline)* | every Tensix core reads all of w from DRAM on its reader, after its first x block | `N ×` the window from DRAM, competing with the stream |
| `oneshot_mcast` | the top-left Tensix core reads w in 32-tile chunks; after each chunk it multicasts the data and then a semaphore *set* (chunks landed) to the rectangle; receivers push each chunk to compute as it lands | DRAM sees the window once; no handshake |
| `lockstep_mcast` | the same multicast with an ack-then-broadcast handshake per chunk, and the whole window fetched before the first x block | adds one round trip per chunk |

<a id="cli-resident-window"></a>
### CLI
```bash
python -m ttnn.operations.examples.shared_input_reuse --window [--cores 16,32,64,full] \
    [--window-tiles 1,8,32,128,256] [--stream-mb 16,64] [--window-chunk 32] \
    [--variants per_core,oneshot_mcast,lockstep_mcast] [--repeats 3] [--trials 3]
```

| Flag | Default | Meaning |
|---|---|---|
| `--window` | off | run the resident-window sweep (`test_shared_input_reuse_window_sweep`, an opt-in measurement sweep: the CLI sets `SIR_SWEEPS=1`) |
| `--cores` | `16,32,64,full` | Tensix cores (the squarest rectangle from (0,0); `full` = the whole compute grid; counts that do not fit the grid are skipped) |
| `--window-tiles` | `1,8,32,128,256` | w width in tiles (2048 B each) = x width |
| `--stream-mb` | `16,64` | MiB of x (raised to one tile-row per Tensix core when smaller) |
| `--window-chunk` | 32 | window tiles per DRAM batch / multicast (and per handshake in `lockstep_mcast`) |
| `--variants` | all three | the first one is the baseline |
| `--repeats` / `--trials` | 3 / 3 | DRAM placements per point / interleaved windows (× 5 launches) per placement |

### Measured result — BH p150b, 11×10 = 110 Tensix cores (WH B0 n150 regimes alongside)
`bh-50-special-adamjanovic-for-reservation-188663`; median over 3 DRAM placements × 3 × 5 launches
(regimes: 10 × 5, median of 3 passes). Full sweep in [`report.md`](report.md). The regime rows are asserted on
both boards, against bounds derived from each board's own speedup as above (a gain of up to ~1.12× only logs, so
the WH B0 n150 helps row logs); the 32-Tensix-core regime skips on a grid with fewer Tensix cores. WH B0 n150: the
regime rows only (`bgd-lab-22`, min–max of 4 runs), on 64 Tensix cores (8×8) where the BH p150b row says 110, with
the same tile-rows per Tensix core, so the same r and about 58% of the x bytes.

| Regime | Tensix cores · window · x (BH p150b) | r | BH p150b: `per_core` → `oneshot_mcast` | WH B0 n150 |
|---|---|---|---|---|
| **Helps** (regime) | 110 · 128 tiles (256 KB) · 55 MiB | 0.5 | 320 322 → 276 603 ns **1.16×** | 64 · 32 MiB: **1.12×** |
| **Helps** | 110 · 128 tiles · 27.5 MiB | 1.0 | 191 494 → 143 418 ns **1.34×** | not measured |
| **Helps** | 110 · 256 tiles (512 KB) · 55 MiB | 1.0 | 385 022 → 289 298 ns **1.33×** | not measured |
| **Helps** | 64 · 128 tiles · 16 MiB | 1.0 | 116 993 → 91 359 ns **1.28×** | not measured |
| **Helps** | 32 · 128 tiles · 16 MiB | 0.5 | 109 452 → 95 170 ns **1.15×** | not measured |
| **Helps** | 16 · 256 tiles (512 KB) · 16 MiB | 0.5 | 138 557 → 117 581 ns **1.18×** | not measured |
| **Small gain** | 110 · 32 tiles (64 KB) · 16 MiB | 0.43 | 91 676 → 85 423 ns **1.07×** | not measured |
| **Small gain** | 64 · 256 tiles · 64 MiB | 0.5 | 394 477 → 374 116 ns **1.05×** | not measured |
| **Does not help** (regime) | 110 · 8 tiles (16 KB) · 13.8 MiB | 0.125 | 72 375 → 74 455 ns **0.97×** | 64 · 8 MiB: **0.98–1.00×** |
| **Does not help** (regime) | 32 · 128 tiles · 64 MiB | 0.125 | 361 345 → 358 824 ns **1.00–1.01×** (sweep 1.00×) | 32 · 64 MiB: **1.06×** |
| **Does not help** | 110 · 32 tiles · 64 MiB | 0.11 | 316 508 → 307 863 ns **1.03×** | not measured |
| **Does not help** | 64 · 1 tile (2 KB) · 16 MiB | 0.008 | 83 507 → 83 970 ns **0.99×** | not measured |
| **Does not help** (regime, `lockstep_mcast`, 1-tile chunks) | 110 · 32 tiles · 13.8 MiB | 0.5 | 86 396 → 117 971 ns **0.73×** | 64 · 8 MiB: **0.87×** |

**Rule:** broadcast the window once when it is at least half of each Tensix core's own x bytes (r ≥ 0.5) and
large (≥ 128 tiles, 256 KB): 1.16–1.34× on the full grid, 1.15–1.28× on 16–64 Tensix cores (BH p150b); 1.12× at
r = 0.5 on the full WH B0 n150 grid (64 Tensix cores; BH p150b 1.16× on 110), where the three does-not-help
regimes measure 0.87–1.06×. Close to the boundary the gain is small: a 64 KB window at r = 0.43 on the full grid
1.07×, and 64 Tensix cores with a 512 KB window at r = 0.5 on a long stream 1.05×. At r ≤ 0.125 it gains nothing
worth having (0.95–1.09×, whatever the core count), and windows ≤ 16 KB (8 tiles) never gain on ≥ 64 Tensix cores
(0.95–1.00×). Use large chunks; never add a per-chunk handshake.

**Why:**
- `per_core` adds one window of DRAM reads per Tensix core to that core's x read + out write, so the expected gain is
  ≈ 1 + r/2 while the stream is DRAM-bound (r = 1 → 1.5×; measured 1.33–1.34× on the full grid). Both variants run
  at about the DRAM rate: at r = 1 with a 128-tile window, `per_core` moves x read + out write + 110 windows =
  86.5 MB in 191 µs (≈ 450 GB/s) and `oneshot_mcast` moves the 57.7 MB without the windows in 143 µs (≈ 400 GB/s).
- A small Tensix-core count does not stop the lever by itself; a long stream does. 32 Tensix cores are flat
  (1.00×) at 8 tile-rows each and gain 1.15× at 2 tile-rows each with the same 128-tile window.
- Every Tensix core's first tile-row needs the whole window, so the stream waits for the full window in every
  variant. Waiting is therefore free (`lockstep_mcast` with one 32-tile chunk matches or beats `oneshot_mcast`).
  What costs is each ack-then-broadcast round: ≈ 0.9–1.1 µs on 110 Tensix cores, so 32 handshakes cost +35 µs
  (0.75× of `per_core`) and 256 cost +265 µs (0.62×) — see the chunk-size table in [`report.md`](report.md).
- Surprise, not a rule: on 16 Tensix cores with a 1-tile-wide x, `oneshot_mcast` was 1.05–1.09× faster than
  `per_core` although the window is 2 KB (32 Tensix cores, 64 MiB: 1.08×). A 2 KB read per core cannot cost
  several µs; the read shifts each core's start, and the latency-bound narrow stream amplifies it. This is not a
  byte-count effect, so the rule above ignores it.

### Correctness
`test_shared_input_reuse_window_correctness` checks all three variants against torch `x * w` (PCC ≥ 0.999 and
`allclose` at 2e-2): full grid with a 40-tile window (a partial chunk), 16 Tensix cores with a 1-tile window,
32 Tensix cores with a 256-tile window, and 64 Tensix cores with a 33-tile window in 8-tile chunks. Every split
is uneven, and each case runs two launches so the semaphores and window restart. Every sweep and regime point
also gates each variant's output before timing it.

```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_shared_input_reuse.py::test_shared_input_reuse_window_correctness
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_shared_input_reuse.py::test_shared_input_reuse_regimes
```
