# Performance examples — catalog

Short, self-contained, **runnable** ops that each isolate one kernel-level performance lever and
**measure** it on device. Every entry says when the lever helps **and when it does not**, with
real device-kernel ns for both, on **both** Wormhole B0 and Blackhole where measured.

**How to use this catalog.** Measure first, then look up. An entry fixes the one stage it isolates;
it cannot tell you which stage is your op's largest, and that stage may be one no entry covers. So do
not pick an entry because its *Situation* resembles your op — first find where the time goes:

1. **Per-stage timeline.** Put device zones around every stage of every kernel (reader, each compute
   step, writer; waits split from work — a helper that blocks hides its wait) and read the per-core
   timeline. Stubbing the payload of a whole RISC-V (reads, writes, compute) says which RISC-V binds;
   only the timeline says which stage inside it does, and whether a core sits idle waiting on another.
2. **On every regime the op supports**, not one shape: each placement (interleaved, height / width /
   block sharded), Layout, and size class. A cell of a few µs sits near the launch floor (Wormhole
   vs Blackhole table below) and a large cell is bound by bytes, so the two land in different rows; a
   placement that forces a cross-core combine (width / block sharded) has a stage the others lack. Run it
   on your smallest typical cell **and** on the largest shape the op is used with — not only the
   largest shape in your own test set: production shapes can be 10–50× larger.
3. **Rank the stages by ns**, compare achieved GB/s with the board's DRAM spec and active Tensix cores
   with the grid, then find the row below for the **top** stage.

**Every number in an entry is the example's own** — measured on its kernels, its combine, its shapes,
on the boards it names. A crossover, a threshold or a "k ≤ 8" is where that example's lever paid, not
a rule for your op: re-measure it on your op before it becomes a default, a predicate or a host rule.
Each entry gives the mechanism and both boards' numbers, so the boundary's dependence on the board is
visible; your op's boundary depends on its own costs the same way. After a lever lands, re-measure the
timeline: the top stage moves.

Search: `grep -n "^## " master.md` lists every entry with its problem type; `grep -n -A12 "<example>"`
returns one whole entry; its **Code** line names the file and functions where the lever lives.
Details, the full regime × board table and CLI: `examples/<example>/README.md`.

| If you measure… | Problem type | Examples |
|---|---|---|
| Few Tensix cores active, or one Tensix core holds the whole time | **Grid not filled** | [`width_split`](width_split/) |
| Reads/writes dominate, achieved GB/s far below the ceiling, few reads in flight per barrier | **Data movement below the ceiling: latency** | [`double_buffer`](double_buffer/), [`trid_double_issue`](trid_double_issue/) |
| …and each page goes out as several small writes, one barrier each — or contiguous bytes come in as many small reads | **…: transfer size** | [`tile_reorder`](tile_reorder/), [`read_coalescing`](read_coalescing/) |
| …and one data-movement RISC-V's own time equals the kernel time and scales with the read count | **…: issue-bound** | [`split_reader`](split_reader/) |
| …and time changes with which Tensix cores / which NoC run the same bytes, or with the order the Tensix cores walk the DRAM banks | **…: contention** | [`noc_placement`](noc_placement/), [`tensix_all_reduce_ring_transport`](tensix_all_reduce_ring_transport/), [`bank_stagger`](bank_stagger/) |
| Many Tensix cores fetch the same bytes from DRAM | **Redundant reads** | [`shared_input_reuse`](shared_input_reuse/), [`mcast_topology`](mcast_topology/) |
| Compute dominates and cost is per helper call, not per tile | **Compute-bound: fixed cost per call** | [`compute_block_size`](compute_block_size/) |
| …intermediates or an accumulator round-trip through L1 between steps | **Compute-bound: L1 round-trips** | [`compute_fusion`](compute_fusion/), [`eltwise_l1_vs_dest_accumulate`](eltwise_l1_vs_dest_accumulate/) |
| …a reduction over many tiles per output | **Compute-bound: reduction** | [`reduce_accumulate`](reduce_accumulate/), [`row_reduce_accumulate`](row_reduce_accumulate/), [`reduce_block`](reduce_block/), [`tensix_all_reduce_compute`](tensix_all_reduce_compute/) |
| …SFPU work on lanes whose results are never read | **Compute-bound: wasted SFPU work** | [`sfpu_tile_scope`](sfpu_tile_scope/) |
| …matmul reloading SRC operands per output tile | **Compute-bound: SRC operand reload** | [`matmul_output_subblock`](matmul_output_subblock/) |
| A `Layout::ROW_MAJOR` input sharded in L1 (HEIGHT / WIDTH / BLOCK) with **< 32 sticks per Tensix core or sticks < 32 elements wide**: the tilize path's tiles are mostly zero padding — a 10–30× gap between two implementations of the same sharded op | **Padding: tiles that are mostly zero** | [`row_major_flat_tiles` (sharded)](row_major_flat_tiles/README.md#l1-sharded-reduce--the-regimes-where-the-baseline-is-mostly-padding-bh-p150b) |
| …tilize and untilize around `Layout::ROW_MAJOR` data whose math does not depend on tile layout (elementwise, a per-row sum + apply) | **Compute-bound: format conversion the math does not need** | [`row_major_flat_tiles`](row_major_flat_tiles/) |
| …converting a `Layout::TILE` tensor between tile heights (`[16, 32]` ↔ `[32, 32]`, tiny tiles) through row-major + tilize, or by one copy per 32-byte face row | **Compute-bound: format conversion the math does not need** | [`retile_face_regroup`](retile_face_regroup/) |
| Tensix cores wait on each other (gather, reduce, ring), or a combine's time grows with the number of Tensix cores at fixed work per core | **Cross-core communication** | [`tensix_all_reduce`](tensix_all_reduce/), [`tensix_all_reduce_row_vector`](tensix_all_reduce_row_vector/), [`tensix_all_reduce_wave_pipeline`](tensix_all_reduce_wave_pipeline/) |
| …a combine's time grows with **tile-rows per Tensix core** (a split the placement forces: WIDTH_SHARDED or BLOCK_SHARDED with many rows): one owner / root works through every tile-row while the rest of its group waits, or each tile-row is its own exchange round | **Cross-core communication: combine per tile-row** | [`tensix_all_reduce`](tensix_all_reduce/) (spread the reducing over owners), [`tensix_all_reduce_compute`](tensix_all_reduce_compute/) (reducer cost per contributor × tile), [`tensix_all_reduce_wave_pipeline`](tensix_all_reduce_wave_pipeline/) (hide the exchange behind compute across tile-rows). The payload entries ([`tensix_all_reduce_row_vector`](tensix_all_reduce_row_vector/)) measure 1–4 tile-rows per member; at many tile-rows the combine's **compute** and its serialization usually dominate the bytes — time both before choosing. |
| Input and output already L1-sharded, but the work split ignores the shard spec: Tensix cores gather sticks from each other, and time grows with Tensix cores, not bytes | **Cross-core communication: resident shards** | [`resident_shard_locality`](resident_shard_locality/) |

## Wormhole vs Blackhole — read before trusting a number

Boards measured: **WH B0 n150** and **BH p150b** (plus older BH p150 / p100a / p300c runs where an
entry says so). Every number below names its board. A lever's *direction* is the same on both archs
for most examples, but the **boundary** (how many tiles, Tensix cores or steps before it pays) moves,
and for a few levers the verdict **flips**.

| | WH B0 n150 | BH p150b |
|---|---|---|
| Tensix compute grid | 8×8 = 64 Tensix cores | 12×10 = 120 Tensix cores (p100a / p300c: other grids — query `compute_with_storage_grid_size()`) |
| DRAM banks | 12 | 8 (p100a: 7) — interleaved page `p` lands in bank `p % 8` |
| AICLK | 1000 MHz | 1350 MHz |
| L1 per Tensix core | 1464 KB | 1536 KB |
| NoC flit / max single packet | 32 B / 8 KB | 64 B / 16 KB |
| DRAM alignment (NoC DRAM read alignment) | 32 B | **64 B** — row-major pages pad to 64 B |
| DST capacity | 16 tiles full, 8 half-sync bf16, 4 half-sync fp32 | same |
| Kernel launch floor (1-tile relu, 1 Tensix core) | ~1.8 µs | ~1.0 µs |
| Achieved DRAM read + write, full grid (what the examples' copies reached — **not** a hardware limit, see below) | ~190 GB/s | ~415–430 GB/s |

**"The DRAM ceiling" in every entry below means this row**: the read + write rate the examples'
full-grid copies happened to reach on that board — a rate known to be reachable, **not** a limit to
stop at. Entries that quote a single stream "at the ceiling" (~388–408 GB/s, BH) mean that stream's
measured rate, not a limit either. **Judge an op against the board's DRAM spec instead: ~288 GB/s on
WH B0 n150, ~512 GB/s on BH p150b.** Full-grid ops have already measured above this row on BH p150b
(~455 GB/s read + write, ~515 GB/s for reads alone), so matching or passing the row says nothing about
headroom. Call a shape DRAM-bound only when its measured read + write rate is within a few percent of
the spec; at 455 GB/s on BH ~10% is still left, and the question to measure is what holds the reads and
writes short of the spec — not which other cell to move to.

Where the boundary or verdict moves on BH p150b (everything else: same verdict, numbers in each entry):

| Example | WH B0 n150 | BH p150b |
|---|---|---|
| `width_split` | pays from Wt = 3 tile-columns | pays from Wt = 2 (lower launch floor) |
| `double_buffer` | flat at 64 Tensix cores (0.98×, DRAM saturated) | never flat: 1.07× at 120 Tensix cores (DRAM ceiling ~2× higher) |
| `tile_reorder` | DRAM output 1.58× | DRAM output **0.99×** (DRAM in + out at 120 Tensix cores is the ceiling); L1 output still 1.50× |
| `shared_input_reuse` | crossover ~32 tiles per chunk | crossover 8–16 tiles per chunk |
| `mcast_topology` | 4×4 grid flat (1.03×) | 4×4 grid loses (0.80×) |
| `matmul_output_subblock` | ~1.7× from Kt = 1 to 12; tall 8×1 slower than wide 1×8 | 1.46× at Kt = 1 → **1.10× at Kt = 4**; tall 8×1 = wide 1×8 |
| `eltwise_l1_vs_dest_accumulate` | DEST accumulation 1.30× at 64 steps | 2.01× at 64 steps |
| `reduce_accumulate` | all dims pay from ~8 tiles | row needs 16 tiles; col / scalar pay from 8 |
| `row_reduce_accumulate` | pays from 16 tiles (bf16 input) | pays from 8 tiles |
| `reduce_block` | all dims pay from ~8 tiles per output | row needs > 8; col / scalar pay from 4 |
| `compute_block_size` | flat at 2 passes (1.04×) | smallest gain 1.07×; no flat case fits L1 |
| `noc_placement` | single Tensix core loses 0.94× on the canonical NoC pairing | flat (1.02×) |
| `tensix_all_reduce_row_vector` | row + multicast fastest from K = 8 (1.46×); faces 0/2 unicast return pays at b = 1 (K = 64 1.24×) | row over faces loses at K ≤ 8, b = 1, null at K = 12–16; faces return null at b = 1 |
| `tensix_all_reduce_wave_pipeline` | one tile-row per wave still gains (8 × 16, 8 waves 1.17×) | one tile-row per wave flat (1.03×) |
| `resident_shard_locality` | same verdicts, smaller gains (64 Tensix cores): [72, 544] 4.10×, [24, 4064] 1.31× | 10.77×, 7.94× (130 Tensix cores) |

Numbers move between sessions, not only between boards: on BH p150b the same unchanged kernels on
ms-scale DRAM-bound cells measured 15–35% apart in different sessions on one board. Compare a baseline and
a candidate back to back in one session; never against a number recorded in an earlier session.

Kernel-writing differences that are not levers (code, not measurement): DRAM reads must be 64 B
aligned on BH (`NOC_DRAM_READ_ALIGNMENT_BYTES`, `tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h`);
`reduce_uninit` and `untilize_uninit` take different arguments per arch (`tt_metal/hw/inc/api/compute/reduce.h`,
`untilize.h`); the matmul dynamic throttle and `skip_cmdbuf_chk` are BH-only
(`tt_metal/hw/inc/api/compute/matmul.h`, `tt_metal/hw/inc/api/dataflow/dataflow_api.h`). Shapes sized
for an 8×8 grid (64 tile-rows → one per Tensix core) do **not** map one-per-Tensix-core on 12×10.

Each entry, in this order: `## <example> — <problem type>` · **Situation** · **How to recognize
it** · **Helps when** · **Does not help when** · **Gist** · **Code** (where the lever lives) · **See also**.
Numbers are device kernel ns, baseline → lever, speedup = baseline / lever (< 1.00× = slower), each
labelled WH B0 (n150) or BH (p150b unless another board is named). Both boards' numbers come from
the example's `test_<example>_regimes`, which is arch-agnostic: it runs the same regimes on any board,
skips a case the board's grid is too small for, and asserts a regime only on an architecture it was
measured on — against a bound derived from that architecture's measured speedup, with a 10% noise
margin and one confirmation pass (`tests/ttnn/unit_tests/operations/examples/perf_test_utils.py`).
On an unmeasured architecture, for a gain too small to tell from noise (under ~1.12×), and for a
`measure` regime (verdict differs by arch, or sits on the edge) it only logs the speedup, so the
per-board verdicts live here and in the README. The measurement sweeps behind the newer tables
(`width_split` reduce, `noc_placement` write-split / swap-columns, `shared_input_reuse` window,
`resident_shard_locality`, `tensix_all_reduce` flush / boundary, `tensix_all_reduce_row_vector`,
`tensix_all_reduce_wave_pipeline`, `compute_fusion` per-call, `row_major_flat_tiles`) are opt-in: `EXAMPLES_SWEEPS=1`, or the
example's CLI, which sets its own switch; the older `*_device_perf` tests still run by default. Sweep
points come from the README. `trid_double_issue`, `bank_stagger` and `read_coalescing` have no regimes test and no WH measurement. `row_major_flat_tiles` is measured on WH B0 for interleaved DRAM and on BH p150b for L1-sharded inputs; `retile_face_regroup` and `width_split`'s ROW_MAJOR no-combine case (`rm_split.py`) on BH p150b only.
**Not covered yet** (no example — measure it yourself): fixed launch cost of kernels with nothing to
move.

<!-- END OF INDEX -->

---

# Grid not filled

## width_split — grid not filled
**Situation:** a short tensor split by tile-rows, so only R_t Tensix cores work (1 for a single tile-row), each over all Wt tile-columns; for a per-row reduce + apply (norm, softmax, centering) a width split also needs a per-row combine between the k Tensix cores sharing a row, and on `Layout::ROW_MAJOR` sticks it also cuts every stick into k smaller DRAM transfers.
**How to recognize it:** active Tensix cores = tile-rows R_t ≪ grid; time grows by a fixed cost per tile above the launch floor — WH B0 ~240 ns (eltwise) / ~360 ns (reduce + apply) above ~1.8 µs, BH ~160 / ~230 ns above ~1.0 µs. Reduce case: also check the baseline's DRAM rate, (in + out bytes) ÷ time, against the board's DRAM spec. ROW_MAJOR: also count DRAM transfers per launch (2 · sticks · pieces per stick) — pieces below a few hundred bytes are count-bound (~1 ns per transfer across the grid on BH).
**Helps when:** `Layout::ROW_MAJOR` with **no combine** (a `ROW_MAJOR` → `TILE` conversion, elementwise on sticks), few tile-rows: BH p150b R_t = 1, W = 2048 (4 KB sticks) k = 16, **256 B pieces**: 4 746 → 2 203 ns = **2.15×**; W = 8192 k = 32 (512 B pieces) **2.91×**; W = 256 k = 8 (**64 B pieces**) **1.22×**; R_t = 2, W = 1024 k = 8 1.59× (`rm_split.py`). Elementwise (no combine): the single Tensix core's work sits above the launch floor — WH B0 from Wt = 3 tile-columns, BH from Wt = 2. `[32,2048]` (Wt=64, 64 Tensix cores): WH B0 16 832 → 2 720 ns = **6.19×** · BH 11 092 → 1 536 ns = **7.22×**. Wt=3: WH 1.30× · BH 1.36×; Wt=8: WH 2.2× · BH 2.19×; BH Wt=256 on 120 Tensix cores 13.68×. Reduce + combine: the tile-rows leave most of the grid idle and the work each Tensix core sheds beats the combine. R_t=1, Wt=32: WH B0 14 262 → 6 799 ns = **2.10×** at k=4 (k=8 2.01×) · BH 8 713 → 3 808 ns = **2.29×** at k=8. Wt=64: WH 2.96× · BH 3.45× (k=8 on both); Wt=128: WH 4.19× (k=8); Wt=16: WH 1.58× (k=4) · BH 1.71× (k=4); Wt=8: WH 1.17× (k=4) · BH 1.17× (k=2). Few wide rows, R_t=4, Wt=128, k=8 (4 → 32 Tensix cores, 16-tile slices): WH 50 120 → 17 631 ns = **2.84×** · BH 30 700 → 9 010 ns = **3.41×**. Tile-rows on ~1/8–1/4 of the grid gain little: WH R_t=16 of 64 1.04–1.23× (wide rows only) · BH R_t=16 of 130 1.11–1.28×. ROW_MAJOR sticks: same R_t condition plus long sticks and pieces ≥ ~512 B. R_t=1, W=2048 (4 KB sticks), k=4 (1 KB pieces): WH 31 616 → 13 222 ns = **2.39×** · BH 12 774 → 6 960 ns = **1.84×**; R_t=1, W=512 (1 KB sticks), k=4: WH 1.27× · BH 1.15×; R_t=16, 2–4 KB sticks: WH 1.38–1.56× (k=4) · BH 1.16–1.22× (2 KB).
**Does not help when:** elementwise: the single Tensix core is already at the launch floor — WH B0 Wt ≤ 2 (`[32,64]` 2 076 → 2 105 ns = **0.99×**, 0.89–0.99×), BH Wt = 1 only (1.00–1.02×; BH already gains **1.18×** at Wt = 2). Reduce + combine: the tile-rows already cover a large part of the grid — WH R_t=64 on all 64 Tensix cores 1.00–1.06× · BH R_t=64 of 130, k=2 13 581 → 13 759 ns = **0.98×** (the baseline already moves most of what DRAM delivers; BH R_t=64–128: 0.86–1.09×); Wt=4 at any R_t, k: WH 0.89–0.96× · BH 0.69–0.95×; 1-tile slices (k = Wt): WH 0.42–0.90× · BH 0.52–0.97×; k past the best, because this example's all-gather combine grows with k (WH ≈ 0.9 / 1.3 / 3.0 / 7 µs at k = 2 / 4 / 8 / 16 · BH ≈ 0.5 / – / 1.5 / 4 µs): R_t=1, Wt=128 WH k=16 3.85× vs k=8 4.19×; BH R_t=4, Wt=128 k=16 2.92×, k=32 2.11× vs k=8 3.41×. ROW_MAJOR with no combine: R_t ≥ 16 of 130 — BH R_t = 16, 256 B sticks, k = 2 **0.82×**; R_t = 64, 512 B sticks, k = 2 **0.65×**. ROW_MAJOR with a combine: short sticks or small pieces with the tile-rows on a large part of the grid — WH R_t=47, 128–512 B sticks: 0.65–0.88× · BH `2048 × 256` (R_t=64, 512 B sticks → 256 B pieces, 64 → 128 Tensix cores): 8 566 → 13 032 ns = **0.66×**; BH R_t ≥ 47 with pieces ≤ 1 KB: 0.38–1.02×; short sticks at any R_t: WH ≤ 256 B 0.93–0.98× (512 B: 1.05–1.08× at R_t ≤ 16) · BH ≤ 512 B 0.38–1.02×.
**Gist:** give each Tensix core a contiguous tile-column range over min(Wt, grid) Tensix cores. For a row reduction, split each row over k neighbouring Tensix cores while R_t·k fits the grid and the per-core time saved, (Wt − Wt/k) × t_tile, beats the combine C(k) — measure both on your op: t_tile from T(1, Wt) at two widths, C(k) as T(k, Wt) − T(1, Wt/k). This example's values (t_tile ≈ 360 ns WH B0 / 230 ns BH; C(k) above) put the best k where each slice keeps ~8–16 tiles on WH B0 and ~4–32 on BH; a cheaper combine than this example's one-round all-gather (a reduce-scatter or a row payload, `tensix_all_reduce`, `tensix_all_reduce_row_vector`) moves the best k up, so sweep k rather than reuse this example's. On ROW_MAJOR sticks a Tensix core still issues 32 reads + 32 writes per tile-row at any k, so the split only saves tilize / reduce / untilize work while adding k-fold transfers to the grid: with a combine, keep whole sticks unless R_t is small and the pieces stay ≥ ~512 B; **without** a combine (tilize, elementwise) that floor does not apply — at R_t ≤ 2–4 split down to 64–256 B pieces (best k = 8–32 on BH p150b, growing with the stick), and stop splitting once the tile-rows cover a good part of the grid. Padding does not change the split: size k from the data's tile-rows and sticks, the same for a padded call as for an unpadded one (not measured separately). Fence the partials with a write barrier before the semaphore increments: signalling after a flush returned wrong row sums in ~7% of sweep runs (README); the barrier costs ~0.13 µs per tile-row at k = 4–8 (BH p150b). The WH B0 numbers include it; the BH sweep cells other than the two bold BH headline cells predate it.
**Code:** `examples/width_split/rm_split.py` — `rm_split_layout()` (ROW_MAJOR, no combine); `examples/width_split/width_split.py` — `_num_cores_for()`, `_assign_pages()` (eltwise, host only); `reduce_layout()`, `create_reduce_program_descriptor()` + `kernels/ws_reduce_writer.cpp` (combine); `WS_ROW_MAJOR` paths in `kernels/ws_reduce_*.cpp` (stick pieces, tilize / untilize).
**See also:** `double_buffer` (per-core efficiency once the grid is full), `tensix_all_reduce` (combine topologies across many Tensix cores).

# Data movement below the ceiling

## double_buffer — data movement below the ceiling: latency
**Situation:** a reader that does *read one tile, barrier, push* into one-tile CBs.
**How to recognize it:** per-Tensix-core DRAM rate ~6.5 GB/s (WH B0) / ~8.8 GB/s (BH), bf16, vs a single-core ceiling of ~18 / ~26 GB/s, and Tensix cores × that rate well below the achieved DRAM ceiling (~190 GB/s WH B0, ~415–430 GB/s BH).
**Helps when:** Tensix cores × per-core rate ≪ DRAM ceiling. 1 Tensix core `[512,512]`: WH B0 155 933 → 59 156 ns = **2.64×** · BH 118 883 → 40 361 ns = **2.95×**. 8 Tensix cores `[2048,2048]`: WH B0 322 468 → 118 236 ns = **2.73×** · BH 238 575 → 86 108 ns = **2.77×**. At 4096 tiles: WH 16 Tensix cores 1.97×, 32 1.11× · BH 16 2.44×, 32 1.55×.
**Does not help when:** the naive reader already saturates DRAM. WH B0 64 Tensix cores `[2048,2048]` 87 884 → 89 425 ns = **0.98×** (190.9 GB/s untuned). BH never goes flat: 64 Tensix cores 1.08×, 120 Tensix cores 43 554 → 40 519 ns = **1.07×** (385 → 414 GB/s) — the BH DRAM ceiling is ~2× WH, so the gain shrinks but stays.
**Gist:** issue ~4–8 async reads per barrier and size each CB to 2 × block. On WH B0 skip it once Tensix cores × naive rate reaches DRAM peak; on BH keep it — it still adds ~7–9% at the full grid.
**Code:** `examples/double_buffer/double_buffer.py` — `_DEPTH`, `create_program_descriptor()` CB `total_size` (host only; kernels unchanged).
**See also:** `split_reader`, `width_split`.

## trid_double_issue — data movement below the ceiling: latency
**Situation:** a reader that already batches reads (a block, or several blocks, per barrier) but cannot widen the block — a shard size, a wide tensor or co-resident buffers cap L1 — and whose `noc_async_read_barrier()` drains every outstanding read, so the NoC idles once per block; lever: tag each block with a transaction id and retire only the oldest (`noc_async_read_barrier_with_trid`).
**How to recognize it:** reads are batched, yet single-Tensix-core GB/s sits well below the ~110–122 GB/s single-core ceiling (BH) and keeps rising with block size and with blocks issued per barrier (`ahead`) — depth is being bought with L1.
**Helps when:** small blocks at a fixed CB (`cb_blocks=6`), 1 Tensix core, bf16 `[512,512]`: block=2 best baseline (`ahead=3`) → trid ×4: BH bh-50 39.4 → 64.3 GB/s = **1.63×** · BH p150b 39.7 → 65.1 GB/s = **1.64×**; block=1 1.54×, block=4 1.36–1.37×, block=16 1.11–1.13× (GB/s, same bytes, so the ratio is the time ratio). Per Tensix core: block=1 still 1.48× on 6 Tensix cores. At a 96 KB CB 89.8 → 107.1 GB/s = 1.19× (BH).
**Does not help when:** L1 is free to widen the block: at a 768 KB CB best baseline 120.9 → best trid 122.2 GB/s = **1.01×**, and the trivial one-block loop (118.7 GB/s) is within 3% (BH). A shallow ring only ties a tuned baseline: block=4 `ahead=3` 62.2 → `trid ×2` 62.1 GB/s = **1.00×** (BH). WH B0 and the DRAM-saturated full grid: not measured.
**Gist:** tune `ahead` first (optimum ≈ `cb_blocks/2`; block=8 52.1 → 85.1 GB/s, BH) — it is the bigger win; add a trid ring of depth 3–4 only when L1 caps the block — it reaches a given GB/s with ~1.5–2× less L1, not a higher ceiling. Land each new block at `get_write_ptr() + in_flight` slots (README). Both archs have 16 NoC transaction ids.
**Code:** `examples/trid_double_issue/kernels/trid_reader.cpp` — `if constexpr (num_trids == 0)` (full barrier, `ahead` blocks per barrier) vs the trid ring (`dataflow_kernel_lib::set_read_trid` / `async_read_barrier_with_trid`); `trid_double_issue.py` `create_program_descriptor()` passes `num_trids`, `ahead`, `cb_blocks` (reader only; writer and CB size shared).
**See also:** `double_buffer`, `split_reader`.

## tile_reorder — data movement below the ceiling: transfer size
**Situation:** a whole-tile relocation whose writer sends each 2 KB tile as 4 × 512 B face writes with a barrier after each face.
**How to recognize it:** the writer RISC-V (BRISC) is on the critical path and its time scales with the write-barrier count, not with bytes; the gap persists with an L1 output, so it is not DRAM bandwidth.
**Helps when:** destination pages are remote to the writer and the op is not DRAM-bound. L1-interleaved output: WH B0 `(2048,1024)` 43 773 → 31 317 ns = **1.40×** · BH `(3840,1024)` 38 446 → 25 612 ns = **1.50×**. DRAM output on WH B0 `(2048,1024)` 71 855 → 45 513 ns = **1.58×**. Small moves gain too (2 tiles 2.24×, WH B0).
**Does not help when:** every output page is in the writer's own L1 (L1 `HEIGHT_SHARDED`, one tile-row per Tensix core): WH B0 `(2048,1024)` 23 666 → 23 515 ns = **1.01×** · BH `(3840,1024)` 25 645 → 25 448 ns = **1.01×**. On BH, also DRAM output: `(2048,1024)` 21 180 → 21 387 ns = **0.99×** — DRAM read + write at 120 Tensix cores is ~400 GB/s, at the BH DRAM ceiling (board table: what the examples' copies reach), so the writer's barriers are hidden (`(3840,1024)` 1.10×).
**Gist:** write whole pages with one barrier per page or batch whenever the target is remote — the win is fewer barrier round trips; on BH it shows only for L1 destinations or when DRAM is not saturated. Size shapes to the grid: a 64-tile-row shape is one tile-row per Tensix core on 8×8 but not on 12×10.
**Code:** `examples/tile_reorder/` — `_WRITER_SOURCE` picks `kernels/tile_reorder_writer_relocate.cpp` vs `tile_reorder_writer_scatter.cpp` (writer only; reader, CBs and work split shared).
**See also:** `noc_placement`, `split_reader`, `double_buffer` (BH DRAM ceiling).

## read_coalescing — data movement below the ceiling: transfer size
**Situation:** a reader walks a width-sharded DRAM source (one full-height shard per bank) one shard row at a time — 32 small `noc_async_read` calls per 32-row block — although those 32 rows are contiguous in that bank; lever: read the block's rows with one wide call (`coalesce_reads`), and separately try giving each Tensix core one bank's column block (`bank_affinity`).
**How to recognize it:** the source is width-sharded (or otherwise bank-contiguous) and the reader issues one call per row of each shard; the per-row reads are small (≤ 256 B) and the reader's time scales with the call count, not with bytes. Legal only when the block's rows are physically contiguous with no alignment gaps and the read stays inside one shard and one reserved CB slot — never across interleaved pages (consecutive pages there sit on different banks).
**Helps when:** small shard rows. BH, 104 Tensix cores (11×10 grid), bf16 width-sharded DRAM → interleaved DRAM copy: `3328×512` (128 B rows) 88 308 → 27 256 ns = **3.24×**; `6656×512` **3.66×**; `3328×1024` (256 B rows) **2.04×**; `6656×1024` **2.19×**. Bank affinity alone: **1.22–1.48×**; both together on `3328×512` 22 657 ns = **3.90×**.
**Does not help when:** the rows are already wide — 1024 B rows (`3328×4096`, `6656×4096`): coalescing only **1.11–1.16×**. Adding bank affinity after coalescing is not always a win: **0.91×** on `6656×512` (47 271 → 52 177 ns) and **0.95×** on `6656×1024`, while **1.14–1.28×** on the other four shapes. The fixed write stage can cap the copy even when the reads get faster. WH B0: not measured. Times are within-timer-cluster spans (the board's Tensix core timers have different bases; README).
**Gist:** when a block's rows are contiguous in one bank, issue them as one read call — the API splits it into hardware bursts, so one call is not one packet; coalescing alone is the default. Measure `bank_affinity` on your shape before keeping it. A padded shape (an H tail, a W tail, pad tile-rows) is no reason to leave this path: read the valid rows coalesced and fill the pad bytes afterwards in L1 — a padded call routed to one read per row gives these gains back (the padded form is not measured separately here).
**Code:** `examples/read_coalescing/kernels/reader.cpp` — `if constexpr (coalesce_reads)` (rows per read call) and `if constexpr (bank_affinity)` (block → bank assignment); `read_coalescing.py` `work_geometry()` and the `VARIANTS` table (host).
**See also:** `bank_stagger` (the same width-sharded source: bank order across Tensix cores), `split_reader` (many small reads from one RISC-V), `tile_reorder` (the write-side transfer-size case).

## split_reader — data movement below the ceiling: issue-bound
**Situation:** one Tensix core gathers many small NoC reads issued from NCRISC alone while BRISC only writes.
**How to recognize it:** NCRISC lifetime ≈ device time and grows with the read count at fixed bytes (128 KiB: 32 B reads 146 µs vs 2048 B reads 24 µs on WH B0; 111 µs vs 19 µs on BH).
**Helps when:** ≤ 256 B per NoC read. 32 B reads (4096 reads/launch): WH B0 147 274 → 79 968 ns = **1.84×** · BH 111 870 → 58 811 ns = **1.90×**; BH 256 B 1.70×.
**Does not help when:** no flat regime is reachable in this example on either arch — with ≥ 1 KiB reads the gain shrinks to WH B0 **1.38×** (2048 B: 25 041 → 18 182 ns; lowest seen 1.29×) · BH **1.61×** (2048 B: 19 432 → 12 070 ns; 1.60× at 1 KiB). The remaining gain is per-tile barrier latency, which batching reads (`double_buffer`) also removes.
**Gist:** split disjoint reads across NCRISC and BRISC only when the reader's lifetime scales with read count; otherwise batch reads per barrier first.
**Same op, every path:** the condition is per RISC-V, not per layout — a padded call, a sharded / ND-sharded `TensorAccessor` source and a multi-page stick are the same situation; keep the split there and let one RISC-V fill pad after its reads. BH p150b, a generated ROW_MAJOR → TILE op on an ND-sharded padded input (192 B reads, 1 440 per Tensix core): split kept 189 µs, split turned off for the padded path 526 µs (**2.8×**).
**Code:** `examples/split_reader/split_reader.py` — `_create_program_descriptor()` (`make_reader(num_halves)`, `writer_compile_args`); `kernels/gather_writer.cpp` `if constexpr (split_reader)` (host and kernel).
**See also:** `double_buffer`.

## noc_placement — data movement below the ceiling: contention
**Situation:** a line or grid of Tensix cores streams interleaved-DRAM pages, laid out as a column (`split_work_to_cores(..., row_wise=False)`, the default), with reads on NoC1, or with every Tensix core on the same NoC pairing.
**How to recognize it:** same bytes and kernel, but time changes a lot when the line moves to a row or the NoC flips; per-Tensix-core time grows with outstanding reads on the line; a full-grid read+write copy runs below the DRAM ceiling (read+write bytes ÷ device kernel duration < ~400 GB/s on BH p150b).
**Helps when:** ≥ 16 outstanding 2 KB reads on the line (8 Tensix cores × 16 per barrier): column → row WH B0 246 765 → 84 917 ns = **2.91×** · BH 97 835 → 43 723 ns = **2.24×**; reads NoC1 → NoC0 WH B0 278 002 → 85 066 ns = **3.27×** · BH 107 508 → 43 806 ns = **2.45×**; whole grid (130 Tensix cores), 32 MB copy: 208 978 → 173 195 ns = **1.21×** (BH). A quarter of one stream's writes on the read NoC (`write_split=4`) only where the full-grid DRAM write stream sits below the ceiling: 16 MB L1→DRAM 60 141 → 53 772 ns = **1.12×** (BH). Reversed pairing (reads NoC1 / writes NoC0) on only the 3 worker columns nearest DRAM (`swap_columns=3`) while a full-grid copy is below the DRAM ceiling and bandwidth-bound: 8 MB read+write 24 675 → 21 474 ns = **1.15×**, 65 Tensix cores 67 MB **1.10×**, 34 MB at 64 pages per barrier 84 134 → 78 665 ns = **1.07×**, DRAM→L1 1.09× (BH).
**Does not help when:** latency-bound line (2 Tensix cores × 1 read per barrier): column → row WH B0 **1.03×** · BH **1.01×**. On a single Tensix core the default NoC pairing is WH B0 **0.94×** · BH **1.02–1.06×**. Payload size is not the boundary (16 tiles still 1.51×, WH B0); reads in flight are. BH p150b: write split on a stream already at its measured limit (whole grid, 32 MB, 388 GB/s): **1.02×**; where the NoC is the bound it loses (DRAM→L1 **0.88×**, 8-core row **0.79×**); `NOC_MODE::DM_DYNAMIC_NOC` alone costs 9–27% on 1–2 Tensix cores. Column swap on a long full-grid stream at its measured limit (176 MB, 408 GB/s): 432 281 → 429 853 ns = **1.01×**; at 1 page per barrier **1.00×**; 34 MB at 16 pages per barrier 1.03×; 6 of 13 columns swapped on that stream 0.97×; every column 0.62–0.86× (BH).
**Gist:** with ≥ ~16 pages in flight, use `row_wise=True` (row/diagonal) and keep reads on NoC0 / writes on NoC1 on most of the grid. Measured exception: on a full-grid copy below the DRAM ceiling, give the 2–4 worker columns nearest a DRAM column (ask the device: `get_optimal_dram_bank_to_logical_worker_assignment`) the reversed pairing; never more than ~a third of the grid. With 1 read per barrier fix latency first. Split writes across NoCs only for a full-grid write stream below the DRAM ceiling, a quarter at most.
**Code:** `examples/noc_placement/noc_placement.py` — `_ordered_cores()` (incl. `grid`), `_dm_config()` (NoC + `NOC_MODE`), `dram_adjacent_columns()` + the two kernel groups in `_copy()` (`swap_columns`); `kernels/copy_writer.cpp` `write_split` (every k-th page on the read NoC, two-NoC barrier).
**See also:** `split_reader`, `mcast_topology`, `tile_reorder`.

## tensix_all_reduce_ring_transport — data movement below the ceiling: contention
**Situation:** a reduce-and-forward ring of neighbour L1 writes whose ring order runs against the chosen NoC's routing direction.
**How to recognize it:** the same ring payload on NoC0 vs NoC1 differs by a large factor on a line; the semaphore-only variants differ by only ~2×.
**Helps when:** ring along a line (all hops one direction), 12 KiB per hop, 1×8 × 8 groups NoC1 → NoC0: WH B0 26 373 → 4 364 ns = **6.04×** · BH 10 308 → 2 613 ns = **3.94×**.
**Does not help when:** a 2-row serpentine (equal traffic both directions), 2×8 × 4 groups: WH B0 48 920 → 47 490 ns = **1.03×** · BH 19 554 → 19 309 ns = **1.01×**.
**Gist:** on line rings keep ring order along the NoC's routing direction; on a serpentine, switching NoC does nothing — reorder or split the ring.
**Code:** `examples/tensix_all_reduce_ring_transport/program_descriptor_with_inline_kernels.py` — `create_program_descriptor()` `use_noc1` branch (host only; same `_PAYLOAD_RING_KERNEL`).
**See also:** `noc_placement`, `tensix_all_reduce`.

## bank_stagger — data movement below the ceiling: contention
**Situation:** every Tensix core walks its DRAM data in the same order and the data lines up on the banks — a width-sharded DRAM source with one shard per bank, or an interleaved source split by width (Tensix cores share rows) or by height on Blackhole (rows start at `32·k`, `32·k % 8 == 0`) — so at any moment the whole grid reads one bank; lever: start each Tensix core's walk at a different block (`stagger_blocks`) or row (`stagger_rows`) and wrap. This is a property of every read loop over such a source, not of one read path: a generic `TensorAccessor` loop that walks column blocks `0, 1, 2, …` on every Tensix core has it just as much as a dedicated gather — stagger each loop that walks the source, not only the one you tuned.
**How to recognize it:** map each Tensix core's first page to its DRAM bank (shard → bank for width-sharded; row `r` → bank `r % num_banks` for interleaved): every Tensix core starts on the same bank and steps through the banks in lockstep. Same transactions and bytes; only the order differs. In code: a column-block loop that starts at block 0 on every Tensix core over a width-sharded source is this case even if rows are already rotated — rotating rows does not change which bank a column block lives on.
**Helps when:** width-sharded source, few blocks per Tensix core, 8 blocks per core, 256 B reads: BH p300c (110 Tensix cores) `3520×1024` 101 361 → 77 087 ns = **1.32×** · BH p150b (120 Tensix cores) `3840×1024` 111 677 → 84 255 ns = **1.33×**; 1024 B reads 1.16× (p300c) / 1.19× (p150b).
**Does not help when:** interleaved source with several blocks per Tensix core: `stagger_rows`, `128×56320`, 4 blocks per core 66 462 → 66 040 ns = **1.01×** (BH p300c); at 1 block per core it is only 1.04–1.07× (~0.3–1.3 µs saved; p150b 1.04–1.06×). On the width-sharded source the gain shrinks as blocks per core grow: 16 blocks 1.19× / 1.12–1.13× (256 B / 1024 B) — do not extrapolate the 8-block numbers. WH B0 (12 DRAM banks): not measured.
**Gist:** pick the variant by what sets the bank, then start each Tensix core at a different point and wrap. Width-sharded or bank-aligned source — the column block sets the bank: rotate blocks (`stagger_blocks`, Tensix core k starts at block `k % n_w`); rotating rows there leaves every Tensix core on the same bank (`rows` on the width-sharded shapes: **0.99–1.01×**, BH p150b). Interleaved source split by height or width — the row sets the bank: rotate rows (`stagger_rows`, row `k % 32`); rotating blocks there does nothing (**0.99–1.00×**, BH p150b). Both are compile-time switches, so flip them per call and keep them where they pay — mostly width-sharded sources with few blocks per core. Writes into width-sharded or bank-aligned outputs are the same pattern (README).
**Code:** `examples/bank_stagger/kernels/bs_reader.cpp` — `if constexpr (stagger_blocks)` / `if constexpr (stagger_rows)` (and `stagger_blocks` in `bs_writer.cpp`); `bank_stagger.py` `create_program_descriptor()` sets `blk_rot` / `row_rot` per Tensix core (compute kernel unchanged).
**See also:** `noc_placement`, `read_coalescing` (the same width-sharded source: one wide read per contiguous block).

# Redundant reads

## shared_input_reuse — redundant reads
**Situation:** many Tensix cores read the same DRAM bytes: (1) a multi-MB input every Tensix core streams in chunks, or (2) a small window (bias, scale) every Tensix core keeps resident in L1 while streaming its own rows. Lever: one injector reads once and multicasts; (1) chunk by chunk with an ack-then-broadcast handshake (`mcast_pipe`), (2) one-shot, a semaphore set per chunk and no handshake.
**How to recognize it:** N Tensix cores read identical page ids, so DRAM bytes = N × unique bytes. (1) Check the chunk size (bytes per handshake). (2) Compute r = window bytes ÷ x bytes per Tensix core, and check whether the per-core stream is DRAM-bound (bytes ÷ time near the ceiling).
**Helps when:** (1) chunks amortize the handshake. 1216-tile stream, 64-tile chunks: WH B0 (2×8 = 16 Tensix cores) 255 592 → 191 246 ns = **1.34×** · BH p150b (2×12 = 24 Tensix cores) 150 228 → 77 777 ns = **1.93×** · BH p150b 13×10 grid (2×13 = 26) 177 524 → 78 360 ns = **2.27×** (older BH P150 1.71×, P100a 1.82×); 16-tile chunks BH 1.32× / 2.03× (WH 0.93×). (2) r ≥ 0.5, BH p150b 13×10: 130 Tensix cores, 256 KB window, 65 MiB x (r = 0.5) 437 387 → 364 948 ns = **1.20×**; r = 1 **1.51×**; 64 KB window, 16 MiB **1.21×**; 16–64 Tensix cores at r ≥ 0.5 1.06–1.35×. Gain ≈ 1 + r/2 while DRAM-bound.
**Does not help when:** (1) small chunks: 8-tile WH B0 214 339 → 262 332 ns = **0.82×** · BH 24 cores 0.96× (26 cores 1.50×); 1-tile WH 0.70× · BH 0.64×. Crossover WH ~32 tiles (64 KB) per chunk, BH between 8 and 16 (24 cores) or 2 and 4 (26 cores, slower baseline). (2) BH p150b 13×10, r ≤ 0.125: 130 Tensix cores, 16 KB window 92 383 → 92 609 ns = **1.00×**; 32 Tensix cores, 256 KB window, 64 MiB 0.96–1.00×; windows ≤ 16 KB on ≥ 64 Tensix cores 0.96–1.03×. A per-chunk handshake on (2) costs ≈ 1.2 µs per chunk on 130 Tensix cores: 1-tile chunks 124 342 → 141 805 ns = **0.88×**.
**Gist:** (1) multicast a shared stream only with chunks large enough to amortize the handshake; otherwise enlarge the chunks first, or keep per-core reads. (2) Broadcast a resident window once, with large chunks and no handshake, when it is ≥ half of each Tensix core's own x bytes. Waiting for the whole window before streaming is free, because the first row needs all of it; each handshake round is not.
**Code:** `examples/shared_input_reuse/shared_input_reuse.py` — `create_program_descriptor()` (`per_core_dram` vs `ttnn.Mcast` path); `examples/shared_input_reuse/resident_window.py` — `create_window_program_descriptor()`, `_READER_KERNEL` `get_window` (`WINDOW_PER_CORE` / `WINDOW_ONESHOT` / `WINDOW_LOCKSTEP`).
**See also:** `mcast_topology`.

## mcast_topology — redundant reads
**Situation:** a 2-D work split where every Tensix core in a row needs the same A slice and every Tensix core in a column the same B slice, each fetched from DRAM; lever: two 1-D multicasts (`Mcast` channels grouped `RowMajor` + `ColumnMajor`).
**How to recognize it:** count Tensix cores reading identical tiles — the line length is the DRAM-read reduction factor.
**Helps when:** a big grid with several tiles per Tensix core. 8×8 (lines of 8), Mt=8 Nt=32 Kt=4: WH B0 16 204 → 8 677 ns = **1.87×** · BH 8 698 → 4 327 ns = **2.01×**; Kt=16 WH 2.67× · BH 3.27×; Kt=64 WH 3.47× · BH 3.90×. BH full 10×12 = 120 Tensix cores, Kt=4: 14 171 → 5 849 ns = **2.42×** (Kt=16 4.18×).
**Does not help when:** lines of ≤ 4 Tensix cores: 4×4 WH B0 4 186 → 4 056 ns = **1.03×** · BH 1 791 → 2 252 ns = **0.80×**; 2×2 WH 0.73× · BH 0.65×; 1×8 WH 0.84× · BH 0.75×; 2×8 WH 0.86× · BH 0.91×.
**Gist:** use two 1-D multicasts only when the split fills a big grid with several tiles per Tensix core; on ≤ 4×4 grids per-core reads match (WH) or beat (BH) them. A 2-D *work* split needs 1-D multicasts. These numbers are matmul operands fetched per output block; a one-shot broadcast of a small resident window (a bias, a scale) is measured in `shared_input_reuse` (resident window).
**Code:** `examples/mcast_topology/mcast_topology.py` — `_PER_CORE_DRAM_READER` vs `_1D_PAIR_READER`, `create_program_descriptor()` `mcast_1d_pair` branch (two `ttnn.Mcast` channels, `RowMajor` + `ColumnMajor`; work split and writer unchanged).
**See also:** `shared_input_reuse`.

# Compute-bound

## compute_block_size — compute-bound: fixed cost per call
**Situation:** a row-parallel compute chain (tilize, tilize, add, matmul, untilize) looped one tile-row at a time.
**How to recognize it:** time vs number of passes over M: ~1.5 µs (WH B0) / ~1.4 µs (BH) per extra pass, flat across payload size.
**Helps when:** many passes, small payload each: M,K,N = 8,4,4 tiles WH B0 29 064 → 17 271 ns = **1.68×** · BH 18 623 → 9 096 ns = **2.05×**; 8,2,16 1.39× (WH B0).
**Does not help when:** few passes that each carry a large payload: 2,16,16 tiles WH B0 37 202 → 35 634 ns = **1.04×**. BH has no flat case that fits L1: 2,16,16 is 19 976 → 18 693 ns = **1.07×** (on BH the per-pass payload time is shorter while the fixed cost stays).
**Gist:** run each helper on the whole row-parallel block (or the largest L1 allows); also drop data-format reconfig at boundaries where the format is constant (up to 1.19× on WH B0, see README). Size any block, chunk or DEST window that walks W as balanced pieces with a ragged last piece (pieces = ⌈W / cap⌉, piece = ⌈W / pieces⌉), never as the largest divisor of W under a cap: a prime tile count (127 tiles = 4064 elements) then collapses to 1-tile pieces — `resident_shard_locality` README, BH p150b: [24, 4064] 68.6 µs with 1-tile chunks vs 10.2 µs balanced.
**Code:** `examples/compute_block_size/program_descriptor_with_inline_kernels.py` — `block_rows_for()`, `create_program_descriptor()` (host only; `_COMPUTE_KERNEL` unchanged, block size is a compile-time arg).
**See also:** `compute_fusion`.

## compute_fusion — compute-bound: L1 round-trips
**Situation:** one helper call per op, each packing its result to a CB that the next op unpacks.
**How to recognize it:** the phase after the producer is unpack-bound although its math is cheap; check whether the consumer is SFPU or FPU.
**Helps when:** SFPU consumer, small work per call: `sfpu_chain` 4 tiles WH B0 9 674 → 8 632 ns = **1.12×** · BH 6 386 → 5 745 ns = **1.11×**; the win is ~0.6–1 µs per call, so it shrinks with tile count (~1.05× at 64 tiles, both). FPU → FPU chain (`fpu_chain`, `(a+b)*c`) at ≤ 2 tiles per call: BH 1 tile 349 → 314 ns = **1.11×**, 2 tiles 1.05×.
**Does not help when:** FPU consumer: `fpu_sfpu` 64 tiles (dest-reuse) WH B0 77 734 → 84 105 ns = **0.92×** · BH 54 023 → 58 328 ns = **0.93×** — the DEST → SRC move costs more than the pack + unpack it replaces. `fpu_chain` from 4 tiles per call (crossover 2–3, BH): 4 tiles 731 → 759 ns = **0.96×**, 64 tiles 5 908 → 8 226 ns = **0.72×** — ~40 ns per tile of DEST → SrcA move outweighs the second pass's ~80–120 ns fixed cost.
**Gist:** keep intermediates in DEST when the next op is SFPU; for an FPU consumer pack to L1 and let the unpacker feed it back, unless a call covers only 1–2 tiles (crossover ≈ the extra pass's fixed cost ÷ ~40 ns per tile, BH).
**Code:** `examples/compute_fusion/program_descriptor_with_inline_kernels.py` — `_SFPU_CHAIN_KERNEL`, `_FPU_SFPU_KERNEL`, `_FPU_CHAIN_KERNEL` `if constexpr (method == …)` branches, `_VARIANT_SPEC` (kernel only; host adds scratch CBs); work-per-call sweep `test_compute_fusion_per_call`.
**See also:** `eltwise_l1_vs_dest_accumulate`, `sfpu_tile_scope`.

## eltwise_l1_vs_dest_accumulate — compute-bound: L1 round-trips
**Situation:** a running L1 accumulator rebuilt each step by unpacking it, adding on the FPU and packing it back (`rmw`).
**How to recognize it:** `rmw` grows ~370 ns (WH B0) / ~150 ns (BH) per step while packer L1-accumulation (`pack_l1_acc`) costs ~90 / ~27 ns per step.
**Helps when:** `rmw` → `pack_l1_acc` at every step count: 64 fp32 steps WH B0 23 784 → 5 769 ns = **4.12×** · BH 9 772 → 1 857 ns = **5.26×**; 2 steps WH 2.03× · BH 2.25×. DEST-resident `dest_acc` over `pack_l1_acc` pays sooner on BH: 64 steps WH 1.30× · BH 1 857 → 922 ns = **2.01×**; 4 steps WH 1.09× · BH 1.15×.
**Does not help when:** short loops for the DEST-resident version: 2 steps `pack_l1_acc` → `dest_acc` WH B0 367 → 370 ns = **0.99×** · BH 155 → 155 ns = **1.00×**.
**Gist:** fold pairs into the L1 accumulator with `pack_l1_acc`; reserve DEST (`dest_acc`) for loops of ≥ 4 steps when DEST is free (WH needs longer loops for it to matter). Syntax for one stream: README.
**Code:** `examples/eltwise_l1_vs_dest_accumulate/eltwise_l1_vs_dest_accumulate.py` — `_ACCUMULATE_KERNEL` `if constexpr (method == …)` branches, `_METHOD` (kernel only; host unchanged).
**See also:** `compute_fusion`, `reduce_accumulate`.

## reduce_accumulate — compute-bound: reduction
**Situation:** a SUM/mean reduce of N tiles written with the reduce library (matmul-with-ones per tile); lever: pairwise `add_tiles` accumulate + one SFPU finalize.
**How to recognize it:** library time grows ~linearly per tile; the fast path has a ~800–900 ns (WH B0) / ~450–600 ns (BH) floor plus a small slope.
**Helps when:** WH B0 ≥ 8 tiles reduced per output; BH col / scalar ≥ 8, row ≥ 16. 32 tiles: row WH 3 652 → 1 865 ns = **1.96×** · BH 1 385 → 800 ns = **1.73×**; col WH 1.72× · BH **2.97×**; scalar WH 2.93× · BH 3.73×. BH 8 tiles: col 1.35×, scalar 1.48×; BH row 16 tiles 1.24×.
**Does not help when:** WH B0 ≤ 4 tiles: row 1 tile 467 → 940 ns = **0.50×**, row 4 0.83×, col 4 0.81×, scalar 4 0.95×. BH: row ≤ 8 tiles (8: 514 → 578 ns = **0.89×**; 4: 0.69×), col 4 tiles 0.96×; scalar 4 tiles is flat — 0.97× on the old reduce helper, 571 → 543 ns = 1.05× on the current one. The example's `dispatch` thresholds are per arch: WH B0 row / col / scalar ≥ 8 / 8 / 8 tiles, BH ≥ 16 / 8 / 8 tiles (`dispatch_min(dim, arch)`; an unknown arch gets the larger value per dim).
**Gist:** accumulate + SFPU finalize only when the reduce spans enough tiles per output (WH ~8; BH 8 for col / scalar, 16 for row); below that use the library reduce.
**Code:** `examples/reduce_accumulate/program_descriptor_with_inline_kernels.py` — `_HELPER_KERNEL` vs `_FAST_KERNEL`, `_resolve()` + `dispatch_min(dim, arch)` / `_DISPATCH_MIN` for `dispatch` (separate compute kernel per variant).
**See also:** `row_reduce_accumulate`, `reduce_block`.

## row_reduce_accumulate — compute-bound: reduction
**Situation:** a row mean over W tiles written as one `reduce<SUM, REDUCE_ROW>` over the row; lever: pairwise `add_tiles` into DEST then one finalize reduce (`dest_accum_pairs`).
**How to recognize it:** the single reduce costs ~70–140 ns (WH B0) / ~35–45 ns (BH) per tile; `dest_accum_pairs` has a ~800 ns (WH) / ~400 ns (BH) floor plus a small per-tile slope.
**Helps when:** WH B0 rows ≥ 16 tiles (bf16 input) or ≥ 8 (fp32); BH ≥ 8 tiles for both. 32 tiles: fp32 WH 4 478 → 2 850 ns = **1.57×** · BH 1 386 → 784 ns = **1.77×**; bf16 WH 2 419 → 1 803 ns = **1.34×** · BH 1 369 → 694 ns = **1.97×**. BH 8 tiles 1.05–1.06×, 16 tiles 1.37–1.46×.
**Does not help when:** narrow rows: bf16 1 tile WH B0 433 → 837 ns = **0.52×** · BH 240 → 413 ns = **0.58×**; 2 tiles WH 0.60× · BH 0.70×; 4 tiles BH 0.83×; 8 tiles WH 0.87× (BH already 1.06×).
**Gist:** use `dest_accum_pairs` (parity resolved at the seed, no zero CB) for wide rows; keep the single reduce for narrow ones. bf16 accumulation, not bf16 input, costs precision (README).
**Code:** `examples/row_reduce_accumulate/program_descriptor_with_inline_kernels.py` — `_COMPUTE_KERNEL` `if constexpr (method == …)` branches, `_METHOD_ID` (kernel; host only varies CBs via `_NEEDS_INTERM` / `_NEEDS_SCALER_CB` / `_NEEDS_ZERO`).
**See also:** `reduce_accumulate`, `reduce_block`.

## reduce_block — compute-bound: reduction
**Situation:** a 2-D `(Ht, Wt, NC)` block reduced along one dim into many output tiles with the default `reduce_tile`; lever: `AccumulateViaAdd` per output tile.
**How to recognize it:** count reduced tiles per output tile (row Wt, col Ht, scalar Ht×Wt) — that, not block size, decides it.
**Helps when:** WH B0 ≥ 8 reduced tiles per output; BH col / scalar ≥ 4, row > 8. Row `(2,32,1)` WH 6 977 → 3 343 ns = **2.09×** · BH 2 565 → 1 296 ns = **1.98×**; col 32 WH 1.88× · BH 3.64×; scalar `(4,8,1)` WH 3.04× · BH 4.12×. BH col `(4,2,1)` 738 → 663 ns = **1.11×**, scalar `(2,2,1)` 1.08×.
**Does not help when:** WH B0 ≤ 4 per output: row `(4,2,1)` 1 307 → 2 569 ns = **0.51×**, row `(2,4,1)` 0.81×, col 0.90×, scalar `(2,2,1)` 1.02×. BH: row ≤ 8 (`(2,8,1)` 825 → 876 ns = **0.94×**, 0.99× on a re-run — flat; 4 tiles 0.66×; 2 tiles 0.39×), col / scalar 2 tiles 0.78× / 0.76×.
**Gist:** opt into `AccumulateViaAdd` only when each output reduces enough tiles (WH ~8; BH 4 for col / scalar, > 8 for row); one DEST per output also avoids the `REDUCE_COL` chunk limit.
**Code:** `examples/reduce_block/program_descriptor_with_inline_kernels.py` — `_HELPER_BLOCK_KERNEL` `algo` arg (`ReduceAlgorithm::Auto` vs `AccumulateViaAdd`), `_FAST_BLOCK_KERNEL`, `_resolve()` (kernel; scaler kernel shared).
**See also:** `reduce_accumulate`, `row_reduce_accumulate`.

## tensix_all_reduce_compute — compute-bound: reduction
**Situation:** a reducer that copies each contributor into DEST, re-runs `add_binary_tile_init()` and does one SFPU add per contributor.
**How to recognize it:** single-Tensix-core reducer time grows ~linearly with (blocks − 1) × tiles with low unpack/pack counts.
**Helps when:** always, growing with blocks: 8 blocks × 6 tiles WH B0 11 178 → 1 899 ns = **5.89×** · BH 6 937 → 740 ns = **9.37×**; 2 blocks WH 1.90× · BH 3.91×, 4 blocks WH 3.01× · BH 6.74×.
**Does not help when:** no slower case exists in the measured range (≥ 2 blocks); the smallest gain is 2 blocks × 1 tile, one call: WH B0 783 → 568 ns = **1.38×** · BH 509 → 392 ns = **1.30×**. FP32 vs BF16 DEST on the fast path: WH 1.03× · BH 0.94× (fp32 DEST slightly slower on BH).
**Gist:** pairwise FPU `add_tiles(..., acc_to_dest=true)`, one init per DEST batch, pack once.
**Code:** `examples/tensix_all_reduce_compute/program_descriptor_with_inline_kernels.py` — `_SFPU_SERIAL_KERNEL` vs `_FPU_DEST_REUSE_KERNEL`, chosen in `create_program_descriptor()` (compute kernel only).
**See also:** `eltwise_l1_vs_dest_accumulate`, `tensix_all_reduce`.

## sfpu_tile_scope — compute-bound: wasted SFPU work
**Situation:** `rsqrt`/`recip` run on all 32 vector ops of a tile whose meaningful result lives on one row or column after a reduction — a REDUCE_ROW result read back through `BroadcastDim::Col` uses column 0 only.
**How to recognize it:** MATH-thread zone ns per SFPU call is flat per vector op (rsqrt ~35.6 ns WH B0 / ~25 ns BH; recip ~17.6 / ~6.5 ns), so cost tracks the vector count.
**Helps when:** SFPU math dominates. Row-0 result: `VectorMode::R` + `ITERATIONS=2` (4 vectors) rsqrt WH B0 1 139 → 156 ns = **7.30×** · BH 795.6 → 109.0 ns = **7.30×**; recip WH 6.69× · BH 5.46× (math zone); whole op on 1 tile WH 2.22× / 1.61× · BH 2.27× / 1.38×. Column-0 result: `c_skip` (`VectorMode::C` + even-parity stride `dst_reg += 2`, 8 vectors) rsqrt BH 748.2 → 194.9 ns = **3.84×** vs all 32 vectors, **1.94×** vs `VectorMode::C` (16 vectors, same body).
**Does not help when:** swapping scopes with the same vector count: `VectorMode::C` → `R` (16 vectors) WH B0 576 → 576 ns = **1.00×** · BH 402 → 402 ns = **1.00×** — this compares equal vector counts only; it says nothing against `c_skip` (8 vectors) or `r_iter2` (4).
**Gist:** scope the SFPU to the minimum vectors covering the result. Row 0: `ITERATIONS=2`. Column 0: one raw-sfpi pass over the 8 even-parity vectors of faces 0/2 (`dst_reg += 2` inside a `VectorMode::C` body). `rsqrt_tile` hardcodes its vector mode and exposes neither `ITERATIONS` nor a parity stride, so `r_iter2` / `c_skip` need the underlying calls (README).
**Code:** `examples/sfpu_tile_scope/program_descriptor_with_inline_kernels.py` — `_SCOPE` (`VectorMode`, `ITERATIONS` per variant), `_KERNEL` `kernel_main()` / `cskip()` (one kernel; compile-time args differ).
**See also:** `reduce_accumulate`.

## matmul_output_subblock — compute-bound: SRC operand reload
**Situation:** `matmul_block` with a 1×1 output subblock, so every output tile reloads both operands into SRC.
**How to recognize it:** sweeping the subblock shape at fixed Mt/Nt/Kt drops time 1.5–1.8× (WH B0) / ~1.46× (BH, Kt = 1 only) at 8-tile subblocks.
**Helps when:** many output tiles per call, and on BH short K. 16×16 output tiles, Kt=1, 1×1 → 2×4: WH B0 24 312 → 13 905 ns = **1.75×** · BH 10 429 → 7 161 ns = **1.46×**. WH holds 1.66–1.69× at Kt=2–12; BH drops to 1.17× at Kt=2 and **1.10×** at Kt=4 (29 238 → 26 654 ns). Tall 8×1 → wide 1×8: WH 1.40× · BH **1.00×** (equivalent on BH). BH 8×8 output tiles 1.34×.
**Does not help when:** only a handful of output tiles: 2×2 output tiles, Kt=1, 1×1 → 2×2 WH B0 670 → 656 ns = **1.02×** · BH 372 → 382 ns = **0.97×**; 2×2 at Kt=8 WH still 1.34× · BH 0.98×.
**Gist:** use the largest subblock that fits DEST (2×4, 4×2, 1×8 — avoid a tall 8×1 on WH; on BH orientation does not matter); with fp32 DEST the budget halves to 4 tiles. On BH expect ~1.1–1.2× once Kt ≥ 2, not the WH 1.7×.
**Code:** `examples/matmul_output_subblock/matmul_output_subblock.py` — `SUBBLOCK`, `create_program_descriptor()` (host only; `_MATMUL_KERNEL` unchanged, subblock shape is a compile-time arg).
**See also:** `tile_reorder`.

## row_major_flat_tiles (sharded) — padding: tiles that are mostly zero
**Situation:** a `Layout::ROW_MAJOR` input sharded in L1 (`HEIGHT_SHARDED`, or the per-core step of `WIDTH_SHARDED` / `BLOCK_SHARDED` before the combine), per-row math that does not depend on tile layout (norm, centering, elementwise), and **fewer than 32 sticks per Tensix core or sticks narrower than 32 elements**. A tilize path stages each shard into 32 × 32 tiles, so it tilizes, reduces, applies and untilizes 32 / S rows and 32 / W columns of zeros for every real one. Lever: flat tiles on the shard itself — the S × W contiguous shard elements read as 1024-element tiles, in place (the CB is the shard), no staging, no padding.
**How to recognize it:** real elements per Tensix core (S × W) far below the tiles it tilizes (ceil(S/32) · ceil(W/32) · 1024); per-cell time that does not shrink with S or W; a 10–30× gap to another implementation of the same op on the same sharded cells.
**Helps when:** BH p150b, per-row reduce + apply (x − mean_row), 64 Tensix cores: **1 stick** per Tensix core, W = 8192: 32 982 → 1 349 ns = **24.45×**, W = 4096 **15.95×**; 4 sticks **7.45×**; 8 sticks **4.08×** (W % 1024 == 0: CB aliased onto the shard). **Narrow sticks** (W = 8 / 16, a multiple of 16 B), many per Tensix core: 1 024 sticks of 8 35 472 → 7 721 ns = **4.59×**, 2 048 sticks of 16 **4.23×** (1024 / W sticks per flat tile; per-stick sums `Σ_j x_j @ S_j`, apply via `@ E_j`, 0/1 matrices). Any other W, 1 stick per Tensix core: zero-tailed flat tiles W = 1056 **4.81×**, W = 544 **3.96×**. With a cross-core combine the gap is larger: a generated per-row reduce + apply op on WIDTH / BLOCK shards (BH p150b) gained **4.0–21.8×** with narrow flat tiles over its own tilize staging at 333–10 000 sticks of 4–16 elements per Tensix core (2 048 sticks of 8, 32 Tensix cores: 145 243 → 11 601 ns).
**Does not help when:** a full tile-row per Tensix core (S ≥ 32) and W ≥ 32 — only the conversion is saved: W % 1024 == 0 1.12–1.46×; zero-tailed flat tiles lose (W = 544, S = 32 **0.59×**; W = 96 **0.30×**; crossover ~S = 16 at W = 544). Narrow sticks with few per Tensix core, **in this example only** (a cheap single-step baseline; the 2W constant tiles built with 16-bit stores, ~5–10 µs per launch): 128 sticks of 16 **0.52×**, of 8 0.91×. That crossover moves with the op's tilize-path cost and the constant build (whole-word stores: 3.7 → 1.7 µs in the generated op) — measure against the op's own tilize path; ~150 / ~300 sticks is not a threshold.
**Gist:** pick by W per Tensix core: W % 1024 == 0 → `cb_descriptor_from_sharded_tensor` with the page size overridden to one tile, sum each stick's W / 1024 flat tiles (REDUCE_SCALAR), scalar-broadcast apply; W divides 16 → in place, `matmul_tiles` against 0/1 S_j / E_j tiles the reader builds once (in a flat tile a stick of W | 16 elements lies in one tile row); otherwise zero-tailed flat tiles while sticks per Tensix core are below the crossover. For WIDTH / BLOCK shards the per-core partial sums feed the usual combine. Zero L1 with `Noc::async_write_zeros`, not RISC-V stores.
**Code:** `examples/row_major_flat_tiles/program_descriptor_with_inline_kernels.py` — `_create_l1_program_descriptor()`, `_L1_READER` / `_L1_WRITER` modes 0 / 1 / 2, `_REDUCE_NARROW_COMPUTE`, `flat_mode()`, `narrow_matrices()`; README section "L1-sharded reduce".
**See also:** `tensix_all_reduce` (the combine after a WIDTH-sharded per-core step), `resident_shard_locality`.

## row_major_flat_tiles — compute-bound: format conversion the math does not need
**Situation:** a `Layout::ROW_MAJOR` op on **interleaved DRAM** that tilizes 32 stick pieces, computes, and untilizes, where the math does not depend on where an element sits inside a tile — elementwise, or a per-row reduction + apply whose rows are whole flat tiles (W % 1024 == 0); lever: use 1024 contiguous row-major elements in a CB page as a 32×32 tile directly — no tilize, no untilize. (Sharded inputs: the entry above; its gains are padding, and none of this entry's limits apply there.)
**How to recognize it:** time the tilize and untilize stages: ~170 ns per tile together on WH B0 (baseline − lever, 1 Tensix core, any op); a large share only when the math per tile is light and the Tensix cores, not DRAM, set the time.
**Helps when:** WH B0 n150, few tile-rows: eltwise relu [32, 4096] on 1 Tensix core 59 222 → 37 132 ns = **1.59×**, [512, 4096] on 16 **1.42×**; reduce x − mean_row(x) [32, 8192] (8 flat tiles per row) 83 321 → 45 006 ns = **1.85×**, [512, 4096] 1.30×.
**Does not help when:** DRAM-bound full grid (186–199 GB/s read + write): 1.00×; heavy math per element (16 relu passes) 1.04–1.09×; reduce rows of 1 flat tile 1.08× at best. A per-row reduction with W % 1024 != 0 on interleaved DRAM is refused here (a DRAM page is one stick). BH not measured for interleaved DRAM.
**Gist:** feed staged ROW_MAJOR pages straight to layout-agnostic math; per-row reduce: FPU `reduce_tile` for 1–2 flat tiles per row, DEST accumulate + SFPU collapse from 4 (WH B0); issue a block's transfers flat-tile column by column across its sticks.
**Code:** `examples/row_major_flat_tiles/program_descriptor_with_inline_kernels.py` — `_ELTWISE_COMPUTE` `if constexpr (flat)`, `_REDUCE_FLAT_COMPUTE`, `_READER` / `_WRITER` mode 1 + `order`, `resolve_reduce_algo()`.
**See also:** `width_split` (ROW_MAJOR reduce + apply on few tile-rows), `reduce_accumulate`.

## retile_face_regroup — compute-bound: format conversion the math does not need
**Situation:** a `Layout::TILE` tensor must change tile height (`[th_in, 32]` → `[th_out, 32]`, th ∈ 1…32) — a byte permutation: one face row (16 elements, 32 B) is contiguous in every tile shape and each output face row is one input face row; lever: gather the output tiles straight from the staged input tiles in the reader (no compute kernel), **one NoC read and one loop iteration per run** of min(input face height, output face height) consecutive face rows (16 ↔ 32: a whole 512 B face).
**How to recognize it:** a retile path that untilizes to sticks and tilizes again, or a reader that loops per 32 B face row; its time grows with face rows, not bytes, on few Tensix cores (BH p150b: ~4 µs for two 32×32 tiles).
**Helps when:** both sides have ≥ 8-row faces, few Tensix cores. BH p150b, [32, 64] 16 → 32 on 1 Tensix core: via row-major 4 133 → runs 1 134 ns = **3.64×**; [32, 256] 32 → 16 **6.12×**; [128, 512] 16 → 32 on 8 Tensix cores **5.03×**; 8 → 4 1.72×. One read per face row without the compute kernel is no faster than the round trip (0.86–1.24×): the loop per face row is the cost.
**Does not help when:** a side has 1- or 2-row tiles (32 B runs whatever the loop): 1 → 32 0.95–1.07×; smaller on a DRAM-bound full grid: [2048, 2048] 16 ↔ 32 1.40–1.43×.
**Gist:** compute the run length at compile time (min of the two face heights), loop over runs with the source tile from row / th_in and both offsets from (face, face row), and read each run with one local NoC read; skip the compute kernel when nothing else needs it. For 32 B runs the per-read issue cost is what to cut next.
**Code:** `examples/retile_face_regroup/program_descriptor_with_inline_kernels.py` — `_READER` mode 2 (`run`), `face_row_offset()`.
**See also:** `row_major_flat_tiles` (skip conversions the math does not need), `read_coalescing` (many small reads of contiguous bytes, DRAM side).

# Cross-core communication

## tensix_all_reduce — cross-core communication
**Situation:** Tensix cores in an L1-sharded group all need the group sum, and one root Tensix core gathers and adds every contributor serially, then multicasts (`reduce_root_mcast`). A row norm (RMS / layer norm) whose W is split across Tensix cores — W-split interleaved or WIDTH-sharded — is a group all-reduce of one partial per tile-row per member, and every member needs the total back (what the partial ships as — a row vector instead of whole tiles: `tensix_all_reduce_row_vector`). An all-gather (every member receives every partial and adds them itself) also gives every member the total, but it is the slowest topology measured here (see **Does not help when**).
**How to recognize it:** the root alone is busy for (group size − 1) × tiles-per-core adds while the others idle.
**Helps when:** groups ≥ 8 Tensix cores and enough tiles per core: `reduce_scatter_mcast` on 1×8 × 8 groups, 6 tiles WH B0 6 145 → 3 646 ns = **1.68×** · BH 2 592 → 1 817 ns = **1.43×**. BH 1-D crossover 2–4 tiles per core; 16 tiles 1.61×. Large payloads on groups of ≥ 2 rows: 4×4 32 tiles 19 897 → 4 930 ns = **4.04×**, 5×6 16 tiles **4.66×** (BH, isolated groups; 1.07–1.56× packed across the grid); lines of ≥ 10 Tensix cores need the push form (`reduce_scatter_push`): BH p150b 1×13 32 tiles 17 272 → 12 771 ns = **1.35×**. Signal after `noc_async_writes_flushed()` instead of a write barrier (`*_flush` variants), 1–6 tiles per core: push 1 493 → 1 260 ns = **1.19×**, pull 1.03–1.08× (BH, 4–26 members).
**Does not help when:** all-gather in place of a reduction — every member receives every other member's block and reduces locally (`unicast_all_gather` / `mcast_all_gather`): the slowest family on every packed placement in `report.md` (6 tiles per Tensix core), as a speedup vs the best reduction: WH B0 `1x8` 22 962 / 8 938 ns vs 3 647 ns reduce-scatter = **0.16× / 0.41×**, `2x8` 0.14× / 0.41× · BH (bh-50, 13×10 grid) `2x8` 22 300 / 13 345 ns vs 3 641 ns tree = **0.16× / 0.27×**, `8x2` 0.08×, `4x4` 0.11×; its traffic grows with the square of the group size. 4-core groups WH B0 3 976 → 4 663–5 120 ns = **0.78–0.85×** · BH 2 086 → 3 812 ns = **0.55×**; 1 tile per core WH 1 614 → 1 994 ns = **0.81×** · BH 990 → 1 326 ns = **0.75×**; BH 6-core half-row groups: tree ≈ root, reduce-scatter 0.95× — keep root reduction there. BH p150b: pull form on 1-D lines with large payloads (the "gone by 32 tiles" case): 1×13 16 tiles 8 916 → 10 821 ns = **0.82×**, 1×8 32–48 tiles packed 0.95–0.97×. Root reduction stops fitting past (G + 2) · tiles ≈ 670 tiles of L1 per Tensix core (BH p150b's L1). Flush lever: null by 32 tiles per core (0.97–1.05×, BH p150b).
**Gist:** never all-gather to all-reduce — gather to a reducer (root, tree leaders, or reduce-scatter owners) and multicast the result back. Reduce-scatter for well-fed groups of 8+; root (or BH tree) reduction for small groups or tiny payloads; on 2-D groups packed across the grid the tree wins (BH bh-50, 6 tiles per Tensix core, `report.md`: `2x8` tree 3 641 ns vs reduce-scatter 6 443 ns vs root 5 339 ns; `4x4` 3 584 vs 4 896 vs 5 209 ns); on lines past ~16 tiles per core use the push form; reduce-scatter also needs far less L1 per Tensix core (README). When a data write and its semaphore increment share NoC, VC and destination, flush rather than barrier before the increment (~0.1 µs per signal, BH p150b) and keep one barrier at kernel exit — and stress the result under the op's real launch sequence before relying on it: the same substitution in `width_split`'s combine returned wrong row sums in ~7% of sweep runs, and never when the failing shape was launched alone.
**Code:** `examples/tensix_all_reduce/program_descriptor_with_inline_kernels.py` — `_create_reduce_root_descriptor()` + `_REDUCE_ROOT_KERNEL` vs `_create_reduce_scatter_descriptor()` + `_REDUCE_SCATTER_KERNEL` (pull) / `_create_reduce_scatter_push_descriptor()` + `_REDUCE_SCATTER_PUSH_KERNEL`; flush lever `_SIGNAL_FENCE` (`fence_before_signal()`, `SIGNAL_AFTER_FLUSH` via `_signal_defines()`) in the `*_flush` variants (host and dataflow kernels).
**See also:** `tensix_all_reduce_row_vector` (a per-row vector instead of whole tiles), `tensix_all_reduce_compute`, `tensix_all_reduce_ring_transport`, `tensix_all_reduce_wave_pipeline`.

## tensix_all_reduce_row_vector — cross-core communication
**Situation:** A row reduction WIDTH_SHARDED across K Tensix cores, each member's partial is one value per row (column 0 of a float32 tile per tile-row), one owner per tile-row adds the K partials and every member needs the totals back (`row_sum_all_reduce`); choices: ship the whole 4096 B tile, faces 0/2 (2 × 1024 B) or the 32 datums as one 128 B row, and return by per-owner unicast to all K members or one root multicast.
**How to recognize it:** Device kernel time grows ~linearly with K at fixed work per Tensix core (whole tile + unicast, b = 1, BH p150b: K = 16 4.0 µs → K = 128 20.0 µs), because each owner takes K partials in and issues K result writes.
**Helps when:** BH p150b, b = tile-rows per member, w = 1: faces 0/2 over whole tile at every K, most with multicast — K = 128, b = 4 13 261 → 9 355 ns = **1.42×**; K = 8, b = 4 unicast 1.16×. Row over faces at K ≥ 32 any b, or K = 12–16 with b ≥ 4: K = 64, b = 1 mcast 5 156 → 3 570 ns = **1.44×**; K = 12, b = 4 1.14×. Multicast return from K = 12: K = 64, b = 1 tile partial 10 948 → 6 736 ns = **1.63×**. Both: K = 128, b = 4 `tile_partial_unicast` 25 546 → `row_partial_mcast` 5 424 ns = **4.71×**. Faces 0/2 return on a unicast with b = 4: 1.10–1.18×.
**Does not help when:** BH p150b: row partial at K ≤ 8, b = 1 0.83–0.94× (two transposes, the transpose back, the zero-fill); K = 12–16, b = 1 null (0.99–1.04×). Multicast return at K ≤ 4: 0.84–0.93× (K = 8 marginal, 1.05–1.13×). Faces 0/2 return under multicast: **0.67–0.81×** at b = 4 (K = 16 4 225 → 6 301 ns; 2b small multicasts instead of one b × 4 KB), 0.93–0.97× at b = 1; on a unicast with b = 1 null (0.95–1.01×). Faces over tile at K ≤ 4, b = 1: 1.01–1.04× (null). WH B0 n150 (8×8): the crossovers sit at smaller K — row + multicast is already fastest at K = 8, b = 1 (5 310 → 3 625 ns = **1.46×**; row over faces 1.10×, BH 0.94×), row over faces 1.20× at K = 12, b = 1 (BH 0.99×), faces 0/2 unicast return pays at b = 1 (K = 64 **1.24×**, BH 0.95×), multicast return null at K = 4 (1.02×); still loses: faces return under multicast (K = 16, b = 4 **0.86×**), row over faces at K = 4, b = 1 (0.95×). K = 64, b = 1 `tile_partial_unicast` → `row_partial_mcast`: 27 992 → 5 037 ns = **5.56×** (WH).
**Gist:** Never ship the whole tile. K ≤ 8: faces 0/2 + unicast return; K = 12–16: faces or row at b = 1, row at b ≥ 4, multicast return; K ≥ 32: row (K × 128 B in, ⌈K/32⌉ tiles to column-reduce) + multicast. Return the un-expanded column-0 tile (apply with `mul_tiles_bcast_cols`); trim it to faces 0/2 only on a unicast return with b ≥ 4, never under multicast. On WH B0 the crossovers move down: K ≤ 4 faces 0/2 + faces 0/2 unicast return (any b), K ≥ 8 row + multicast. Zero-fill unused gather rows with NoC reads of the zeros region; keep owners in distinct grid columns.
**Code:** `examples/tensix_all_reduce_row_vector/program_descriptor_with_inline_kernels.py` — `create_row_vector_program_descriptor()` + `_RV_GATHER_KERNEL` (`FACES_PARTIAL` / `ROW_PARTIAL` writes), `_RV_COMPUTE_KERNEL` (`transpose_tiles()`, `REDUCE_COL` vs paired `add_tiles`), `_RV_RETURN_KERNEL` (`MCAST_RETURN`, `FACES_RETURN`, zeros-region fill), `row_owner_indices()`.
**See also:** `tensix_all_reduce` (whole-tile reducers and the flush-before-signal lever), `width_split` (a per-row reduce split across k Tensix cores), `tensix_all_reduce_wave_pipeline`.

## tensix_all_reduce_wave_pipeline — cross-core communication
**Situation:** an L1-sharded group runs a reduce-scatter exchange between two compute steps (each member sends its row partials to the row's owner; the owner sums them and all-gathers the totals) once per block, so exchange and compute run back to back; lever: split the block's tile-rows into waves, so wave k's partials travel while wave k+1 is computed and wave k is applied as soon as its totals land.
**How to recognize it:** compute and exchange take about the same time: stubbing either alone barely moves the kernel time while stubbing both collapses it, and the compute step after the exchange waits on its result.
**Helps when:** each wave keeps ≥ 16 tiles of compute per Tensix core. 8×8 groups of 8 Tensix cores, 32 tile-rows × 4 tiles per Tensix core: 1 wave 22 007 → 4 waves 16 290 ns = **1.35×** (2 waves 1.23×, 8 waves 1.34×) · 8 tile-rows × 16 tiles: 13 897 → 12 031 ns = **1.16×** at 4 waves (BH p150b).
**Does not help when:** waves of ≤ 2 tiles per Tensix core: BH p150b 8 tile-rows × 1 tile, 4 waves 5 484 → 5 972 ns = **0.92×**, 8 waves (1 tile) **0.65×** — each wave adds a semaphore round and too little compute to hide it. One tile-row per wave funnels the wave through one owner: 8 × 16 at 8 waves **1.03×** (vs 1.16× at 4). WH B0 n150 (8×8 groups): 32 × 4 at 4 waves 47 342 → 40 375 ns = **1.17×** (8 waves 1.22×); 8 × 16 at 4 waves 1.19×; 8 × 1 at 4 waves **0.89×**, 8 waves 0.72× — same verdicts, except one tile-row per wave: 8 × 16 at 8 waves still **1.17×** on WH.
**Gist:** pipeline the exchange in ~4 waves per block, keeping ≥ 16 tiles and ≥ 2 tile-rows per wave per Tensix core; give each wave its own semaphore pair (one counter cannot tell wave k's arrivals from a faster member's wave k+1); drive the four exchange steps from a non-blocking poll loop, since any blocking wait serializes the waves again; order compute as all partials, then owned sums, then the apply step wave by wave. L1 cost: the one-shot's pages plus one semaphore pair per wave.
**Code:** `examples/tensix_all_reduce_wave_pipeline/program_descriptor_with_inline_kernels.py` — `_EXCHANGE_KERNEL` poll loop (`try_send` / `try_push_gather` / `try_allgather` / `try_push_result`), `_COMPUTE_KERNEL` wave order, `wave_plan()` (one kernel for both; `one_shot` = 1 wave).
**See also:** `tensix_all_reduce`, `tensix_all_reduce_ring_transport`.

## resident_shard_locality — cross-core communication
**Situation:** an L1-sharded ROW_MAJOR input (HEIGHT or BLOCK, bf16 or fp32) that the op tilizes → computes → untilizes into an L1-sharded output, with the work dealt out like an interleaved tensor (tile-rows of 32 sticks over the Tensix cores, each stick fetched from its owner through a sharded `TensorAccessor`); lever: make the work split the shard spec — each Tensix core copies its own sticks locally into a staging CB, one ≤ 32-tile column chunk at a time, padding a partial last tile-row and a partial last tile-column locally — and when the shard is whole tile-rows ≤ 32 tiles wide, alias the input/output CBs onto the shards. Same problem when input and output are both sharded but with **different** shard specs (an op that also reshards, e.g. a layout conversion into another ND or legacy 2-D shard spec): a work split that follows only the output shards and fetches each input stick — or each shard-width piece of a stick — through a sharded `TensorAccessor` is this example's `resplit` baseline.
**How to recognize it:** stub the reader's NoC reads — time collapses (60 → 24 µs, BH); the same op on 1 vs all Tensix cores with the same per-core shard grows ~11× (BH p150b) instead of staying flat; a local path gated on shard height % 32, shard width % 32, or "the whole row fits in L1" (each gate sends real shards back to the gather).
**Helps when:** ≥ 3 sticks per Tensix core at any stick width, or any stick count at ≤ 2 KB sticks — for any shard height AND width. BH p150b, 13×10 (130 Tensix cores): HEIGHT [72, 544] 59 221 → 5 498 ns = **10.77×**; wide rows chunked into ≤ 32-tile column chunks: [24, 4064] (127 tiles per stick) 81 129 → 10 222 ns = **7.94×**, [17, 5120] (160 tiles) 132 890 → 11 976 ns = **11.10×**, using 384 KB of CBs per Tensix core where whole-row staging needs 1 524 / 1 920 KB. Partial-width BLOCK on the 10×13 grid (K = 13): [311, 320] **5.47×**, [221, 400] 55 783 → 9 850 ns = **5.66×**, [23, 848] **6.28×**, [16, 848] **4.25×**, fp32 [13, 632] 11 939 → 5 596 ns = **2.13×**. Grows with Tensix cores: 1.03× (1), 1.29× (2), 6.6× (13), 10.9× (130). Aliasing on top, whole-tile shards: [32, 1024] 4 247 → 2 720 ns = **1.56×** over local.
**Does not help when:** ≤ 2 sticks per Tensix core of ≥ 8 KB sticks — the boundary is sticks per Tensix core, not tiles per core or row width: local tilizes a whole tile-row (~68 ns per tile, BH) for 1–2 valid sticks while the re-split packs full tile-rows on fewer Tensix cores: [1, 8192] on 128 Tensix cores 12 074 → 17 423 ns = **0.69×**; [2, 8192] 0.92–0.95×, [1, 4096] 0.68×, [2, 4096] 0.98×; at 3 sticks local already wins (1.37–1.74×). WH B0 n150 (8×8 = 64 Tensix cores): every helps regime holds with smaller gains — [72, 544] 88 918 → 21 698 ns = **4.10×**, [17, 5120] 4.56×, BLOCK [311, 320] 3.75×, [23, 848] 4.36×, fp32 [13, 632] 2.32×, but [24, 4064] only **1.31×** and [221, 400] **1.25×**; aliasing [32, 1024] 1.74×. The `local` path is ~4× slower in absolute time than on BH (21.7 vs 5.5 µs at [72, 544]). Whole-tile-row shards: `local` vs `resplit` flat (1.01–1.03×; BH 1.14–1.26×). The ≤ 2 sticks per Tensix core boundary needs 128 Tensix cores: not measured on WH.
**Gist:** the work split is the shard spec for any shard height and width; pad the last tile-row and tile-column locally. Chunk W into balanced ≤ 32-tile column chunks (chunks = ⌈W tiles / 32⌉, chunk = ⌈W tiles / chunks⌉; not "widest divisor ≤ 32", which turns 127 tiles into 1-tile chunks: 68.6 vs 10.2 µs on BH p150b) and stage only the current chunk, 2 deep. The ≤ 32-tile chunk is this example's L1-fit rule for staging an L1-resident shard — it is not a block width for interleaved or DRAM inputs, where the width that pays depends on the row and must be measured (a fixed 32-tile cap measured both best and 1.33× slower than a 128-tile block on two wide interleaved DRAM shapes, BH p150b) — a local path that does not fit L1 means W is not chunked, never a reason to fall back to the re-split. A row reduction that needs two passes keeps only the tilized row resident (or re-reads the shard for the second pass) and stages the rest per chunk. Input and output shard specs differ: still no per-stick or per-stick-piece accessor gather — even with every read already local, per-stick sharded `TensorAccessor` addressing alone costs 1.14–1.59× (README), and cross-core it is the 10× case. Keep one side local (walk the input shard and write remote, or the reverse), and move each contiguous run that two owners share as one transfer (`tile_reorder`); this reshard form is not measured in this example, so A/B it against the per-stick path on the op. Re-split only for ≤ 2 sticks of ≥ 8 KB per Tensix core; if it must stay, put the read NoC along the owner direction (1 grid row: 6.6× → 1.3×, BH p150b).
**Code:** `examples/resident_shard_locality/program_descriptor_with_inline_kernels.py` — `_LOCAL_READER` / `_LOCAL_WRITER` vs `_RESPLIT_READER` / `_RESPLIT_WRITER`, `chunk_plan()` / `local_l1_bytes()`, `create_program_descriptor()` (`resplit` unit deal-out; `local_alias` branch: `cb_descriptor_from_sharded_tensor` with tile-sized pages); `_COMPUTE` shared.
**See also:** `noc_placement` (NoC direction and contention), `tile_reorder` (L1-sharded destinations).
