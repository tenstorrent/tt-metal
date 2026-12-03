# Tensix rectangular all-reduce - on-chip collective algorithm bake-off

**Problem type:** cross-core communication  ·  **Concept(s):** Tensix-to-Tensix transfer topology and reduction work distribution
**First profiled on:** `bgd-lab-t3003-special-mstaletovic-for-reservation-40918` · Wormhole B0 · 1000 MHz · 2026-07-10 · `5f0ad060667`
**Measured on:** WH B0 n150 (regimes) · BH p150b 11x10 = 110 Tensix cores (`bh-50-special-adamjanovic-for-reservation-188663`, AICLK 1350 MHz: every BH number — regimes, sweeps, flush-before-signal lever, large-payload boundary, L1 ceilings) · WH B0 n150 flush and large-payload regimes (`bgd-lab-22-special-adamjanovic-for-reservation-180289`, min–max of 4 runs)

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem

Every Tensix core in a rectangular group owns the same number of tiles. An all-reduce must add
corresponding tiles across the group and leave the complete sum on every member. The communication
pattern becomes the main design choice when the input and output are already sharded in L1.

## What this isolates - and how

- **Concepts:** on-chip collective topology and how reduction work is distributed across cores.
- **Isolation setup:** Tensix-to-Tensix NoC - bf16 inputs and outputs are height-sharded in L1, no
  DRAM is touched by the kernels, and every method produces the same elementwise tile reduction.
- **Why it is kernel-level:** the unicast/multicast schedule, semaphore protocol, root selection,
  and worker assignment are all controlled by the dataflow and compute kernels.

## The methods being compared

| Variant | What it does | Expected mechanism |
|---|---|---|
| `reduce_root_mcast` | Non-root cores unicast to one root; the root reduces all blocks and multicasts the result. | Cuts communication, but serializes all reduction work on the root. |
| `reduce_scatter_mcast` | All `min(num_tiles, group_size)` workers - the root included - gather and reduce disjoint tile indices, write partials to the root, then the root multicasts the assembled result. The tile split need not divide the group. | Keeps the reduced communication volume while parallelizing the root's compute and reads. |
| `reduce_scatter_push` | Same algorithm and gather layout as `reduce_scatter_mcast`, with the transfer reversed: contributors write their tiles into the owning worker's gather buffer instead of each worker reading from every contributor. | Trades the read round trip for a `group_size * num_workers` semaphore handshake that the pull side does not need at all. |
| `reduce_scatter_mcast_flush` | `reduce_scatter_mcast` with one change: before the semaphore increment that publishes a worker's partials to the root, it waits for the writes to be *flushed* (left this Tensix core) instead of *barriered* (acknowledged by the root). | Saves one write-acknowledgement round trip per published signal; the increment still lands after the data because both travel on the same NoC and VC (see *Signal after a flush, not a barrier*). |
| `reduce_scatter_push_flush` | `reduce_scatter_push` with the same change at both of its publishing points (gather writes → each worker's gather semaphore; partial writes → the root's progress semaphore). | Two fenced signals per all-reduce instead of one, so twice the saving of the pull twin. |
| `tree_reduce_mcast` | Hierarchical reduce over the 2-D core grid. Stage 1: within each grid row the `cols` cores gather to their row's leader, which reduces them to a per-row partial. Stage 2: the `rows` row-leaders gather to the group root, which reduces the partials into the group sum. Stage 3: the root multicasts the sum to the whole group. | Splits the reduction across the two grid axes, so each gather stage has a small fan-in (`cols`, then `rows`) instead of one all-to-root fan-in of `rows*cols`, at the cost of one extra communication round. On a 1-D group (one row or one column) there is only one axis to reduce, so it collapses to the single gather-to-root path. |
| `unicast_all_gather` | Every core unicasts its local block to every other core, then every core reduces the gathered blocks. | Simple but creates quadratic unicast traffic. |

### Measured nulls — kept for the record, NOT in the default sweep

Consistently **~4x off** the best on-chip reducer at every size measured (see *Measured result*),
so they sit outside `--variant recommended` (the default) and are never the comparison baseline.
They are not broken — they are the wrong SHAPE for an on-chip group, which is the point of keeping
them: a ring pays a hop per step where the NoC can reach every core directly, and a
rotating-sender all-gather serializes `G` broadcast rounds where one gather-plus-broadcast would
do. Both are the right answer BETWEEN chips, where the topology really is a ring and there is no
all-to-all fabric — that is why they are worth recognizing, and worth not reaching for on-chip.
Re-confirm with `--variant all`.

| Variant | What it does | Why it loses on-chip |
|---|---|---|
| `mcast_all_gather` | The sender rotates through the group; each round multicasts one core's block to every member. | Replaces each all-to-all unicast round with one multicast. |
| `ring_pull` | Each core reads the partial sum from its previous neighbor, adds locally, and exposes the result for the next pull. | Tests remote reads against remote writes with the same reduce-and-forward ring. |
| `ring_push` | A serpentine ring unicasts a partial sum to its next neighbor; the receiver adds its local block before forwarding. Ready and consumed counters protect each hop. | Linear hop count, with communication and compute synchronized at every hop. |


**`reduce_scatter_mcast` and `tree_reduce_mcast` STACK — they partition different things.**
Reduce-scatter partitions the **output**: which core is responsible for reducing which tiles, so the
reduction work itself is shared instead of landing on one root. The tree partitions the **fan-in**:
how contributions travel to whoever is reducing, turning one `rows*cols` gather into `cols` then
`rows`. Because one splits *who does the work* and the other splits *how the data arrives*, they are
orthogonal and compose: run a reduce-scatter within each grid row, then a tree across rows for each
output slice, and you get both a per-core reduction cost of `O(G / workers)` and a fan-in of
`O(cols + rows)` instead of `O(G)`. The variants below measure them SEPARATELY — the combined form is
not one of them.

The naming matters because these are the two independent axes of any on-chip all-reduce, and an op
usually needs to ask about both. If one core is doing reduction work the rest are not, that is a
reduce-scatter question; if the cost is the gather rendezvous itself, that is a tree question. See
`/perf-measure`'s core-balance check for which one your op is hitting.

Every variant uses the same reducer: contributors are paired with FPU `add_tiles`, accumulated
directly in FP32 DST via `acc_to_dest=true`, and packed once after the full reduction. The live
output batch comes from the JIT-derived `DEST_AUTO_LIMIT`. Odd contributor counts seed DST with one
copied block first.

### Ragged tile splits are the normal case

`reduce_scatter_mcast` hands worker `i` the tile indices `i, i+W, i+2W, ...`, so any `num_tiles` that
is not a multiple of the worker count `W` leaves some workers owning one tile more than the rest.
This is the common situation, not an edge case, and it costs nothing measurable - a ragged
20-tiles-over-8-workers point lands within 3 % of the straight line through its even 16- and 24-tile
neighbours, inside those cells' 2.5–3.9 % trial spread (see [`report_bh_p150b_1d.md`](report_bh_p150b_1d.md)).
Ragged group *widths* behave the same: 16 tiles over an 11- or 10-core line and 6 tiles over a 5-core
line all measure and verify cleanly.

Two properties make that hold, and both transfer to any op distributing a ragged split over a CB:

- **Size the CBs at a uniform quantum, not a per-worker one.** The gather and partial CBs are
  allocated at `max_assigned = ceil(num_tiles / W)` and *every* worker pushes and pops exactly that,
  with gather stride `contributor * max_assigned`, whatever its own share is. A CB's capacity must be
  an exact multiple of its push/pop quantum, so a per-worker quantum would wrap at a different offset
  on every core and contributors would land on each other's slots; a uniform one pins each
  contributor's slot to a fixed address. The pad slots a short worker leaves are neither read nor
  written back, so they cost a little L1 and nothing else.
- **Put every core to work, the root included.** `W = min(num_tiles, group_size)` - the root takes a
  worker share and only then multicasts, writing its own partials to itself over NoC loopback so the
  sender's `wait_min` still counts one increment per worker per iteration. Reserving the root would
  idle `1/G` of the group for the whole gather/reduce phase *and* leave `W` coprime with power-of-two
  tile counts, which is the more ragged split rather than the less.

## L1 pressure - what each topology costs per core

The reducers do not just differ in speed; they differ in how much L1 each core has to give up,
and by a much larger factor. With `T` = tiles/core, `G` = group size, `P` = tile bytes (2048 for
bf16), `W = min(T, G)` workers and `A = ceil(T / W)`:

| Variant | CB | Allocated on | Per-core bytes |
|---|---|---|---|
| `reduce_root_mcast` | `CB_GATHER` | **every core in the group** | `G * T * P` |
| `tree_reduce_mcast` | `CB_GATHER` | every core | `cols * T * P` |
| | `CB_PARTIAL` + `CB_STAGE2` | row leaders only | `+ (1 + rows) * T * P` |
| `reduce_scatter_mcast` | `CB_GATHER` + `CB_PARTIAL` | **worker cores only** | `(G + 1) * A * P` |

`CB_OUTPUT` is zero-copy over the sharded output tensor (`cb_descriptor_from_sharded_tensor`), so it
adds nothing; the input and output shards themselves cost `T * P` each out of the same L1.

**Why the gather buffer is group-wide for the root reducers and worker-local for reduce-scatter** -
this is the whole story, and it is a *direction* difference, not an accounting one:

- The root reducers **push**: a contributor writes its block into the root's gather buffer with
  `get_noc_addr(root_x, root_y, gather_addr + my_index * payload_bytes)`, where `gather_addr` is its
  own local `get_write_ptr()`. That only resolves to the right place because the CB is allocated
  identically on every core in the group, so the local address equals the root's address. The
  symmetric `G * T * P` allocation is the addressing mechanism - non-root cores are not wasting it,
  they are relying on it.
- Reduce-scatter **pulls**: a worker reads each contributor's shard straight out of the input tensor
  (already symmetric by virtue of being sharded) into a buffer nobody else addresses. So that buffer
  is purely local, exists only on the `W` worker cores, and holds only the `1/W` slice of tiles that
  worker owns - `G` copies of `A` tiles instead of `G` copies of all `T`.

For `T >= G` that collapses to `(G+1) * (T/G) * P ~= T * P`: **reduce-scatter's per-core footprint is
essentially independent of group size**, where the root reducers' grows linearly with it. Tree reduce
lands in between - `rows + cols` instead of `rows * cols` - and is cheapest on a square group.

| Config | `reduce_root_mcast` | `tree_reduce_mcast` (leader) | `reduce_scatter_mcast` (worker) |
|---|---:|---:|---:|
| `1x8`, T=8 | 128 KiB | = root on 1-D | **18 KiB** |
| `1x8`, T=16 | 256 KiB | = root on 1-D | **36 KiB** |
| `1x8`, T=32 | 512 KiB | = root on 1-D | **72 KiB** |
| `2x8`, T=6 | 192 KiB | 132 KiB | **34 KiB** |
| `4x4`, T=6 | 192 KiB | 108 KiB | **34 KiB** |

### Measured ceiling

Largest `T` that fits before `Statically allocated circular buffers ... clash with L1 buffers`
(BH p150b 11×10, 1.5 MB L1 per Tensix core, bf16, one group; bracketed by the first size that fails; [`report.md`](report.md)):

| Group | `reduce_root_mcast` | `tree_reduce_mcast` | `reduce_scatter_mcast` |
|---|---|---|---|
| `1x8` (G=8) | 70 (72 fails) | = root on 1-D | **224** (232 fails) |
| `4x4` (G=16) | 36 (40 fails) | 64 (72 fails) | **224** (232 fails) |

So reduce-scatter carries **3.2x** the payload of flat root on an 8-core line and **6.2x** on a
16-core square, and tree reduce **1.8x**. Note what binds at the top end: past roughly 200 tiles/core
reduce-scatter's own CB is no longer the limit - the `2 * T * P` of input and output shards is - which
is why its ceiling stops tracking `G` and flattens out near the same number for both group shapes.

Practical consequence: **L1 headroom, not speed, is usually what rules the root reducers out first.**
If an op needs to keep other buffers resident on the same cores, the gather buffer that scales as
`G * T` is the first thing to go.

## Push or pull the gather?

`reduce_scatter_push` mirrors `reduce_scatter_mcast` with the transfer reversed - contributors write
into the owning worker instead of each worker reading from every contributor. Measured, it is a
second-order choice next to the topology decision above:

- **No L1 difference, and none is required.** The gather buffer's size follows the *work* split, not
  the direction, so both peak at `(G + 1) * A * P` and both top out at 224 tiles/core on `1x8`.
- **Pull does less work.** Both move the same payload bytes, but push adds `group_size * num_workers`
  semaphore increments per group - the handshake pull never needs, because it reads the immutable input
  tensor and no contributor-ready notification exists.
- **Pull is faster wherever it is well behaved** (`1x8`, kernel-iters 1: 2 487 vs 3 023 ns at 8
  tiles/core), but its timing goes erratic from ~24 tiles/core - 32 tiles/core runs **slower than 48**
  (10 656 vs 10 439 ns), with trial spread up to 28 % - where push stays monotone at ~225 ns/tile and
  under 2.5 % spread. That instability, not a push advantage, is what can look like a crossover. Its
  cause is not established here.

Prefer **pull** on groups with 4 or more grid rows; take **push** when predictability matters more than the median. Compare the two only
at `--kernel-iters 1`: push has no consumer back-pressure, so in-kernel repeats let contributors run
ahead of the workers and inflate it for reasons unrelated to steady-state throughput.

The large-payload sweep (BH p150b 11x10, below; kernel-iters 1, isolated groups) shows where pull's
instability starts. It depends on group shape, not only on tiles per core. On **1-D lines of 10 or more
Tensix cores** (`1x11`, `10x1`) pull dips from **16 tiles per Tensix core**: it loses to root reduction
there (0.78–0.88×), and from 16 to 64 tiles its per-trial spread is 5–32 %. On the same lines push's
spread stays at or under 3 %, and it keeps a 1.16–1.40× lead over root. On `1x8` lines the dip comes at 32
tiles per Tensix core (pull 1.02×, push 1.30×). On 2-row groups push is faster from 24 tiles per Tensix
core on `2x8` and from 16 on `2x11` (at 8 tiles the two tie, 4 338 vs 4 227 ns). On groups with 4 or more
rows (`4x4`, `5x5`) pull is the faster form at every payload measured, 8 through 128 tiles per Tensix
core. So use **push on lines and 2-row groups past ~16 tiles per Tensix core, and pull on groups with 4
or more rows**. The cause of pull's spread is still not established; the sweep only shows it is worst
where every worker's reads share one row of links.

## Signal after a flush, not a barrier

Each reduce-scatter worker writes its partial tiles into the root's output shard and then bumps the
root's `progress` semaphore. The push form also does this for its gather: contributor writes, then each
worker's `gathered` semaphore. The barrier twins put `noc_async_write_barrier()` between the two calls.
That waits until every write is **acknowledged**, one full round trip to the destination and back. The
`_flush` twins use `noc_async_writes_flushed()` instead, which waits only until the writes have **left**
this Tensix core, and then issue the increment.

**Why the increment still lands after the data.** The NoC ordering rules
(`docs/source/tt-metalium/tt_metal/apis/kernel_apis/data_movement/ordering.rst`, *Ordering (NOC,
CMD_BUF, VC)*) state: writes on different NoCs have no ordering guarantee; writes on the same NoC but
different VCs have none either; *"if writes are on the same NoC and same VC, they will be ordered based
on program order, regardless whether you use the same CMD_BUF or different ones."* The semaphore
increment is an atomic issued from `AT_CMD_BUF`, and the data goes through `WR_CMD_BUF`. The doc's
"regardless of CMD_BUF" clause covers that difference. Both default to the same static VC:
`noc_async_write` and `Semaphore::up(noc, x, y, n)` (and the `noc_semaphore_inc` it calls) all take
`vc = NOC_UNICAST_WRITE_VC` (VC 1) with `NOC_CMD_VC_STATIC`. So the flush pattern is correct only when
all of the following hold:

1. **Same NoC.** The data and the increment use the same `noc` argument. Here both use the kernel's
   default NoC.
2. **Same VC, statically allocated.** No explicit `vc` override on either call. A **multicast** data
   write rides `NOC_MULTICAST_WRITE_VC` (VC 4), so a multicast write followed by a unicast increment is
   **not** covered.
3. **Same destination Tensix core.** The doc does not state this condition, but it is the only case where "lands
   after" means anything: the increment must target the Tensix core that received the data. Here it
   always does: the partials go to the root and so does its `progress` increment, and the gather pages go to a
   worker and so does that worker's `gathered` increment.
4. **The source buffer can be reused after a flush.** This is what `noc_async_writes_flushed()`
   guarantees ("depart, but will not wait for them to complete"). Popping the partial CB right after it is safe.
5. **Retire the acknowledgements before exit.** A flush is not completion, so the `_flush` kernels call
   `noc_async_write_barrier()` once at kernel end (`retire_writes_at_exit()`). The flush variants pass
   under `--dev` (watcher NoC sanitizer) at 1 and 32 tiles per Tensix core with kernel-iters 10.

**Measured** (BH p150b 11x10, AICLK 1350 MHz, kernel-iters 1, interleaved A/B, median of 5; WH B0 n150 column:
the flush regimes only, kernel-iters 1, median of 11, `bgd-lab-22`, min–max of 4 runs). Barrier twin → flush twin,
ns per all-reduce:

| Group (members) | Tiles per Tensix core | BH p150b pull: barrier → flush | BH p150b push: barrier → flush | WH B0 n150 pull / push |
|---|---:|---|---|---|
| `1x8` (8), 1 group | 1 | 1 623 → 1 549 ns **1.05×** | 1 513 → 1 270 ns **1.19×** | **1.04–1.05×** / **1.07×** |
| | 6 | 2 370 → 2 270 ns **1.04×** | 2 594 → 2 390 ns **1.09×** | not measured / **1.04–1.05×** |
| | 32 | 12 330 → 11 619 ns **1.06×** (pull noisy; 0.93–0.95× in the regime passes) | 8 389 → 8 264 ns **1.02×** | **1.00–1.09×** / **1.01×** (null) |
| `1x11` whole row (11), 1 group | 1 | 1 821 → 1 740 ns **1.05×** | 1 659 → 1 432 ns **1.16×** | does not fit 8×8 |
| | 6 | 2 956 → 2 855 ns **1.04×** | 3 152 → 2 966 ns **1.06×** | does not fit 8×8 |
| | 32 | 11 952 → 11 503 ns **1.04×** (pull noisy) | 11 041 → 10 770 ns **1.03×** | does not fit 8×8 |
| `2x11` two rows (22), 1 group | 1 | 2 536 → 2 332 ns **1.09×** | 2 401 → 2 074 ns **1.16×** | does not fit 8×8 |
| | 6 | 3 642 → 3 463 ns **1.05×** | 3 691 → 3 411 ns **1.08×** | does not fit 8×8 |
| | 32 | 18 007 → 17 635 ns **1.02×** | 12 027 → 11 629 ns **1.03×** | does not fit 8×8 |
| `1x4` (4), 1 group | 1 | 1 386 → 1 261 ns **1.10×** | 1 338 → 1 080 ns **1.24×** | not measured |

The full table, which also covers `10x1` and every shape packed across the whole grid, is in
[`report.md`](report.md). **Reading:** the saving is a nearly constant amount per fenced signal, about
50–200 ns, larger for longer paths (`2x11` is the largest). The pull form has one fenced signal per
all-reduce and saves ~0.05–0.2 µs. The push form has two and saves ~0.15–0.33 µs. Because the saving is a
fixed amount, the ratio depends only on how short the all-reduce is. It helps latency-bound
all-reduces. At 1–6 tiles per Tensix core, isolated groups give pull 1.03–1.10× and push 1.06–1.24×.
Packed across the grid the range is pull 1.02–1.09× and push 1.06–1.18× on the 1-D shapes; the packed
`2x11` cells are noisy (pull 0.96–1.27×, push 0.94–1.19×). Group size (4–22 members) does not change
this. By 32 tiles per Tensix core the lever is a null (0.93–1.06×). The lever has no L1 cost and no
correctness cost under the conditions above. Use it whenever the data write and the signal share a
NoC, VC and destination; expect it to matter only when the all-reduce is a few microseconds.
**The push gain is smaller on WH B0 n150** (`1x8`): push 1.07× at 1 tile and 1.04–1.05× at 6 tiles (BH p150b
1.17–1.18× / 1.09–1.10× in the regime passes); pull at 1 tile is about the same on both (WH B0 1.04–1.05×, BH
p150b 1.04–1.07×), and 32 tiles is a null on both. Gains under the regimes' ~1.12× assert floor log instead of
asserting: every WH helps flush regime, and on BH p150b push at 6 tiles and pull at 1 tile.

## Large payloads - where root reduction catches up

The 1-D sweep in [`report_bh_p150b_1d.md`](report_bh_p150b_1d.md) found reduce-scatter's advantage
over root reduction gone by 32 tiles per Tensix core on `1x8` lines. This sweep extends it to longer
lines, 2-D groups and up to 128 tiles per Tensix core (256 does not fit any reduce-scatter
group, because its input and output shards alone take 1 MiB). It runs on BH p150b 11x10 (110 Tensix
cores, AICLK 1350 MHz), with an interleaved A/B and the median of 5. Baseline `reduce_root_mcast` → lever
`reduce_scatter_mcast` (pull) at kernel-iters 10. ns per all-reduce; *1 group* = isolated, *full grid*
= the shape packed across the 11×10 grid as many times as it fits.

| Group (members) | Tiles per Tensix core | 1 group: root → pull | full grid: root → pull |
|---|---:|---|---|
| `1x8` (8; full grid 10 groups) | 8 / 16 | **1.66× / 1.67×** | **1.63× / 1.59×** |
| | 24 / 32 | **1.32× / 1.13×** | **1.22× / 0.98×** |
| | 48 / 64 | **1.05× / 1.20×** | **0.93× / 1.05×** |
| `1x11` whole row (11; 10 groups) | 8 | 4 260 → 2 500 ns **1.70×** | **1.60×** |
| | 16 / 32 | 7 784 → 6 983 ns **1.11×** / 14 921 → 17 157 ns **0.87×** | **0.87× / 0.79×** |
| `10x1` whole column (10; 11 groups) | 8 | **1.66×** | **1.60×** |
| | 16 / 32 / 48 | **0.98× / 0.86× / 0.88×** | **0.93× / 0.77× / 0.81×** |
| `2x8` (16; 5 groups) | 8 / 16 / 32 | **2.31× / 2.91× / 2.19×** | **1.12× / 1.58× / 1.37×** |
| `4x4` (16; 4 groups) | 8 / 16 / 32 | **2.48× / 3.73×** / 20 022 → 4 799 ns **4.17×** | **1.48× / 1.79× / 1.63×** |
| `2x11` two rows (22; 5 groups) | 8 / 16 / 24 | **2.45× / 1.86× / 1.59×** | **1.11× / 1.24× / 1.22×** |
| `5x5` (25; 4 groups) | 8 / 16 / 24 | **3.06× / 4.40×** / 23 504 → 4 772 ns **4.93×** | **1.75× / 1.86× / 1.71×** |

Past the last column of each row, root reduction **does not fit in L1**. Its gather buffer on every
Tensix core plus the input and output shards need `(G + 2) · T` bf16 tiles: on `1x8` it fits at 70 tiles
per Tensix core (1 400 KiB) and fails at 72 (1 440 KiB), so the limit is about `(G + 2) · T ≤ 700` tiles.
Reduce-scatter runs to 128 tiles per Tensix core on every shape.

At kernel-iters 1 (latency) with the push form added, isolated groups (root → pull | root → push):
`1x8` 32 tiles 1.02× | **1.30×**, 64 tiles **1.56×** | 1.35×; `1x11` 16 tiles 0.88× | **1.24×**, 32 tiles
**1.39×** | 1.37×; `10x1` 16 tiles 0.78× | **1.19×**; `2x8` 32 tiles 1.48× | **2.21×**; `2x11` 16 tiles
1.86× | **2.08×**; `4x4` 32 tiles **3.63×** | 2.86×; `5x5` 16 tiles **3.94×** | 3.30×. The full
tables are in [`report.md`](report.md).

WH B0 n150 (regimes only, `bgd-lab-22`, min–max of 4 runs): `4x4` 32 tiles, 1 group, root → pull at
kernel-iters 10 **4.57–4.67×** (BH p150b 4.05–4.12×); `1x8` 32 tiles, 1 group, root → push at kernel-iters 1 **1.40×**
(BH p150b 1.30×). The rest of this sweep is BH p150b only.

**Reconciling with "gone by 32 tiles per core":**
- **It holds only for the pull form on 1-D lines.** On `1x8` packed 10 groups to the grid, pull
  reaches parity at 32–48 tiles per Tensix core (0.93–0.98×), which reproduces the earlier claim. Isolated, it is 1.13×
  at 32 and 1.05× at 48. On lines of 10–11 Tensix cores packed across the grid, pull is already gone by **16** tiles
  per Tensix core (0.76–0.93×); isolated, `10x1` is at parity at 16 (0.98×) and an isolated `1x11` sits at the
  crossover there (1.11× in this sweep, 1.06–1.07× in the regime passes) and loses from 24 (0.87–0.92×).
- **It does not hold for 2-D groups.** With 2 or more rows, reduce-scatter wins at every payload where
  root reduction fits: 1.59–4.93× isolated and 1.11–1.86× packed across the grid. The gain does not shrink
  with tiles on `4x4` (2.5× → 4.2× from 8 to 32 tiles per Tensix core) or `5x5` (3.1× → 4.9× from 8 to 24).
- **It does not hold for the push form on lines.** Push keeps 1.11–1.40× over root on `1x8`,
  `1x11` and `10x1` through 48 tiles per Tensix core (64 on `1x8`), at kernel-iters 1.
- **Root reduction has no large-payload regime at all on big groups.** Its time is linear in
  members × tiles, about 40 ns per member-tile (`1x8` 64 tiles: 20.9 µs; `5x5` 24 tiles: 23.5 µs),
  and its L1 runs out at `(G + 2) · T ≈ 700` tiles. A 23-member group at ~200 tiles per Tensix core
  needs ~4 600 tiles (9 MiB) per Tensix core, so a root combine measured there must be a streamed or
  chunked one, which is not this variant. Extrapolating this root's linear cost to 23 × 200 member-tiles
  gives ≈ 184 µs. Reduce-scatter on 2-D groups measured 29–41 µs at 128 tiles per Tensix core (`5x5`
  pull and push, `2x11` push, kernel-iters 1), which is ≈ 46–63 µs scaled to 200 tiles, i.e. ≈ 2.9–4.0×.
  That is an extrapolation, not a measurement, but it is consistent in direction and size with a ~3.3× gain
  on a 2-D group (or a push-form line).

## Per-row-vector payload

The per-row-vector all-reduce (`row_sum_all_reduce`: a row WIDTH_SHARDED over K Tensix cores, one value per row on the wire) is its own example now: [`../tensix_all_reduce_row_vector/`](../tensix_all_reduce_row_vector/README.md).

## CLI - measure your own shapes and parameters

```bash
python -m ttnn.operations.examples.tensix_all_reduce [options]
```

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--variant` | `recommended` \| `all` \| any of `{reduce_root_mcast,reduce_scatter_mcast,reduce_scatter_push,reduce_scatter_mcast_flush,reduce_scatter_push_flush,tree_reduce_mcast,unicast_all_gather,mcast_all_gather,ring_pull,ring_push}` | `recommended` | methods to run. `recommended` skips the measured nulls; `all` includes them. |
| `--group-shape` | `ROWS,COLS` | grid-derived sweep | rectangular shape of each group |
| `--num-groups` | int | `1` | equal groups packed row-major into the worker grid |
| `--num-tiles` | int | `6` | bf16 tiles contributed by every core |
| `--trials` | int | `5` | retained profiler trials after warmup |
| `--kernel-iters` | int | `1` | collectives per kernel launch; `1` measures latency, larger values measure steady state |
| `--report` | path | print only | also write the Markdown report |

```bash
# Compare all methods on four independent two-row groups.
python -m ttnn.operations.examples.tensix_all_reduce \
  --group-shape 2,8 --num-groups 4 --num-tiles 6 --kernel-iters 10

# Compare ring reads and writes on sixteen half-row groups.
python -m ttnn.operations.examples.tensix_all_reduce \
  --variant ring_push ring_pull --group-shape 1,4 --num-groups 16

# Tree reduce against the two root-based reducers on a 4x4 group.
python -m ttnn.operations.examples.tensix_all_reduce \
  --variant reduce_root_mcast reduce_scatter_mcast tree_reduce_mcast \
  --group-shape 4,4 --num-groups 4 --num-tiles 6 --kernel-iters 10
```

## Measured result

Illustrative results from the stamped Wormhole B0 box above. Each entry is the median of five
trials with ten in-kernel all-reduces; times are divided by ten. All placements use 64 cores and
six bf16 tiles per core. `Std / median` values at or above 5% are marked noisy.

| Placement | Group | Groups | Method | Median ns/all-reduce | Std / median | vs best |
|---|---:|---:|---|---:|---:|---:|
| whole rows | 1x8 | 8 | ring push | 16908.2 | 1.6% | 1.00x |
| | | | ring pull | 17629.0 | 0.3% | 0.96x |
| | | | unicast all-gather | 22961.9 | 0.9% | 0.74x |
| | | | multicast all-gather | 8938.1 | 0.0% | 1.89x |
| | | | reduce-root + multicast | 6178.9 | 1.4% | 2.74x |
| | | | reduce-scatter + multicast | **3647.3** | 1.1% | **4.64x** |
| whole columns | 8x1 | 8 | ring push | 17315.6 | 1.0% | 1.00x |
| | | | ring pull | 17699.2 | 0.3% | 0.98x |
| | | | unicast all-gather | 23140.9 | 0.8% | 0.75x |
| | | | multicast all-gather | 9283.9 | 0.4% | 1.87x |
| | | | reduce-root + multicast | 6229.5 | 1.4% | 2.78x |
| | | | reduce-scatter + multicast | **3664.3** | 0.7% | **4.73x** |
| half rows | 1x4 | 16 | ring push | 8575.7 | 1.4% | 1.00x |
| | | | ring pull | 7296.4 | 0.6% | 1.18x |
| | | | unicast all-gather | 9384.7 | 0.2% | 0.91x |
| | | | multicast all-gather | 8139.9 | 19.9% (noisy) | 1.05x |
| | | | reduce-root + multicast | **4004.9** | 0.2% | **2.14x** |
| | | | reduce-scatter + multicast | 5505.0 | 16.8% (noisy) | 1.56x |
| two rows | 2x8 | 4 | ring push | 54182.1 | 3.6% | 1.00x |
| | | | ring pull | 47771.6 | 0.5% | 1.13x |
| | | | unicast all-gather | 58044.7 | 0.9% | 0.93x |
| | | | multicast all-gather | 20547.6 | 2.6% | 2.64x |
| | | | reduce-root + multicast | 12324.6 | 3.2% | 4.40x |
| | | | reduce-scatter + multicast | **8364.3** | 9.8% (noisy) | **6.48x** |

**Reading of the result:** reduce-scatter wins the 8- and 16-core placements because each worker owns
complete tile reductions; the gather is neither replicated on every core nor serialized at one
root. For four-core groups its extra worker/root phase is not amortized, and root reduction wins.
Rotating multicast beats both rings on the 8- and 16-core shapes. The 16-core serpentine ring is
especially costly because its reverse row fights NoC0's preferred direction. Push is slightly
faster on 8-core lines, while pull wins on the 4- and 16-core rectangles.

## Measured result - the 2-D reducers depend on the regime

BH p150b 11x10 (`bh-50-special-adamjanovic-for-reservation-188663`, AICLK 1350 MHz), interleaved A/B/C, median
of five trials, ten in-kernel all-reduces ([`report.md`](report.md)). Comparing the three reducers that make sense
on a 2-D grid - `reduce_root_mcast` (flat), `reduce_scatter_mcast` (tile-index workers), and `tree_reduce_mcast`
(grid-axis hierarchy). There is **no single winner**: it flips with **payload** (tiles per core) and
**NoC contention** (how many groups share the worker grid). `Std / median` >= 5% marked noisy.

**Isolated single group (`--num-groups 1`, 16 cores), 6 tiles/core:**

| Group | `reduce_root_mcast` | `reduce_scatter_mcast` | `tree_reduce_mcast` | best |
|---:|---:|---:|---:|---|
| 2x8 | 4529.5 | **2299.2** | 3377.3 | reduce-scatter, 1.97x vs root |
| 8x2 | 4564.1 | **2371.6** | 3399.6 | reduce-scatter, 1.92x |
| 4x4 | 4571.2 | **2229.3** | 2874.0 | reduce-scatter, 2.05x |

**Same isolated group, 1 tile/core (latency floor):**

| Group | `reduce_root_mcast` | `reduce_scatter_mcast` | `tree_reduce_mcast` | best |
|---:|---:|---:|---:|---|
| 2x8 | 1489.2 | 1960.8 | **1393.4** | tree reduce, 1.07x vs root |
| 8x2 | 1529.9 | 1947.8 | **1358.9** | tree reduce, 1.13x |
| 4x4 | 1544.3 | 1967.2 | **1261.2** | tree reduce, 1.22x |

**Grid-filling (groups packed across the 11x10 grid -> NoC contention), 6 tiles/core:**

| Group | Groups | Cores | `reduce_root_mcast` | `reduce_scatter_mcast` | `tree_reduce_mcast` | best |
|---:|---:|---:|---:|---:|---:|---|
| 2x8 | 5 | 80 | 5221.0 | 5297.1 | **3642.4** | tree reduce, 1.43x vs root |
| 8x2 | 5 | 80 | 5176.5 *(noisy)* | 6201.0 *(noisy)* | **3795.3** | tree reduce, 1.36x |
| 4x4 | 4 | 64 | 4787.3 | 3761.2 *(noisy)* | **3439.4** | tree reduce, 1.39x |

**Reading of the result - pick the reducer by regime:**
- **`reduce_scatter_mcast` wins an isolated group that has real payload** (16 cores, 6 tiles: ~2x
  over root) because it parallelizes the reduction across tile indices. But it needs tiles to
  parallelize - useless at 1 tile (`min(num_tiles, group_size)` = 1 worker, plus a wasted
  worker->root handoff, so it is the *worst* there) - and it is **contention-sensitive**: from 1
  group to 5 (`2x8`) it goes 2299.2 -> 5297.1 ns and its noise rises from ~1% to 4-12% across the packed shapes.
- **`tree_reduce_mcast` is the robust default.** Its per-axis traffic is localized (each gather's
  fan-in is only `cols`, then `rows`, never the whole `rows*cols`), so it is the **steadiest** in
  every regime (<1% noise) and barely moves under contention (3377 -> 3642 ns from 1 -> 5 groups). It
  wins under **grid-filling contention** (1.36-1.43x over root, and clear of the now-inflated
  reduce-scatter) and at the **1-tile latency floor**, and it is never worst. The cost is one extra
  communication round, which is why it does *not* beat tile-index reduce-scatter in an isolated,
  well-fed group.
- **`reduce_root_mcast` is the simple fallback** - one root serializes the whole `rows*cols` gather,
  so it is never fastest but also never blows up; moderate, and steady except on a packed `8x2` grid (17% noise).

So: reach for **tree reduce** when the grid is busy (many concurrent groups) or the payload is
tiny; reach for **tile-index reduce-scatter** for an isolated group with several tiles per core. On a 1-D
group (single row or column) tree reduce has only one axis to reduce and collapses to the root
path.

## Run the predefined sweep

```bash
AR_KERNEL_ITERS=10 AR_TRIALS=5 \
AR_REPORT=ttnn/ttnn/operations/examples/tensix_all_reduce/report.md \
scripts/run_safe_pytest.sh --run-all \
tests/ttnn/unit_tests/operations/examples/test_tensix_all_reduce.py::test_tensix_all_reduce_device_perf
```

Correctness is the only pass/fail condition. Performance is recorded as evidence and is never
asserted.

## Code

The complete host descriptor and inline dataflow/compute kernels are in
`program_descriptor_with_inline_kernels.py`; `__main__.py` provides the CLI.

## When it helps / when it does not
**Rule:** `reduce_scatter_mcast` beats `reduce_root_mcast` when the group has ≥ 8 Tensix cores **and** each
Tensix core contributes ≥ ~4 tiles (enough serial tile-adds on the root to split across workers); groups of
4–5 Tensix cores and 1-tile payloads lose on both boards. Payload crossover on a `1x8` line: between 1 and
6 tiles per core on WH B0 n150 (no points in between), 2–4 tiles per core on BH p150b (1-D payload sweep).
BH p150b gains less where it helps (1.43× vs 1.68×) and loses more where it does not.
**Upper boundary (BH p150b):** the gain fades with tiles per Tensix core **only for the pull form on
1-D lines**. On `1x8` it reaches parity at 32–48 tiles per Tensix core when packed across the grid
(0.93–0.98×), and on lines of 10–11 Tensix cores packed across the grid it loses from 16 tiles per Tensix
core (0.76–0.93×); an isolated `1x11` sits at the crossover at 16 tiles (1.06–1.12×) and loses from 24. There,
switch to `reduce_scatter_push` (1.11–1.40× over root through 48 tiles per Tensix core, kernel-iters 1).
Groups with 2 or more rows keep 1.59–4.93× isolated, and 1.11–1.86× packed across the grid, up to root
reduction's L1 limit `(G + 2) · T ≈ 700` tiles. See *Large payloads - where root reduction catches up*.

Baseline `reduce_root_mcast` → lever `reduce_scatter_mcast`; bf16; "6 tiles" = tiles per Tensix core;
parentheses = min–max over the retained trials (BH p150b regimes: over three passes).

| Regime (group × groups, tiles per Tensix core) | WH B0 n150 · 8×8 = 64 Tensix cores | BH p150b · 11×10 = 110 Tensix cores | BH p150b · `1x8` × 8 payload sweep ([`report_bh_p150b_1d.md`](report_bh_p150b_1d.md)) |
|---|---|---|---|
| **Helps:** 8-Tensix-core line `1x8` × 8, 6 tiles | 6 145 (6 133–6 153) → 3 646 (3 600–3 708) ns **1.68×** | 2 572 (2 569–2 589) → 1 802 (1 783–1 831) ns **1.43×** | 4 tiles: 1 921 → 1 542 ns **1.25×**; 8 tiles: 3 190 → 1 963 ns **1.62×** (best ratio measured) |
| **Helps:** 8-Tensix-core line `1x8` × 8, 16 tiles | not measured | not measured | 5 689 → 3 610 ns **1.58×** |
| **Does not help:** `1x8` × 8, 1 tile (one worker) | 1 614 (1 603–1 623) → 1 994 (1 990–2 000) ns **0.81×** | 985 (983–989) → 1 315 (1 311–1 320) ns **0.75×** | 985 → 1 315 ns **0.75×**; 2 tiles **0.94×** |
| **Does not help:** `1x8` × 8, 32 tiles (bandwidth-bound) | not measured | not measured | 10 733 vs 10 840 ns **0.99×** (root and reduce-scatter converge) |
| **Does not help:** 4-Tensix-core line `1x4` × 16, 6 tiles | 3 976 (3 950–4 254) → 4 663–5 120 (4 349–5 557) ns **0.78–0.85×** (lever noisy) | 1 809 (1 803–1 824) → 2 510 (2 206–3 290) ns **0.71–0.76×** (lever noisy) | not measured |
| **Helps:** full grid, whole rows, 6 tiles | `1x8` × 8: 6 179 → 3 647 ns **1.69×** | `1x11` × 10: 3 646 → 2 957 ns **1.23×** | not measured |
| **Helps:** full grid, whole columns, 6 tiles | `8x1` × 8: 6 230 → 3 664 ns **1.70×** | `10x1` × 11: 3 175 → 2 631 ns **1.21×** | not measured |
| **Does not help:** full grid, half rows, 6 tiles | `1x4` × 16: 4 005 → 5 505 ns **0.73×** (lever noisy) | `1x5` × 20: 2 699 → 2 854 ns **0.95×** | not measured |
| **Helps (vs root):** full grid, two rows, 6 tiles | `2x8` × 4: 12 325 → 8 364 ns **1.47×** (lever noisy) | `2x11` × 5: 10 562 → 6 044 ns **1.75×** (both noisy); `tree_reduce_mcast` 5 173 ns is fastest | not measured |
| **Boundary** | group: 4 → 8 Tensix cores; payload: 1 → 6 tiles | group: 5 → 8 Tensix cores (`1x5` 0.95×); payload: 1 → 6 tiles | payload: 2–4 tiles; gone by 32 tiles (pull form on lines only: 10–11-Tensix-core lines from 16 tiles packed, 2-D groups never, push form never — large-payload sweep) |

**Why the boards differ:**
- The root's serial reduction shrinks more on BH p150b than reduce-scatter's fixed worker-to-root handoff
  and second synchronization round: at `1x8`, 6 tiles, `reduce_root_mcast` is 2.4× faster than on WH B0
  n150 (2 572 vs 6 145 ns; AICLK 1350 vs 1000 MHz, 64-byte vs 32-byte NoC flit) but `reduce_scatter_mcast`
  only 2.0× (1 802 vs 3 646 ns). Less serial work left to split → smaller gain, and bigger relative loss
  where there is nothing to split (`1x4`: 0.71–0.76× vs 0.78–0.85×).
- Longer lines on the full BH p150b grid (`1x11`, `10x1`) still win, but only 1.21–1.23× (at
  kernel-iters 1, i.e. latency, vs 10 on WH B0).

Reduce-scatter pays for an extra worker-to-root handoff and a second synchronization round, and only earns
that back when the root's serial reduction (`group_size - 1` blocks × tiles per Tensix core) is long enough
to split across `min(tiles per core, group_size)` workers: at 8 Tensix cores and 6 tiles the root does
7 × 6 tile-adds serially and reduce-scatter wins (1.68× WH B0, 1.43× BH p150b); at 4 Tensix cores (3 × 6)
or at 1 tile per core (one worker, so no parallelism to gain) the handoff is pure overhead and root
reduction is 1.2–1.3× faster on WH B0, 1.3–1.4× on BH p150b. The 4-core reduce-scatter times are noisy on
both boards (spread up to ~25% on WH B0, ~30% on BH p150b); the root times are stable. Root reduction wins
4-core groups on both boards; on a busy 2-D grid prefer `tree_reduce_mcast` (see *Measured result - the
2-D reducers depend on the regime* above, and the BH p150b `2x11` row).

*How measured:*
- WH B0 n150: `test_tensix_all_reduce_regimes` (kernel-iters 10, interleaved A/B, median of 11 retained
  trials; three runs, ranges in [`report.md`](report.md)). Full-grid rows from the original
  `test_tensix_all_reduce_device_perf` sweep (`bgd-lab-t3003`, kernel-iters 10, N=5).
- BH p150b 11x10 (`bh-50-special-adamjanovic-for-reservation-188663`): the same regimes test (kernel-iters 10,
  11 trials, three passes; ranges in [`report.md`](report.md)) for the first five rows; full-grid rows from
  `test_tensix_all_reduce_device_perf` (kernel-iters 1, N=5); the 1-D payload column from a probe on the
  same box (kernel-iters 10, N=5 interleaved, [`report_bh_p150b_1d.md`](report_bh_p150b_1d.md)); 2-D groups with
  `tree_reduce_mcast` (isolated and grid-filling) — see *Measured result - the 2-D reducers depend on the
  regime* above.

Reproduce. Each regime asserts against a bound derived from the speedup measured on the running
architecture (`perf_test_utils.regime_bound`, with one confirmation re-measure). The first three were
measured on WH B0 n150 and BH p150b; the large-payload and flush regimes on BH p150b and, later,
on WH B0 n150 too (`helps_4x4_x1group_32tiles`, `helps_1x8_x1group_32tiles_push`, and the five `1x8` flush
regimes; the WH flush gains are small enough that those helps regimes log, not assert). The whole-row pull regime
(`does_not_help_wholerow_x1group_16tiles_pull`) is `measure` on BH p150b: its old `<= 1.0` bound came from a 13-wide
line, and on the 11-wide line pull sits at the crossover (1.06–1.07× over three passes), so it logs. A regime whose group shape × group count does not fit the
grid (`1x8` × 8 and `1x4` × 16 need 8×8, the whole-row ones a line of ≥ 10 Tensix cores) is skipped:
```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_tensix_all_reduce.py -k regimes
# the opt-in sweeps behind the large-payload and flush tables (~100 programs; skipped unless AR_SWEEPS=1 or
# EXAMPLES_SWEEPS=1; AR_SWEEP_REPORT=<path> appends the tables)
AR_SWEEPS=1 scripts/run_safe_pytest.sh --run-all \
  tests/ttnn/unit_tests/operations/examples/test_tensix_all_reduce.py::test_tensix_all_reduce_flush_sweep
AR_SWEEPS=1 scripts/run_safe_pytest.sh --run-all \
  tests/ttnn/unit_tests/operations/examples/test_tensix_all_reduce.py::test_tensix_all_reduce_boundary_sweep
# latency form with the push lever: AR_BOUNDARY_KERNEL_ITERS=1 AR_BOUNDARY_GROUPINGS=isolated
#   AR_BOUNDARY_LEVERS=reduce_scatter_mcast,reduce_scatter_push AR_BOUNDARY_TILES=8,16,24,32,48,64,128
```
