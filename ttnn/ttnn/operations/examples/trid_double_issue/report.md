# trid_double_issue — device report

**Box:** `bh-50-special-adamjanovic-for-reservation-188663` · **Arch:** Blackhole p150b, 11×10 = 110 Tensix cores, 8 DRAM banks, AICLK 1350 MHz, firmware 19.7.0 · Release build
**Metric:** `DEVICE KERNEL DURATION [ns]`, in-process device profiler, 5 warmup launches, then the mean of 10 profiled
launches per cell (§2/§3, the test's default) or 20 (§4–§6, `TDI_TRIALS=20`).
**Op:** identity copy of a `[512, 512]` bfloat16 TILE tensor (256 tiles, 2048 B/tile) in interleaved DRAM.
Reader on NCRISC/NoC0, writer on BRISC/NoC1, no compute kernel.

**CB is identical in every cell of a block row:** `total_size = cb_blocks × block × page_bytes` with
`cb_blocks = 6` everywhere, so L1 is never a confound. Numbers are illustrative of the *effect*, not CI bounds.

**Provenance.** §2/§3 come from one `test_trid_double_issue_device_perf` sweep (5 blocks × 7 methods, 256 tiles,
the test's defaults); §4 from the same test with `TDI_SHAPE=1024,1024 TDI_BLOCKS=8,16,32,64 TDI_AHEAD=1,2,3,4,5`;
§5 with `TDI_DTYPE=bfloat8_b` / `float32` and `TDI_BLOCKS=1,4`; §6 with `TDI_CORES=6 TDI_BLOCKS=1,4,16`. Separate
runs, so the same quantity may differ in the last digit between sections. The regimes (README) are
`test_trid_double_issue_regimes`, 3 runs.

---

## 1. The two baselines, and why both are reported

`full_barrier` has its own strength knob, `ahead`: how many blocks it issues before its single
`noc_async_read_barrier()`, pushing them individually afterwards.

- **`ahead=1`** is the idiomatic read-block / barrier / push loop, and what most readers look like.
- **`ahead>1`** spends the spare CB to keep more reads in flight. **It is the strongest a non-trid
  reader can be**, and quoting a win against `ahead=1` alone overstates the result.

A non-trid reader cannot go further, and the reason is mechanical: the only global completion
signal is a **count** (`NIU_MST_RD_RESP_RECEIVED` vs `noc_reads_num_issued`), and read responses
take **dynamically assigned VCs**, so they can land out of order. A count never proves a *specific
earlier* block arrived, so nothing may be pushed until the barrier has drained everything.
`NIU_MST_REQS_OUTSTANDING_ID(trid)` is the only per-group completion signal — exactly the gap
transaction ids fill.

---

## 2. Main table — 1 core, bf16, `cb_blocks = 6` for every cell

`slots` = CB slots the reader reserves at its peak, out of the **6 allocated in every cell** — equal
slots means equal L1 occupancy, so a `trid ×N` row is iso-L1 against the `ahead=N` row. `vs naive` is
against `ahead=1`; `vs best base` is against the best non-trid cell in that row.

**`ahead=3` is the baseline's optimum from 2 tiles per block up** (at 1 tile per block `ahead=4` ties it, 24.5 vs
24.3 GB/s): with `cb_blocks=6` it splits the CB evenly between the reader's window and the writer's lag, while
`ahead=4` leaves the writer only 2 slots and regresses. A sweep that skips 3 badly understates the baseline.

| block | method | slots | in-flight | ns/op | GB/s | vs naive | vs best base |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | base ahead=1 | 1 | 1 | 101903.2 | 10.3 | 1.00× | 0.42× |
| 1 | base ahead=2 | 2 | 2 | 59503.5 | 17.6 | 1.71× | 0.72× |
| 1 | base ahead=3 | 3 | 3 | 43069.7 | 24.3 | 2.37× | 0.99× |
| 1 | base ahead=4 | 4 | 4 | 42837.8 | 24.5 | 2.38× | 1.00× **←best base** |
| 1 | trid ×2 | 2 | 2 | 54630.5 | 19.2 | 1.87× | 0.78× |
| 1 | trid ×3 | 3 | 3 | 36235.0 | 28.9 | 2.81× | 1.18× |
| 1 | trid ×4 | 4 | 4 | 28094.2 | 37.3 | 3.63× | 1.52× **←best trid** |
| 2 | base ahead=1 | 1 | 2 | 58334.1 | 18.0 | 1.00× | 0.46× |
| 2 | base ahead=2 | 2 | 4 | 34365.7 | 30.5 | 1.70× | 0.78× |
| 2 | base ahead=3 | 3 | 6 | 26706.9 | 39.3 | 2.18× | 1.00× **←best base** |
| 2 | base ahead=4 | 4 | 8 | 29211.4 | 35.9 | 2.00× | 0.91× |
| 2 | trid ×2 | 2 | 4 | 29923.9 | 35.0 | 1.95× | 0.89× |
| 2 | trid ×3 | 3 | 6 | 20229.0 | 51.8 | 2.88× | 1.32× |
| 2 | trid ×4 | 4 | 8 | 16331.0 | 64.2 | 3.57× | 1.64× **←best trid** |
| 4 | base ahead=1 | 1 | 4 | 31985.6 | 32.8 | 1.00× | 0.53× |
| 4 | base ahead=2 | 2 | 8 | 21334.5 | 49.1 | 1.50× | 0.79× |
| 4 | base ahead=3 | 3 | 12 | 16827.1 | 62.3 | 1.90× | 1.00× **←best base** |
| 4 | base ahead=4 | 4 | 16 | 19242.5 | 54.5 | 1.66× | 0.87× |
| 4 | trid ×2 | 2 | 8 | 17036.1 | 61.6 | 1.88× | 0.99× |
| 4 | trid ×3 | 3 | 12 | 12103.5 | 86.6 | 2.64× | 1.39× |
| 4 | trid ×4 | 4 | 16 | 12098.9 | 86.7 | 2.64× | 1.39× **←best trid** |
| 8 | base ahead=1 | 1 | 8 | 20091.9 | 52.2 | 1.00× | 0.61× |
| 8 | base ahead=2 | 2 | 16 | 14236.2 | 73.7 | 1.41× | 0.86× |
| 8 | base ahead=3 | 3 | 24 | 12239.1 | 85.7 | 1.64× | 1.00× **←best base** |
| 8 | base ahead=4 | 4 | 32 | 15195.4 | 69.0 | 1.32× | 0.81× |
| 8 | trid ×2 | 2 | 16 | 10741.0 | 97.6 | 1.87× | 1.14× |
| 8 | trid ×3 | 3 | 24 | 10291.3 | 101.9 | 1.95× | 1.19× **←best trid** |
| 8 | trid ×4 | 4 | 32 | 10519.0 | 99.7 | 1.91× | 1.16× |
| 16 | base ahead=1 | 1 | 16 | 13542.6 | 77.4 | 1.00× | 0.79× |
| 16 | base ahead=2 | 2 | 32 | 11158.3 | 94.0 | 1.21× | 0.95× |
| 16 | base ahead=3 | 3 | 48 | 10633.9 | 98.6 | 1.27× | 1.00× **←best base** |
| 16 | base ahead=4 | 4 | 64 | 13499.9 | 77.7 | 1.00× | 0.79× |
| 16 | trid ×2 | 2 | 32 | 9420.3 | 111.3 | 1.44× | 1.13× **←best trid** |
| 16 | trid ×3 | 3 | 48 | 9837.5 | 106.6 | 1.38× | 1.08× |
| 16 | trid ×4 | 4 | 64 | 10222.2 | 102.6 | 1.32× | 1.04× |

---

## 3. The controlled comparison — `ahead=N` vs `trid ×N`

Same CB size, same number of CB slots used, same reads in flight. **Only the barrier differs.**

| block | N=2 base | N=2 trid | gain | N=3 base | N=3 trid | gain | N=4 base | N=4 trid | gain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.6 | 19.2 | 1.09× | 24.3 | 28.9 | 1.19× | 24.5 | 37.3 | **1.52×** |
| 2 | 30.5 | 35.0 | 1.15× | 39.3 | 51.8 | 1.32× | 35.9 | 64.2 | **1.79×** |
| 4 | 49.1 | 61.6 | 1.25× | 62.3 | 86.6 | 1.39× | 54.5 | 86.7 | **1.59×** |
| 8 | 73.7 | 97.6 | 1.33× | 85.7 | 101.9 | 1.19× | 69.0 | 99.7 | **1.44×** |
| 16 | 94.0 | 111.3 | 1.18× | 98.6 | 106.6 | 1.08× | 77.7 | 102.6 | **1.32×** |

*(GB/s. Best absolute anywhere in the sweep: **111.3 GB/s**, trid ×2 at block 16.)*

**The honest headline is 1.13–1.64×** (each side at its own best config, same allocated CB), or
1.08–1.79× iso-`N`. Not 3.6× — that is only against the naive `ahead=1` loop, and batching alone
recovers most of it. The large iso-`N` gains at N=4 are real but partly the baseline's fault:
`ahead=4` starves the writer, while `trid ×4` holds the same 4 slots without doing so.

**Depth is what pays, not tagging.** At `block=4`, `trid ×2` (61.6) *ties* the tuned baseline
(62.3). A shallow ring over a well-tuned baseline buys nothing; the wins appear at depth 3–4.

**Why the baseline still loses, and why it peaks then degrades.** The baseline can batch reads, but
it must drain to zero at every barrier *and* it pushes its whole batch in a burst afterwards, so
the writer starves through the entire issue-and-drain phase and then gets flooded. Pushing `ahead`
higher trades NoC idle for writer idle, which is why it turns over: at `block=16`, `ahead=3`
reaches 98.6 GB/s but `ahead=4` falls to 77.7 (0.79× of its own best), and at `block=8`, `ahead=4`
(69.0) is already worse than `ahead=2` (73.7). The trid ring has no such turnover in the same range
because it sustains depth *and* hands the writer one block at a time.

**In-flight depth is necessary but not sufficient.** At 16 reads in flight the sweep spans
54.5 → 97.6 GB/s depending on *how* that depth is held. The latency × bandwidth product sets the
ceiling; whether you ever drain to zero decides how close you get.

---

## 4. What trids actually buy: L1, not peak bandwidth

Widening `block` also buys in-flight depth, and it costs L1 (`cb_blocks × block × page_bytes`).
Sweeping block on a 1024-tile bf16 tensor, 1 core, `ahead = 1..5`, with the CB budget that implies:

| L1 for the CB | block | simplest loop (`ahead=1`) | best baseline | best trid | trid vs simplest | trid vs best base |
|---:|---:|---:|---:|---:|---:|---:|
| 96 KB | 8 | 52.8 | 90.3 (ahead=3) | **109.5** (×3) | 2.07× | 1.21× |
| 192 KB | 16 | 79.2 | 112.1 (ahead=3) | **122.8** (×2) | 1.55× | 1.10× |
| 384 KB | 32 | 103.1 | 121.6 (ahead=3) | **126.3** (×2) | 1.22× | 1.04× |
| 768 KB | 64 | 119.7 | 122.6 (ahead=2) | **125.1** (×2) | 1.05× | 1.02× |

*(GB/s, mean of 20 launches. Beyond block=64 the CB no longer fits L1.)*

**Everything converges to ~122–126 GB/s — the single-core ceiling.** At 768 KB the *simplest possible
reader* (one block, one barrier, no ring, no batching, no ids) is within **5%** of the best number
in the whole study (126.3 GB/s). So neither the batching nor the ids raise the ceiling; they only change how
much L1 you must spend to reach it:

- **trid at 96 KB = 109.5 GB/s.** A tuned baseline needs somewhere between 96 KB (90.3) and 192 KB
  (112.1) to match that — call it **~1.5× less L1**. At the next step up, trid at 192 KB (122.8)
  matches the baseline's 384 KB (121.6): **~2× less L1**. So the saving is **~1.5–2×**, and it
  shrinks as the budget grows.

**This is the honest reason to reach for trids, and the honest reason not to.** If L1 is free,
widen the block and write the trivial loop. Trids are for when the block is capped — by a shard
size, by a wide tensor, by co-resident buffers — and you still want the depth.

It also explains why the two code paths in this example are about the same size (17 vs 23 lines).
The complexity is not the ids; it is keeping N blocks in flight in a circular buffer at all, and
both paths pay it. The trid-specific part is four lines.

---

## 5. Mechanism check — it is a *latency*, not bytes (1 core)

Ratios against the best non-trid baseline, across a 3.8× range of transaction sizes (bf16 rows from §2, the
others mean of 20 launches):

| dtype | tile bytes | block | best base (GB/s) | trid ×4 (GB/s) | gain |
|---|---:|---:|---:|---:|---:|
| bfloat8_b | 1088 | 1 | 14.0 (ahead=4) | 20.7 | 1.48× |
| bfloat16 | 2048 | 1 | 24.5 (ahead=4) | 37.3 | 1.52× |
| float32 | 4096 | 1 | 43.7 (ahead=3) | 68.9 | 1.58× |
| bfloat8_b | 1088 | 4 | 34.9 (ahead=3) | 49.2 | 1.41× |
| bfloat16 | 2048 | 4 | 62.3 (ahead=3) | 86.7 | 1.39× |
| float32 | 4096 | 4 | 92.3 (ahead=3) | 113.1 | 1.23× |

**1.48–1.58× at block=1 and 1.23–1.41× at block=4**, across a 3.8× range of tile bytes. Flat enough
within each block that the recovered cost is a fixed round-trip latency, not anything proportional to
payload; the drift at block=4 is float32 reaching the bandwidth knee sooner (92.3 GB/s baseline
already) because each read moves twice the bytes.

---

## 6. Core scaling — compresses, but holds

Best non-trid vs best trid in each cell (6 Tensix cores: mean of 20 launches):

| cores | block | best base (GB/s) | best trid (GB/s) | gain |
|---:|---:|---:|---:|---:|
| 1 | 1 | 24.5 (ahead=4) | 37.3 (×4) | 1.52× |
| 6 | 1 | 134.2 (ahead=4) | 195.8 (×4) | 1.46× |
| 1 | 4 | 62.3 (ahead=3) | 86.7 (×4) | 1.39× |
| 6 | 4 | 255.5 (ahead=3) | 348.9 (×4) | 1.37× |
| 1 | 16 | 98.6 (ahead=3) | 111.3 (×2) | 1.13× |
| 6 | 16 | 282.9 (ahead=2) | 327.2 (×2) | 1.16× |

Each core drains its own NoC, so the effect is per-core and survives to 6 cores at 349 GB/s,
essentially undiminished (1.52× → 1.46× at block=1; 1.39× → 1.37× at block=4) as the aggregate in-flight depth
approaches the knee.

**Not measured: the fully saturated grid.** 6 of 110 cores is far from it.
