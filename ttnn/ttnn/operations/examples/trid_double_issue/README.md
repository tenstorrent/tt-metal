# trid_double_issue — keeping DRAM reads in flight ACROSS the barrier (transaction ids)

**Problem type:** data movement below the ceiling: latency  ·  **Concept(s):** barrier **granularity** on a DRAM read stream — a drain-everything `noc_async_read_barrier()` vs. a per-transaction-id wait · how that trades off against block size
**Measured on:** BH p150b 11x10 = 110 Tensix cores (`bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz, [`report.md`](report.md)) · WH B0 n150 (`bgd-lab-22-special-adamjanovic-for-reservation-180289`, [`report_wh_n150.md`](report_wh_n150.md))

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
You already know not to read one page at a time: you issue a **block** of async reads and take
**one** barrier for the whole block. That is the right shape, and it is what almost every reader
looks like. But read what `noc_async_read_barrier()` actually promises — it waits for **every
outstanding read on this NoC**. The instant it returns, *nothing is in flight*. The next block is
not issued until after that wait, so the NoC goes completely idle once per block and you pay a
full DRAM round trip with an empty pipe underneath it.

Batching amortized that round trip over `block` reads. It never removed it. Reads and waits still
strictly alternate, and the bigger you make `block` the more L1 you burn to hide a cost you could
simply stop paying.

## What this isolates — and how
- **Concept:** *which barrier retires a block* — a drain-everything wait
  (`noc_async_read_barrier()`) versus a wait scoped to one transaction id
  (`noc_async_read_barrier_with_trid()`), which leaves the next blocks' reads on the wire while
  you wait for this one.
- **Isolation setup:** DRAM-read efficiency, so compute is held at nothing. The op is an identity
  copy with **no compute kernel at all**: reader (NCRISC, NoC0) fills a circular buffer, writer
  (BRISC, NoC1) drains it straight back to DRAM. The tensor is interleaved in DRAM.
- **What is held constant:** the writer is **byte-identical** in every cell, `cb_blocks` (CB
  depth) is **fixed across the whole table**, and the page order, core count and dtype never
  change. So neither the drain side nor L1 depth can explain the delta.
- **The issue call is the same in both variants.** Both call plain `noc_async_read`. A transaction
  id lives in the read command buffer's `NOC_PACKET_TAG` register; setting the trid writes that
  register and nothing else, while an ordinary `noc_async_read` writes the address, length and
  control registers and never touches the tag. So a tag set once rides along on every subsequent
  read. **Only the barrier differs** — which is also why this works on ordinary **interleaved**
  DRAM, where consecutive pages live in different banks.
- **The tag/wait pair comes from the shared kernel helper library**
  (`dataflow_kernel_lib::set_read_trid` / `::async_read_barrier_with_trid`), not raw NoC calls.
  Same two primitives on this RISC-V's default NoC, plus the watcher's transaction-id sanitizer
  under `--dev`.
- **Why it's kernel-level:** barrier placement and transaction-id bookkeeping are lines of kernel
  code the author writes; nothing about the tensor, the dtype or the work split changes.

## The methods being compared
| Variant | What it does | Why it should differ |
|---|---|---|
| `full_barrier`, `ahead=1` *(naive baseline)* | issue `block` reads → `noc_async_read_barrier()` → push | the barrier drains **every** outstanding read, so the next block starts from zero in flight — one exposed DRAM round trip per block |
| `full_barrier`, `ahead=N` *(strong baseline)* | issue `N` blocks → **one** barrier → push them individually | spends the spare CB to keep `N × block` reads in flight. **This is the strongest a non-trid reader can be**, and it is the baseline the headline is quoted against |
| `trid_double_issue`, depth `T` | tag block *k* with id *k mod T*; once `T` blocks are outstanding, retire the **oldest** with a per-id barrier | reads stay on the wire *across* the wait, and the writer still gets one block at a time |

**Why the strong baseline can go no further.** The only global completion signal is a **count**
(`NIU_MST_RD_RESP_RECEIVED` vs `noc_reads_num_issued`), and read responses take **dynamically
assigned VCs** so they can land out of order. A count never proves a *specific earlier* block
arrived, so nothing may be pushed until the barrier has drained everything.
`NIU_MST_REQS_OUTSTANDING_ID(trid)` is the only per-group completion signal — precisely the gap
transaction ids fill.

**The ring needs no counters.** Block *k* and block *k−T* carry the same id, so the id you are
about to tag with is exactly the one whose slot must be freed — one barrier both retires the old
block and makes the id reusable, and every quantity falls out of the loop index. No issue/wait
cursors, no in-flight counter:

```
trid       = (k % T) + 1
if k >= T  -> barrier_with_trid(trid); push the block it retires
in_flight  = min(k, T - 1)                  // slots the CB pointer lags by
drain      = the last min(full_blocks, T) ids, in issue order
finally    -> set_read_trid(noc, 0)         // restore untagged
```

(This is the formulation the helper library's own docstring gives, and what the fastest in-tree
gathers use.)

**The trap is the landing slot.** A circular buffer's write pointer only advances on
`cb_push_back`, so while `in_flight` blocks are issued-but-not-yet-pushed the CB pointer *lags*
them. The landing address for a new block is therefore `get_write_ptr() + in_flight` slots,
wrapped by hand at the end of the CB region — and you must
`cb_reserve_back((in_flight + 1) * block)` so that slot is genuinely free rather than one the
writer still owns. Get it wrong and you silently overwrite a block that is still in flight, which
is why the correctness test demands a **bitwise-exact** copy on every cell (both variants).

## CLI — measure your own shapes/params
```bash
python -m ttnn.operations.examples.trid_double_issue [options]
```

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--shape` | `H,W` | `512,512` | tile-aligned tensor (256 tiles) |
| `--cores` | int | `1` | cores running the copy (each independent) |
| `--blocks` | int list | `1,2,4,8,16` | pages-per-barrier sweep |
| `--trids` | int list | `2,3,4` | pipeline depth sweep (blocks in flight) |
| `--ahead` | int list | `1,2,3,4` | baseline strength: blocks issued per barrier (1 = naive loop, >1 = strongest non-trid reader) |
| `--cb-blocks` | int | `6` | CB depth in blocks; held FIXED across the table so it is not a confound (must be ≥ max trid depth) |
| `--dtype` | `bfloat8_b\|bfloat16\|float32` | `bfloat16` | tile format = transfer size (~1088 / 2048 / 4096 B) |
| `--iters` | int | `1` | in-kernel repeat of the page range (1 = latency, large = steady-state) |
| `--trials` | int | `10` | profiled launches per case (averaged) |

```bash
# the headline table
python -m ttnn.operations.examples.trid_double_issue

# is the saving a latency or bandwidth? sweep the transaction size
python -m ttnn.operations.examples.trid_double_issue --dtype float32 --blocks 1,4 --trids 2,4

# does it still pay with more cores?
python -m ttnn.operations.examples.trid_double_issue --cores 6 --blocks 1,4,16 --trids 2,4
```

## Measured result
*Illustrative — BH p150b 11x10 = 110 Tensix cores (see [`report.md`](report.md)); re-run the CLI for your box.*

**CB allocation is identical in every cell of a block row** (`cb_blocks × block × page_bytes`,
`cb_blocks=6`). `slots` is what the reader actually reserves at its peak, so a `trid ×N` row is
**iso-L1** against the `ahead=N` row.

**Tune the baseline first — `ahead=3` is its optimum here** (at 1 tile per block `ahead=4` ties it). With
`cb_blocks=6` that splits the CB evenly between the reader's window and the writer's lag; `ahead=4` leaves the
writer 2 slots and regresses. A sweep that skips 3 badly understates the baseline (mine did, at first).

```
cores=1  [512,512] bf16 (256 tiles)  cb_blocks=6 allocated in every cell        GB/s
  block   base a=1   base a=2   base a=3   base a=4 |  trid x2   trid x3   trid x4
      1       10.3       17.6       24.3      *24.5 |     19.2      28.9     *37.3
      2       18.0       30.5      *39.3       35.9 |     35.0      51.8     *64.2
      4       32.8       49.1      *62.3       54.5 |     61.6      86.6     *86.7
      8       52.2       73.7      *85.7       69.0 |     97.6    *101.9      99.7
     16       77.4       94.0      *98.6       77.7 |    *111.3    106.6     102.6
                                    (* = best in its family)
```

| | best base | best trid | gain |
|---|---:|---:|---:|
| block 1 | 24.5 | 37.3 | **1.52×** |
| block 2 | 39.3 | 64.2 | **1.64×** |
| block 4 | 62.3 | 86.7 | **1.39×** |
| block 8 | 85.7 | 101.9 | **1.19×** |
| block 16 | 98.6 | 111.3 | **1.13×** |

**The honest headline is 1.13–1.64×** over a properly tuned non-trid reader at the same allocated
CB. Against the *naive* one-block-per-barrier loop it reads up to 3.6×, but batching alone recovers
most of that — so the naive number is not the one to quote.

**Depth is what pays, not tagging.** At `block=4`, `trid ×2` (61.6) *ties* the tuned
baseline (62.3). A shallow ring over a well-tuned baseline buys nothing; the wins are at depth 3–4.

**What it actually buys is L1, not peak bandwidth.** Widening `block` buys the same depth and costs
L1. Sweep it (1024 tiles) and everything converges to the ~122–126 GB/s single-core ceiling — at a 768 KB CB the
*simplest possible reader* (one block, one barrier, no ring, no ids) is within **5%** of the best
number in the study:

| L1 for the CB | simplest loop | best baseline | best trid | trid vs best base |
|---:|---:|---:|---:|---:|
| 96 KB | 52.8 | 90.3 | **109.5** | 1.21× |
| 192 KB | 79.2 | 112.1 | **122.8** | 1.10× |
| 384 KB | 103.1 | 121.6 | **126.3** | 1.04× |
| 768 KB | 119.7 | 122.6 | **125.1** | 1.02× |

trid at 96 KB (109.5) needs a baseline somewhere between 96 and 192 KB to match; trid at 192 KB
(122.8) matches the baseline's 384 KB (121.6). So the saving is **~1.5–2× less L1**, shrinking as the
budget grows.

**It is a latency, not bytes** — 1.48–1.58× at block=1 across bfp8 → fp32, a 3.8× byte range — and
**per core**, holding essentially undiminished to 6 cores at 349 GB/s (1.52× → 1.46× at block=1).

**Where it does not apply:** if L1 is free, widen the block and write the trivial loop — it reaches
the ceiling on its own. If you have not yet tuned `ahead`, do that first; it is the bigger and
simpler win. Trids are for a block capped by a shard size, a wide tensor or co-resident buffers,
where you still want the depth. The fully DRAM-saturated grid was not measured here.

**This is also why the two code paths here are the same size** (17 vs 23 lines): the complexity is
not the ids, it is keeping N blocks in flight in a circular buffer at all, and both pay it. The
trid-specific part is four lines — so once you are already batching, adding ids is nearly free.

## When it helps / when it does not
**Rule:** once the baseline's blocks per barrier are tuned (`ahead=3` at `cb_blocks=6`), a transaction-id ring of
depth 3–4 adds **~1.5–1.6× at 1–2 tiles per block and ~1.1× at 16 tiles per block** on one Tensix core, and
nothing once L1 lets you widen the block (BH numbers). Measured on BH p150b 11x10 and WH B0 n150 (same
direction on both; on WH B0 n150 about half the gain: 1.29× at 1 tile, 1.19× at 2 tiles, 1.09× at 4 tiles per
block). bf16 identity copy of an interleaved-DRAM (`TensorMemoryLayout::INTERLEAVED`) `[512, 512]` tensor (256 tiles,
2048 B per tile = per NoC read), 1 Tensix core unless stated; baseline = the best `full_barrier` reader, lever = the
best `trid_double_issue` depth. Cells are GB/s (same bytes in every cell, so the GB/s ratio is the device-time ratio).

| Regime (same definition on every board) | WH B0 n150 · 8×8 = 64 Tensix cores | BH p150b · 11×10 = 110 Tensix cores |
|---|---|---|
| **Helps:** 2 tiles per block, CB fixed at `cb_blocks=6` (`ahead=3` vs best trid) | 37 434 → 31 419 ns, 28.0 → 33.4 GB/s **1.19×** (trid ×4) | 26 673 → 16 284 ns, 39.3 → 64.4 GB/s **1.64×** (trid ×4) |
| **Helps:** 1 tile per block | 56 554 → 43 772 ns, 18.5 → 24.0 GB/s **1.29×** (trid ×4) | 43 051 → 28 109 ns, 24.4 → 37.3 GB/s **1.53×** (trid ×4) |
| **Helps:** 4 tiles per block | 28 636 → 26 236 ns, 36.6 → 40.0 GB/s **1.09×** (trid ×3) | 16 767 → 12 109 ns, 62.5 → 86.6 GB/s **1.38×** (trid ×3) |
| **Gain shrinks:** 8 tiles per block | 24 989 → 23 760 ns, 42.0 → 44.1 GB/s **1.05×** (trid ×2) | 12 239 → 10 291 ns, 85.7 → 101.9 GB/s **1.19×** (trid ×3) |
| **Gain shrinks:** 16 tiles per block | 24 181 → 23 472 ns, 43.4 → 44.7 GB/s **1.03×** (trid ×2; best base here is `ahead=2`; vs `ahead=3` 1.06×) | 10 639 → 9 427 ns, 98.6 → 111.2 GB/s **1.13×** (trid ×2) |
| **Depends on the board:** shallow ring vs tuned baseline, 4 tiles per block (`ahead=3` vs `trid ×2`) | **Helps:** 28 636 → 26 311 ns, 36.6 → 39.9 GB/s **1.09×** (trid ×2 ties ×3 and ×4 at this block) | **Does not help:** 16 827 → 17 036 ns, 62.3 → 61.6 GB/s **0.99×** |
| **Helps:** L1-capped CB, 96 KB (1024-tile tensor) | not measured | 90.3 → 109.5 GB/s **1.21×** |
| **Does not help:** L1 free to widen the block, 768 KB CB | not measured | 122.6 → 125.1 GB/s **1.02×** (trivial one-block loop 119.7, within 5%) |
| Per Tensix core: 6 Tensix cores, 1 tile per block | 11 169 → 8 618 ns, 93.9 → 121.7 GB/s **1.30×** (`ahead=3` vs trid ×4) | 7 985 → 5 355 ns, 131.3 → 195.8 GB/s **1.49×** (`ahead=3` vs trid ×4; vs the best base `ahead=4` 1.46×) |
| **Boundary** | gain ≤ 1.1× from 4 tiles per block; 6 Tensix cores, 16 tiles per block: trid loses 0.91–0.95× to the best base (`ahead=1`) | gain ≤ 1.2× from 8 tiles per block; ~1.0× once the CB reaches ~768 KB |

**Why the boards differ:** WH B0 n150 goes the same direction with about half BH p150b's gain at small blocks
(1 tile per block: 1.29× vs 1.53×; 2 tiles: 1.19× vs 1.64×), and 1.30× on 6 Tensix cores at 1 tile per block
(BH p150b 1.49×). From 4 tiles per block every ring depth ties on WH B0 n150 (trid ×2 = ×3 = ×4 ≈ 1.09×), so the
gain there is ≤ 1.1×. As on BH, WH B0 n150's best baseline is `ahead=3` (`ahead=4` slower) from 1 to 8 tiles per
block; the best trid reader reaches 24.0–44.7 GB/s on one Tensix core of WH B0 n150. The L1-capped (96 KB) and
768 KB CB rows were not measured on WH B0 n150. The single-Tensix-core copy uses 1–6 Tensix cores, so the BH grid
size does not enter.

- **Helps** when the block cannot be widened (a shard size, a wide tensor or co-resident buffers cap L1): a ring
  of depth 3–4 keeps reads on the wire across each wait, and reaches a given GB/s with ~1.5–2× less L1 (trid at
  192 KB, 122.8 GB/s, matches the baseline at 384 KB, 121.6). It is a latency effect (1.48–1.58× at block=1 from
  bfp8 to fp32) and per Tensix core (1.46× at block=1 on 6 Tensix cores; 349 GB/s at block=4).
- **Does not help** once L1 is free: every reader converges on the ~122–126 GB/s single-Tensix-core ceiling, so
  widen the block and write the trivial loop. Tune `ahead` before adding ids — batching blocks per barrier is the
  bigger win (block=8: `ahead=1` 52.2 → `ahead=3` 85.7 GB/s on BH p150b) — and a depth-2 ring only ties a tuned
  baseline on BH. The DRAM-saturated full grid was not measured on any board.

*How measured:* `DEVICE KERNEL DURATION [ns]` → GB/s, `test_trid_double_issue_device_perf`; regimes (1 Tensix core, `ahead=3` vs
trid, 5 alternated trials per variant) asserted by `test_trid_double_issue_regimes` against the number measured on each architecture.
- **BH p150b 11x10 = 110 Tensix cores:** `bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz. Rows for 1, 2,
  4 and 16 tiles per block: `test_trid_double_issue_regimes`, 3 runs (ns = median of the per-run medians, speedups
  1.53×, 1.64×, 1.38×, 1.13× in every run within ±0.005). 8 tiles per block, the shallow-ring row and the headline
  table: `test_trid_double_issue_device_perf` (mean of 10 profiled launches per cell, `cb_blocks=6`). 96 KB / 768 KB
  CB and 6 Tensix cores: the same test with `TDI_SHAPE` / `TDI_BLOCKS` / `TDI_AHEAD` / `TDI_CORES` (mean of 20
  launches; [`report.md`](report.md) §4 and §6).
- **WH B0 n150:** `bgd-lab-22-special-adamjanovic-for-reservation-180289`,
  5 warmup + 10 averaged launches per cell, `cb_blocks=6` ([`report_wh_n150.md`](report_wh_n150.md): 1 Tensix core,
  and 6 Tensix cores with `--blocks 1,4,16 --trids 2,4`); the 1, 2, 4 and 16 tiles per block ratios match 3 runs of
  `test_trid_double_issue_regimes`.

Reproduce: `scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_trid_double_issue.py::test_trid_double_issue_device_perf`
· regimes: `scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_trid_double_issue.py::test_trid_double_issue_regimes`

## Run the predefined sweep
```bash
scripts/run_safe_pytest.sh --run-all \
    tests/ttnn/unit_tests/operations/examples/test_trid_double_issue.py::test_trid_double_issue_correctness
scripts/run_safe_pytest.sh --run-all \
    tests/ttnn/unit_tests/operations/examples/test_trid_double_issue.py::test_trid_double_issue_device_perf
```

## Code
- [`kernels/trid_reader.cpp`](kernels/trid_reader.cpp) — the kernel under study; both barrier
  disciplines live here behind `if constexpr (num_trids == 0)`, so the surrounding scaffolding is
  provably identical, and everything the two share — ring addressing, issuing a block, the
  sub-block tail — is factored into three lambdas written once. Uses `dataflow_kernel_lib` for the
  trid tag/wait pair.
- [`kernels/trid_writer.cpp`](kernels/trid_writer.cpp) — held constant across variants.
- [`trid_double_issue.py`](trid_double_issue.py) — program descriptor, CB sizing, work split.
