# Changelog: g6_arange

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). There is one data-movement kernel per used core (BRISC/NoC1). It makes the int64 ramp in L1, encodes it as a float32 bit pattern with an integer-only RNE, and writes row 0 of each tile as two 64-B face-row NoC writes. The work is one `ttnn.generic_op` dispatch (SPMD over the mesh), with column units split across the grid by `split_work_to_cores(row_wise=True)`.
- **SUPPORTED at Phase 0**: dtype=[float32], layout=[TILE_LAYOUT]; no other axes; EXCLUSIONS=[]
- **Accuracy achieved**: bit-exact. PCC=1.0, max_abs_err=0, rel_rms_err=0, max ULP=0, measured on 4 shapes (up to N=1,142,858: full grid, 2 blocks per core) via test_g6_arange_precision_baseline.py
- **Golden suite at Phase 0**: 5 supported_pass, 7 xfail_expected, 0 supported_fail / xpass_drift / xfail_wrong_mode (per `verifier_report.json`). Full suite with `EVAL_CAPTURE_L1=0`: 14 passed, 8 xfailed, 0 failed.
- **Issues encountered**:
  - Verifier DRY fix: the element width is now passed as a CT arg (`ELEM_BYTES`) instead of being restated as `sizeof(uint32_t)` in the kernel, and the faces-per-tile literal is now named.
  - The default runner's L1 profiler (`EVAL_CAPTURE_L1=1`) disables the program cache during each test and rejects a zero allocation peak. As a result, `test_trace_capture_replay` and the 4 `test_refused_calls` cases fail under it. These are harness artifacts: all of them pass with the profiler off.
- **Tests added**: test_g6_arange.py (planner), test_g6_arange_precision_baseline.py (verifier)

## Refinement 1 — uint32 values in the ROW_MAJOR layout (production cases c2–c4)
- Date: 2026-12-05
- What was done: Widened `SUPPORTED` to `dtype: [float32, uint32]`, `layout: [TILE_LAYOUT, ROW_MAJOR_LAYOUT]`. Reused: the existing writer kernel's `ENCODE_UINT32` branch (low 32 bits of the int64 ramp) and its R-RM `store_block` branch (one contiguous run per block into page 0 at byte offset unit0·128, tail trimmed to N·4 B), the host's CT flags, and the common-RT-arg scalars (so the cached program takes each call's start/step). Added: nothing to kernels/descriptor; no tagger, EXCLUSIONS entry, or host-side transform. No CB change, so `l1_ledger.md` is unchanged.
- Accuracy achieved: bit-exact (exact compare) on c2–c4 (N=1 uint32 RM), f32 RM (5,133,2), u32 TILE (0,100,3), u32 RM (7,300007,1) multi-core ragged, f32 RM (-50,70001,7) ragged.
- Golden test progress: 22/22 passing (0 xfail); unit suite 33/33 passing incl. test_g6_arange_cache_order_uint32 and the RM dirty-destination case.
- Issues encountered: None.
- Tests added: 4 extra cases in `test_g6_arange_values` (f32 RM, u32 TILE, two multi-core ragged RM cases).

## Perf 1
- Date: 2026-12-05. Board: Blackhole p150b, 110 worker cores, 1350 MHz. Metric: `DEVICE KERNEL DURATION [ns]` (tracy ops CSV, one fresh-cache process, the 3rd of 3 launches). Bench: `tests/ttnn/unit_tests/operations/g6_arange/test_g6_arange_perf_bench.py` (`G6_BENCH_CASES=<id>,...`).
- **Scope.** The round measures only cells of more than 32 tiles. Every `LOOSE_CASES` entry is smaller: c1, the perf-flagged focus, is 2 tiles, and c2–c4 are 1 element each. So none of them was measured or targeted; they only had to stay green in the golden suite, and they did (22/22). The focus was instead free-selected among large *supported* configurations: f32 TILE `(0, 1<<20, 1)`, 32768 tiles. The supported dtype × layout combinations are all covered by the sweep. `SUPPORTED` is unchanged.

### Measured breakdown (baseline = HEAD 51717b71f01 + the new zones)
- Dataflow: one BRISC kernel per core, with no reader and no compute kernel. Per block it runs `make_values` (int64 ramp → dtype bits in L1 staging), then `store_issue` (TILE: two 64-B face-row writes per unit; RM: one run per block into the single output page), then `drain_writes` once at the end. Work is split by `split_work_to_cores(row_wise=True)` over 110 cores, about 298 units per core at the focus shape.
- Zones (f32 TILE 1M): `make_values` took 334K of the 376K-cycle kernel span (89%, about 35 cycles per element for the int64 RNE encode); `store_issue` took about 28K (median lane).
- Cumulative ablation (µs; "stores only" = make stubbed, "make only" = stores stubbed; both stages run in series on one RISC):

| case | full | stores only | make only | both stubbed |
|---|---|---|---|---|
| f32 TILE 1M (focus) | 278.6 | 32.7 | 227.0 | 0.40 |
| u32 TILE 1M | 68.8 | 33.2 | 35.8 | 0.38 |
| f32 RM 1M | 272.4 | 66.1 | 227.4 | 0.39 |
| u32 RM 1M | 96.8 | 66.7 | 35.8 | 0.38 |

- Rooflines:
  - RM: the rank-1 RM output is ONE page in ONE DRAM bank, so the stores are bounded by that bank: 4 MiB / 47.2 B/cycle = 65.8 µs. The measured RM stores-only time of 66.1 µs is already at that roofline.
  - TILE: stores-only was 32.7 µs against about 8 µs for 4 MiB at the whole-chip rate. Later measurements (tile_store_issue) show this stage is bound by DRAM-side 64-B write transactions, with a floor of about 30 µs, not by the per-core issue rate.
- Ranked bottlenecks: (1) the f32 encode, 81% of the focus; (2) TILE store issue; (3) the generic make loop at ~5 cycles per element; (4) make and store run in series on one RISC.

### Portfolio and verdicts (each one a perf-part-optimizer, in `perf_experiments/<slug>/`)
The subagent baselines are the committed writer without zones, which is ~264 µs on the focus; the coordinator's baseline above includes zones.

| idea | verdict | focus / key numbers (µs, subagent bench) | domain |
|---|---|---|---|
| `f32_incremental_encode` (exact same-sign/same-exponent runs as bits0 + k·delta; RNE fallback) | WIN | f32 TILE 1M 263.9 → 47.8; \|v\|>2^24 exact 501.7 → 55.1; all-rounding 501.7 → 480.8 (fallback); option `fast32` (32-bit clz encode when \|v\|<2^24) 154.1, and +6% when \|v\|>2^24, so not chosen | all f32, no exceptions |
| `make_loop_tight` (wrapping 32-bit ramp, one fully unrolled in-order 32-element unit per iteration) | WIN | u32 make-only 35.67 → 14.94; u32 TILE whole 68.07 → 47.28 | all u32, no exceptions |
| `tile_store_issue` (two NoC cmd buffers for the two face rows, raw register issue) | WIN, small | stores-only 34.2 → 30.7; whole f32 TILE 264.2 → 245.3 | all TILE; RM does not apply (it already does one big write per block) |
| `split_dm_riscs` (same kernel on BRISC/NoC1 + NCRISC/NoC0, contiguous halves; + 16-unit blocks) | WIN | f32 TILE 263.7 → 127.2; u32 RM 90.2 → 70.9 | everywhere, no exceptions; tiny cases flat |
| `make_store_pipeline` (per-slot checkpoints, RM cmd-buf polling, small block ring) | WIN alone, **not graduated** | u32 RM 90.0 → 70.9; f32 TILE 263 → 238 | superseded: split_dm_riscs plus 16-unit blocks reached the same RM number (69.7 µs in the op vs the ~66 µs single-bank floor, ≤5% headroom left). With 16-unit blocks, `slot_flush_wait` is ~330 cycles per lane, so a per-slot checkpoint has nothing left to hide. Its RM polling code was not worth the remaining ≤5%. |

### Graduation (one path everywhere, the replaced code deleted, no carve-outs)
Whole op, in-op measurements:
- **Step 1, incremental encode + tight loop:** f32 TILE 1M 278,606 → 48,572; u32 TILE 1M 68,750 → 47,280. The first integration recomputed the ramp base per unit. GCC then strength-reduced it into out-of-address-order stores, which measured 71.3 µs; it was fixed to one running value carried by reference.
- **Step 2, two-RISC split + `MAX_BLOCK_UNITS` 256 → 16:** f32 TILE 1M 48,572 → 37,977; f32 RM 78,737 → 69,318; u32 RM 79,115 → 69,668; f32 TILE 4096 1,602 → 1,449.
- **Step 3, two cmd buffers for the TILE store:** f32 TILE 1M 37,977 → 33,716; u32 TILE 1M 37,279 → 33,767; f32 TILE \|v\|>2^24 37,839 → 34,776; f32 TILE 64K 2,756 → 2,656 (borderline); 4096 flat.
- Domain:
  - The f32 encode is now the only f32 path; the old per-element loop survives only as the per-unit fallback for values that need rounding.
  - The u32 loop is the only u32 path.
  - The split and the block size apply to every cell.
  - The TILE store applies to every TILE cell; RM keeps its single-run write, because the two-cmd-buffer pattern has no meaning there: there is one contiguous run, not two face rows.
  - No carve-outs.

### Whole op before → after (final run, zones compiled in; all bit-exact vs torch.arange)
| case (tiles) | before ns | after ns | speed-up |
|---|---|---|---|
| f32 TILE (0, 1<<20, 1) — focus (32768) | 278,606 | 35,313 | 7.9× |
| f32 TILE (0, 1<<16, 1) (2048) | 17,361 | 2,672 | 6.5× |
| f32 TILE (0, 4096, 1) (128) | 2,290 | 1,410 | 1.62× |
| f32 TILE (−2^30, 2^30, 2048), \|v\|>2^24 (32768) | 531,208 | 34,615 | 15.3× |
| f32 RM (0, 1<<20, 1) (32768) | 272,415 | 69,699 | 3.9× |
| u32 RM (0, 1<<20, 1) (32768) | 96,834 | 69,680 | 1.39× |
| u32 RM (7, 7+3·2^16, 3) (2048) | 7,285 | 5,220 | 1.40× |
| u32 TILE (0, 1<<20, 1) (32768) | 68,750 | 34,270 | 2.0× |

- The focus ran 33.7 µs in the step-3 run and 35.3 µs in the final run. That spread comes from DRAM write contention in a store-bound stage.
- Where the op stands now:
  - TILE is store-bound: `store_issue` has a median of about 16K cycles per lane against about 11K for `make_values`, so it is close to the ~30 µs DRAM floor for 64-B writes.
  - RM is within about 5% of its single-bank roofline (65.8 µs).
- Guard set: one representative per kernel path, covering f32/u32 × TILE/RM (all DRAM interleaved). All of them are faster, none regressed.
- Correctness:
  - Golden suite 22/22 and unit tests 41/41 (including the bench), all green.
  - The bench and the golden suite also pass under `--dev` (watcher, NoC sanitizer, asserts).
  - Subagents added extra bit-exact cases: negative step crossing 0, all-rounding, mixed exact/rounding, values near ±2^61, odd N.

### Operator candidates
- operator candidate 1 (host fast path: memoize the descriptor, skip validate work, the unexplained ~7 µs): **not graduated**. This round's signal is device-ns on cells of more than 32 tiles. Host time per call, and the ≤2-tile production cases it targets, are out of this round's measurement scope, so nothing was built or measured. Host time is unchanged apart from the second KernelDescriptor in the cached program. Device ns and host µs for c1–c4 were not measured, by the round rule.
- operator candidate 2 (device: encode only logical elements, plus a 32-bit encode path when values fit 24 bits): **graduated in a generalized form**.
  - The 32-bit path was measured as `fast32` (focus 263.9 → 154.1 µs, but +6% when \|v\|>2^24) and was beaten by the incremental exact-run encode (47.8 µs; exact for any int64 value representable in binary32, with RNE fallback otherwise), which is what graduated.
  - "Only logical elements" is already the case on every path: only row 0 of each tile is made and written.
  - On the >32-tile shapes: f32 TILE 1M device 278,606 → 35,313 ns (whole Perf 1). The c1 device and host numbers were not measured (2 tiles, out of scope).
- Operator's measured nulls (MIN_UNITS_PER_CORE=2, zero programs) were not re-floated. One program per call is kept: the second RISC is a second kernel in the same program.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `noc_async_write` / `noc_async_write_one_packet_set_state` + `_with_state` | capability | These helpers drive only `write_cmd_buf` and bump the global nonposted counters on every call. There is no way to issue a write on a second command buffer (`write_reg_cmd_buf`) so that two independent small writes are in flight from one RISC at once, nor to batch the counter update per block. Measured: `one_packet_with_state` alone was flat (35.2 vs 34.2 µs stores-only); the two-buffer issue was −10%. | 37,977 (whole op, f32 TILE 1M, after step 2) | 33,716 | `kernels/g6_arange_writer.cpp:130` (`tile_row_issue`), `:258-259` (TILE store), setup at the `static_assert(noc_mode == DM_DEDICATED_NOC ...)` |

Summary: 5 ideas measured. 4 graduated (incremental f32 encode, tight u32 loop, two-RISC split with 16-unit blocks, two-cmd-buffer TILE store). 1 was a WIN but was superseded and not graduated (make/store pipeline). 0 nulls. Focus f32 TILE 1M: 278.6 → 35.3 µs (7.9×). No regression on any measured cell; golden suite green.
