# g6_concat Perf 1: context shared by every perf-part-optimizer

## The op
`ttnn/ttnn/operations/g6_concat/` (tree at commit daa8bacfc9c): torch.cat as a single generic_op with two
data-movement kernels and no compute kernel. Bit-exact; there is no precision knob.
- Host: `g6_concat_program_descriptor.py`
  - `build_plan`: `block_pages = min(pages of most-loaded core, BLOCK_BYTES_CAP // page_bytes)`.
  - `_core_assignment`: `split_work_to_cores(row_wise=True)` over min(pages, 110) cores. Core i takes a
    contiguous output-page range.
  - `build_program`: CT, RT and common-RT args.
- Kernels (`kernels/`):
  - `g6_concat_page_reader.cpp` (NCRISC, NOC0): fills cb_output_pages one block at a time, as runs of
    one input. Its default retires a block with a full read barrier; an optional READ_TRIDS ring exists.
  - `g6_concat_writer.cpp` (BRISC, NOC1): stores each block, flushes, pops, and ends with a write
    barrier.
  - `g6_concat_page_sweep.hpp`: piece-major issue order.
  - `g6_concat_tile_rows.hpp`: trimmed short last tile rows (bf16/fp32 pages with <= 16 valid rows
    move rows [0, v) only).
  - `g6_concat_input_placement.hpp`: per-input DRAM/L1 accessor.
  - `g6_concat_gather_reader.cpp`: the row_gather regime, h joins at unaligned offsets.
  - `g6_concat_zones.hpp`: zones, compiled only with knob DEVICE_ZONES=True.
- Design: `op_design.md` (Blocking Model). History: `changelog.md`.

## Integrity rules (hard)
- Do not open or read any g6_concat implementation that existed before this run, in git history
  before commit 2704bae or anywhere else. Do not read the source of stock `ttnn.concat`; time it only
  as a black box through the bench (BENCH_IMPL=stock).
- Do not edit the real op directory or the bench. Do not commit. Author only inside your own
  `ttnn/ttnn/operations/g6_concat/perf_experiments/<your_slug>/`. To measure a variant, put a
  complete copy of the op package at `perf_experiments/<your_slug>/<variant>/g6_concat/` and select it
  with BENCH_OP_DIR.
- Other optimizers share the one device: the flock serializes runs, so keep runs purposeful.

## Measuring
- Harness: `generated/meta/g6_concat/bench/bench_cases.py`; its header documents BENCH_CASES,
  BENCH_IMPL, BENCH_OP_DIR and BENCH_KNOBS.
  - Every production scenario (INPUTS of `eval/golden_tests/g6_concat/feature_spec.py`) has a case id
    `<qw|flux|pan><idx>`: "Qwen 157" -> qw157, "FLUX 21" -> flux21, "Panoptic 40" -> pan40. Ids p1, p2
    and qw79 are loose cases (p1 = Qwen 18, the perf-flagged case).
  - One case per process. The number is DEVICE KERNEL DURATION [ns], median of launches 2..12.
  - BENCH_OK in the log means the suite's bit-exact check passed on the result.
- `generated/meta/g6_concat/perf1/run.sh <out.tsv> "label|ENV=VAL ..." ...` is the coordinator's runner:
  one process per label, one TSV row each. `timeline.py` and `starts.py` in the same folder read a
  run's `profile_log_device.csv` (next to the ops CSV) for per-core start/end, zone timelines and the
  start-skew grid.
- Coordinator measurements of the current tree (zones off) and stock, same method: `perf1/b1.tsv`.
  Ablations: `perf1/ablate.tsv`. Logs and CSV paths are in the last column.

## Coordinator's measured breakdown (ns; zones off; "stock" = ttnn.concat on the same tensors)
| cell | what | stock | current | notes |
|---|---|---|---|---|
| qw157 | bf16 TILE w join, 8 pages, L1 in -> DRAM out, 1 page/core, 8 cores, trimmed (1 valid row) | 891 | 1,170 | ablation: read 404, write 302, sync-only floor 463 |
| flux23 / flux22 | bf16 / fp32 w join, 8 pages DRAM, 1 valid row | 936 (A/B) / 1,123 | 1,374 (A/B, with zones) / 1,239 | |
| qw104 | bf16 w join 16 pages, 1/core | 1,021 | 1,333 | |
| qw109 | bf16 w join 48 pages, 31 valid rows (whole pages), 1/core | 1,409 | 1,459 | |
| qw159 | RM bf16, 3 sticks of 5,120 B, mixed DRAM+L1 in, 3 cores | 960 | 1,038 | ablation: read 418, write 326, sync 293 |
| qw103 / qw63 | RM bf16 [*,3,2560] outer joins, 15 / 48 sticks, 1/core | 1,474 / 1,899 | 1,542 / 1,929 | |
| qw91 | bf16 TILE dim-0 join, 64 pages, 1/core | 1,539 | 1,538 | |
| qw117 | bf16 w join, 384 pages, 3-4 pages/core in one block, 110 cores, DRAM | 4,682 | 4,745 | ablation: read 2,028 + write 2,153 + sync 578 = full. No overlap. DRAM roofline 3.41 us |
| flux21 | bf16 h join, 288 pages, 2-3/core | 3,473 | 3,250 | |
| pan40 / pan51 / pan32 | bf8_b TILE w join, L1 in -> L1 out, 84 / 47 / 24 pages per core in one block | 27,202 / 16,041 / 8,599 | 44,399 / 22,241 / 9,620 | pan40 ablation: L1 reads alone 34.5 us, writes alone 12.5 us, sync 0.58 us |
| pan23 | bf8_b mixed DRAM/L1 in -> L1, 24 pages/core | 11,869 | 7,890 | guard |

Findings:
- **Kernel start skew.** The start time of a core is a fixed offset set by its physical position.
  Columns start up to ~500 cycles apart; within one column, rows differ by about 100 cycles.
  - The current row-major split puts small programs in one physical row: 8 cores span x=1..12 with a
    477-cycle skew. Stock puts them in one column, with a skew of about 100 cycles.
  - The per-core span is otherwise close to stock (~1,100 vs ~1,020 cycles on qw157).
- **Zones on a one-page core.** With DEVICE_ZONES=True (qw157): reader prologue ~136 cycles, then
  reserve. Issuing 2 trimmed 32 B reads takes ~210 cycles, and the read barrier ~200 (latency).
  On the writer: waiting for the reader's push, ~160 cycles to issue 2 trimmed writes plus the flush,
  and ~140 cycles of drain.
- **pan40: the read issue loop is stuck.** Of ~44k cycles, 24k are spent in the issue loop (NoC
  back-pressure) and 19k in the read barrier. All 110 cores keep 84 L1 reads in flight at once.
- **Operator measurements, BLOCK_BYTES_CAP=16384:**
  - pan40: 44.7k -> 16.1k; at 8 KiB 16.4k, 4 KiB 15.7k, 2 KiB (one page per block) 32.9k.
  - pan40, 16 KiB with READ_TRIDS=2 (more in flight): 26.7k.
  - pan51: 9.7k; pan32: 6.3k, and 5.4k at 8 KiB.
  - Regressions elsewhere: p1 +1.5%, qw79 +5.0%. Smaller blocks on DRAM: qw117 4 KiB +1.4%,
    2 KiB +5%.
- **Operator measurement, column-major split** (with zones still compiled), against stock:
  qw157 900 vs 888; qw103 1,413 vs 1,484; qw117 4,533 vs 4,673.

## Guard cells (already faster than stock; must stay faster, and no material regression)
p1 (Qwen 18, fp32, 1.80 ms, 1.03x DRAM roofline), p2 (Qwen 17), qw79 / qw89 (row_gather), qw80
(trimmed w join, 18 pages/core), qw25 (9 pages/core), qw27 (fp32, 28 pages/core, 112 KiB block),
qw68 (38 pages/core), flux24 (63 pages/core), qw70 (fp32, 7 blocks), qw74 (2 pages/core), pan23.
`generated/meta/g6_concat/rounds/r01_guard_set.tsv` lists all 113 with their stock ns.

## Acceptance
- Correctness is bit-exact, through the suite's own check (BENCH_OK). Golden must stay green.
- The judge is the profiled clock (DEVICE KERNEL DURATION, plain profiled build). A delta within
  ~2-3% is noise.
- Keep fixed unless you measure a reason to change it, and then say so:
  - one program per call;
  - no zone inside a loop over pages; new zones go through G6C_ZONE (kernels/g6_concat_zones.hpp).
- Raw NoC calls are fine: no kernel_lib helper copies pages without DEST. Name any helper you bypass
  and say why.
