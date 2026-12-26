# Perf facts

The single home for facts that every perf skill relies on. Other skills link
here instead of restating them; correct a fact here, once.

## Run types

| Run type | Measures | Threads not measured |
|---|---|---|
| `L1_TO_L1` | the functional run, end to end, `LOOP_FACTOR` times | none |
| `UNPACK_ISOLATE` | unpack | math stands in by clearing the source dvalids unpack posts; pack idles |
| `MATH_ISOLATE` | math | unpack stands in by posting the source dvalids math consumes; pack idles |
| `PACK_ISOLATE` | pack | unpack and math idle; pack runs without waiting for math |
| `SFPU_ISOLATE` | SFPU (Quasar only) | as the test defines it |

`ALL_PERF_RUN_TYPES` (`helpers/perf/core.py`) is the Wormhole/Blackhole set;
`PERF_RUN_TYPES_QUASAR` (`helpers/llk_params.py`) is the Quasar set. An isolate
is a valid stage measurement only when it runs the same loop body as
`L1_TO_L1` (see `perf-test`). The stand-in conventions per architecture are in
`wormhole-blackhole.md` and `quasar.md` next to this file.

## Build kinds

Each of these changes the measured code. Never mix them in one report or one
comparison.

- **Speed of light.** `--speed-of-light` turns runtime parameters into
  compile-time constants (`SPEED_OF_LIGHT` is defined). CI gates both kinds,
  in separate gates: the scheduled **LLK perf** run measures and gates speed
  of light; the PR, merge and `llk-perf-gate.yaml` nightly gates build the
  normal kind. A gate refuses to compare the two kinds ("CI" below). Normal
  builds also load the runtime-parameter struct, so they move more under
  layout changes. Both kinds describe the same sweep point (`perf-test`,
  "Parameters that compile in every build").
- **Asserts.** Wormhole and Blackhole CI build perf with
  `TT_LLK_DISABLE_ASSERTS=1`, which drops `-DENABLE_LLK_ASSERT`; Quasar perf
  CI keeps asserts. `run_test.sh --perf` matches that default per
  architecture. The setting is part of the ELF variant hash, so producer and
  consumer cannot silently mix asserts-on and asserts-off binaries.
  `perf_compare_commits.sh` defaults to asserts off on both sides.
- **Perf counters.** `--enable-perf-counters` compiles counter code and is a
  separate report kind: compare its `mean(...)` columns only with other
  counter reports.
- **Coverage.** `--coverage` instruments the kernels and invalidates perf.
- **`LLK_PROFILER`** is defined in every profiler build, functional or perf.
  It means "profiler instrumentation is compiled", not "this is a perf
  config", so it must never select parameter values.

## CSV and normalization

- Markers: `INIT` and `TILE_LOOP` are the kernel's `START_PERF_MEASURE`
  zones (`counters.h`: the profiler zone plus, in counter builds, the counter
  window);
  `KERNEL` is the zone `trisc.cpp` wraps around every profiler build.
- `UNINIT` (e.g. `fast_tilize_bh_test.cpp`, `fast_untilize_test.cpp`) is a
  bare `ZONE_SCOPED` zone with no entry rendezvous: it is listed in
  `NON_RENDEZVOUS_MARKERS` (`helpers/perf/schema.py`), or the cross-thread
  overlap check fails. `L1_TO_L1` pairs unpack's zone start with pack's zone
  end, but an `UNINIT` that only some threads record (a kernel whose uninit
  has instructions on one thread only, for example a pack-only zone) takes its
  `L1_TO_L1` value from the threads that have it, from their earliest start to
  their latest end. A thread with nothing to uninit need not open the zone,
  and a zone that holds no instruction measures nothing.
  A zone empty on every thread times only skew and can report a negative
  `L1_TO_L1`, which the runner rejects. End `UNINIT` with `PROFILER_SYNC()`
  like every other zone; without the sync, the previous zone's undrained work
  lands in `UNINIT`.
- A zone added after `TILE_LOOP` can still move `TILE_LOOP`: its inlined code
  sits ahead of the out-of-line loop bodies and shifts them. This can slow
  `TILE_LOOP` down significantly even when its instructions are unchanged.
  Diff the `TILE_LOOP` disassembly and measure on the device before adding a
  zone to a pinned kernel.
- The raw `<module>.csv` holds per-marker means. The `<module>.post.csv`
  divides the `mean(...)` and `std(...)` columns of `TILE_LOOP` rows by
  `loop_factor * tile_cnt`: cycles per staged tile. `INIT` and `KERNEL` rows
  stay unnormalized. Analysis uses `.post.csv`.
- Columns come from the template and runtime dataclass fields that the test
  passes. The per-module column set is in
  `helpers/perf/test_schemas.py`; the hardware-free header gate
  (`tests/hardware_free/perf/test_perf_header_gate.py`) fails on drift.
- The warehouse schema is chosen per architecture by `schema_for_arch` in
  `helpers/perf/parquet.py`: `helpers/perf/wide_schema.py` for Wormhole and
  Blackhole, `helpers/perf/wide_schema_quasar.py` for Quasar. Column
  placement and naming rules are in `perf-test`, "Perf schema".

## Accounting and comparability

- The schema version is `PERF_TEST_SCHEMAS[<module>]["version"]` in
  `helpers/perf/test_schemas.py`, not a CSV column. Bump it once per PR,
  relative to main, when the module's columns change. Rows from different
  versions are not comparable, except across a rename recorded in `aliases` or
  `test_name_aliases`, which the comparer maps (`perf-test`, "Renames";
  `perf-regression-check`, "Interpreting results").
- Schema versions are independent per module: each counts that module's own
  column changes, so `perf_sfpu_add_parallel_matmul_quasar` at v4 and
  `perf_sfpu_exp_parallel_matmul_quasar` at v7 are not out of step. Compare
  versions only for one module, never across modules.
- Quasar `Sqrt` ignores `APPROXIMATION_MODE`: it always issues the hardware
  `SFPNONLINEAR` `SQRT_MODE` (`ckernel_sfpu_sqrt.h`). Its `approx_mode=No` row
  therefore measures the approximate path, not the WH/BH `approx_mode=No`
  Sqrt kernel; do not pair the two on `approx_mode`.
- `quasar_variant` is a run-level setting (chosen by the environment, the same
  for every id in a run). It is recorded in the `quasar_variant` CSV column and
  in the compile-artefact suffix (`TestConfig._quasar_variant_suffix`), and is
  deliberately not part of the pytest ids, which stay stable across variants.
- A `tile_cnt` accounting change makes rows incomparable without a version
  bump. When `tile_cnt` counts both operand tiles of a two-operand kernel,
  per-tile `MATH_ISOLATE` is about half a result tile; that halving is not a
  speedup. Do not shrink `TILE_CNT` to restore an older number: it is also the
  unpack loop bound and the stand-in dvalid count.
- `tile_cnt` means different counts in different modules. Check what a module
  counts before renaming an axis to it: the strided column reduce's
  `max_tiles_per_iter` became `tile_cnt` only because it is exactly the input
  tile count that `TILE_COUNT(tile_cnt_A)` carries.
- At 16-bit, `dest_acc=Yes` can double the Dest handshakes relative to
  `dest_acc=No`, so a `dest_acc` delta mixes a datapath change with twice the
  section-done traffic.
- Compare like with like: architecture, build kind, `loop_factor`, marker,
  schema version, and report kind.
- Cross-arch per-tile `TILE_LOOP` numbers compare directly only when both
  modules use one `loop_factor`, because the loop's fixed cost is amortized
  over `loop_factor x tile_cnt`. `perf_reduce` and `perf_reduce_quasar` share
  Quasar's `PERF_LOOP_FACTOR_QUASAR` (32, `helpers/llk_params.py`). Other pairs still
  differ (`perf_unpack_tilize` 256, `perf_pack_untilize` 64, the WH/BH SFPU
  modules 16, against 32 on Quasar), so check the factor before comparing.
  Changing a module's value moves every published number and needs a baseline
  re-pin.
- A comparison with few or no matched points is inconclusive
  (`perf-regression-check`, "Interpreting results").

### `tile_cnt` per module

`tile_cnt` is the `TILE_COUNT` runtime value, the divisor of the `.post.csv`
normalization (`loop_factor * tile_cnt`). Each test sets it; there is no
shared formula. Read it from the `TILE_COUNT(...)` call of the test the perf
module runs (`test_*.py`, or the perf module itself where it passes
`TILE_COUNT` directly). `rt`, `ct`, `kt` are the tile-grid dims of the output
rows, output columns and the contraction.

`perf_fused`, `perf_fused_quasar`, `perf_sfpu_sdpa_fw`,
`perf_custom_mm_reuse_dest_srcb` and `perf_sdpa_custom_mm_reuse_dest_srcb`
have no `tile_cnt` column in their schema. `postprocess_tile_loop` fills a
missing `tile_cnt` with 1, so their `TILE_LOOP` rows are divided by
`loop_factor` alone.

Differences that matter when comparing architectures:

- `matmul_tile_count(rt, ct, kt, num_blocks)` (`helpers/matmul_sweep.py`) is the
  divisor of WH/BH `perf_matmul` and Quasar matmul; `num_blocks` is 1 outside the
  dest hand-off rows. `perf_matmul_custom` keeps the output tile count
  (`rt * ct`): its pack loop runs `TILE_CNT` times into `buffer_Res`, so `rt * ct * kt`
  packs `kt` times the result tiles and the L1_TO_L1 cycles grow with K. Before
  changing a divisor, grep the kernel for `TILE_CNT` and run the changed module
  against its baseline.
  `custom_mm` (`ct * kt`),
  `compressed_custom_mm` (output tiles, so K cost stays visible) and the SDPA
  ones (`ct`) count their own: check before comparing.
- Binary SFPU kernels count operand tiles, not result tiles, so per-tile
  cycles are about half a result tile.
- `tile_cnt` is not always operand A: `perf_sdpa_weighted_reduce` counts the
  qk operand tiles and `perf_rmsnorm_clear_product_tile` the output tiles.
- With `acc_to_dest`, `num_tiles_in_block` is the output-based value (WH/BH
  computes it from the accumulated output dimensions; the Quasar eltwise
  binary test also passes the output value unsuffixed), so
  `num_blocks * num_tiles_in_block` is half of `tile_cnt`. The per-block
  `input_num_tiles_in_block` column, `num_tiles_in_block * 2` there, is the one
  that matches: `num_blocks * input_num_tiles_in_block == tile_cnt`.
- WH/BH and Quasar size the blocks on different bases, and the sweeps are
  built for them. WH/BH takes `(num_blocks, num_tiles_in_block)` from the
  accumulated output dimensions, so an accumulating block fills Dest with
  output tiles. Quasar takes them from the input dimensions
  (`generate_reduced_input_dimensions` sizes those to the Dest capacity) and
  divides by the accumulation count, so an accumulating block fills half of
  that capacity. The two agree when `acc_to_dest` is off. With it on, they
  differ on 67 of 670 Quasar `test_eltwise_binary` ids and 732 of 7,320
  `test_eltwise_binary_broadcast_quasar` ids (for example a [768, 32] input is
  3 blocks of 8 input tiles; the output basis would need 12 output tiles per
  Dest section, which does not divide into blocks of 8). Matching the basis
  means re-deriving the Quasar input dimensions, which renames those ids and
  needs the kernels run at 16 input tiles per unpack block; until that is
  done on Quasar, compare `acc_to_dest` rows through `input_num_tiles_in_block`
  and `output_num_tiles_in_block`, not `num_tiles_in_block`.
- The per-tile divisor is `loop_factor * tile_cnt`, so `tile_cnt` has to be the
  tiles one loop iteration processes, all blocks included. That is why
  `perf_math_matmul` multiplies by `num_blocks` (its kernel runs `NUM_BLOCKS`
  passes per loop) and why dropping the factor would inflate its per-tile
  numbers by `num_blocks`. The matmul formulas above follow that rule except
  `perf_matmul_custom`, which divides by output tiles only; moving it to
  `rt * ct * kt` changes its per-tile values and needs its owner and a new
  baseline.
- `input_tile_cnt` is only a retired alias of `tile_cnt`; the columns that
  exist are `tile_cnt` and, on a few modules, `output_tile_cnt`.
- `_llk_pack_` covers a different amount of work per call on each
  architecture. WH/BH `pack_test.cpp` calls it once per tile inside the
  `NUM_TILES_IN_BLOCK` loop, so it packs one tile per call. Quasar
  `pack_quasar_test.cpp` programs the pack MOP for `tiles_in_block` tiles in
  `_llk_pack_init_` and calls `_llk_pack_` once per block. `tile_cnt` is the
  total tile count on both sides, so the per-tile normalization is
  consistent, but the instruction-level work and call overhead per
  `_llk_pack_` call are not: read pack deltas across architectures per tile,
  not per call. On Quasar the `num_tiles_in_block` column of `perf_pack_quasar`
  records the tiles per `_llk_pack_` call.

## Where reports land

- Workers write `<module>.<worker>.csv` and `.post.csv` into
  `/tmp/tt-llk-build-<uid>/temp_perf_data/` (`$RUNNER_TEMP/tt-llk-build/...` under
  GitHub Actions). The worker is `gw0`, `gw1`, … under `-n`, else `master`.
- At session finish they are combined into
  `tt_metal/tt-llk/perf_data/runs/<tag>/<module>/` and `perf_data/latest`
  points at that run. The producer phase writes no report.
- `PERF_RUN_TAG` names the run (default `local-<utc timestamp>-<pid>` from
  `run_test.sh`). `run_test.sh` refuses a tag whose directory exists: a reused
  tag mixes rows from two runs.
  `PERF_KEEP_RUNS` (default 10) bounds how many runs are kept; raise it for
  A/B or repeat series, or older runs are pruned mid-analysis.
- `perf_data/` is gitignored. A report is identified by test, architecture,
  commit, and exact command.

## Determinism and layout sensitivity

- On Wormhole, one build normally gives identical cycles run after run. Spread
  within one build points to sticky state or a race, not noise.
- Two builds whose measured code is identical can still differ by about ±10%,
  with configs sitting at two or three fixed levels. An unrelated change,
  often to the idle threads' code, moves configs between the levels. The
  diagnosis recipe is "Layout sensitivity" in `perf-regression-check`.

## CI

- Workflow **LLK perf** (`llk-perf.yaml`) runs `tests/run_llk_perf_wormhole.sh`
  and `tests/run_llk_perf_blackhole.sh`: producer `-n 10`, consumer
  `--dist loadgroup -n 15`, `-m "perf and not accuracy"`, `--timeout=60`,
  speed of light for the scheduled run, `TT_LLK_DISABLE_ASSERTS=1`. The
  consumer stops at the first failure (`-x`, `LLK_PERF_EXITFIRST`); local
  `run_test.sh --perf` does not.
- Quasar perf CI (`build-quasar-perf.yml`) keeps `LLK_ASSERT`; local
  `run_test.sh --perf --arch quasar` does too.
- CI cuts the perf sweep into groups of equal estimated time. It prefers
  measured per-test durations from earlier runs (`LLK_SPLIT_DURATIONS`,
  summed by `perf/sum_split_durations.py`) and otherwise falls back to the
  per-module seconds in `tests/perf_split_costs.json` and
  `tests/perf_split_costs_sol.json`. A module missing from that table counts
  as 1 s. When a PR adds a perf module or changes its build count a lot,
  update its entries and say so in the PR.
  These values schedule CI only; changing them does not establish a new
  performance baseline and must not be used to explain away unmatched gate
  points.
- The perf gates and `perf_compare_commits.sh` share
  `perf/regression_compare.py`: a point regresses only when it is slower by
  both more than the threshold and more than the cycle floor. Thresholds
  differ by architecture, gate and build kind, and some gates give modules
  their own. Each gate calls `llk-perf-gate-impl.yaml`; read the values at
  the call site:
  - Speed-of-light nightly gate: the `gate` job in
    `.github/workflows/llk-perf.yaml`, a per-architecture `include` matrix
    (`threshold`, `module_thresholds`) and a literal `min_cycles`.
  - PR gate: the `llk-perf-gate` job in `.github/workflows/llk-perf-gate.yaml`,
    a per-architecture `threshold` matrix (no module thresholds) and a
    literal `min_cycles`.
  - Normal-build nightly gate: the `nightly-gate` job in the same file, a
    per-architecture matrix with `module_thresholds` and a literal
    `min_cycles`.
  - Merge gate: the `thresholds` output and the literal `min_cycles` in
    `.github/workflows/merge-gate.yaml`.
  - Local comparisons: the `perf_compare_commits.sh` defaults (`--help`).

  When reproducing a gate verdict locally, match its build kind and pass its
  values to `perf_compare_commits.sh` with `--threshold` (the module's own
  threshold when it has one) and `--min-cycles`.
