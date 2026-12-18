---
name: perf-test
description: Create, unify, repair, or review an LLK perf test on Wormhole, Blackhole, or Quasar so it measures its functional test - one kernel source, one Python runner, one shared sweep, a perf L1_TO_L1 that is the functional run, and isolate run types that are slices of L1_TO_L1. Use when adding perf_[op].py or perf_[op]_quasar.py, merging a separate *_perf.cpp into the functional kernel, implementing or debugging UNPACK_ISOLATE / MATH_ISOLATE / PACK_ISOLATE / SFPU_ISOLATE, fixing a perf hang or dvalid mock count, choosing Quasar PERF_TILE_SIZES or dest-fill matrices, or reviewing a perf test for drift from functional.
user_invocable: true
---

# Perf Test

## Goal

A perf test measures the functional test, not a separate program. One kernel
source and one Python runner serve both. Perf `L1_TO_L1` is the functional run
with `LOOP_FACTOR` repetitions. Each isolate run type runs one thread's
`L1_TO_L1` loop unchanged and replaces only the threads it does not measure.

This skill is the architecture-neutral contract. Read the reference for the
target architecture before editing:

- [references/wormhole-blackhole.md](references/wormhole-blackhole.md):
  MOP stream stand-ins, handshake counts, zeroed-SrcB paths.
- [references/quasar.md](references/quasar.md): the Quasar harness, tile and
  dimension selection, wait masks, Quasar stand-in counts.
- [references/perf-facts.md](references/perf-facts.md): run types, build
  kinds, CSV normalization, schema and `tile_cnt` accounting, report paths,
  determinism, CI. Every perf skill links here.
- [references/examples.md](references/examples.md): worked cases behind the
  rules below.

Related skills, in the order work usually needs them:

- `test-development`: classify the change and its required validation before
  editing anything under `tests/`.
- `functional-test`: create or extend the functional program and record
  whether each new function is paired or intentionally functional-only.
- `quasar-test-coverage`: choose the Quasar functional sweep. Perf inherits
  it, so its size sets the perf build count.
- `perf-coverage`: prove the perf sweep matches functional, or line up
  Blackhole and Quasar.
- `run-test`: run the test (`--perf` for perf sweeps).
- `perf-report`: produce, validate, and record a report.
- `perf-regression-check`: compare against the branch point.
- `perf-parameter-impact`: analyze a validated `.post.csv`.
- `perf-optimization-audit`: audit the kernel's own instruction costs.

## Choose the workflow

1. No perf test yet: **Inventory** (to read the functional test), then
   **Python**, **Kernel**, **Validate**.
2. A separate perf kernel or sweep exists: **Inventory** the drift, then fix
   each item.
3. A run type hangs or reports implausible numbers: **Repair**.
4. Tile sizes, dimensions or other sweep axes change: **Python**, then
   `perf-coverage`.
5. A phase microbenchmark exists: first add or repair normal paired coverage.
   If the phase benchmark remains, give its module, callable, source, and
   schema explicit `_phases` names and validate it separately.

Finish every workflow with **Validate**.

## 1. Inventory the drift

Read the functional test, the perf test, and every kernel source they build.
List each difference under one heading below. Each one is a defect unless the
**Python** rules allow it.

Run the coverage comparer (`perf-coverage`) too, but do not rely on it
alone: it reads only `@parametrize`. Values set inside the test body
(`input_dimensions=[64, 64]`), runtimes, and run types fixed inside a
`PerfConfig` call are invisible to it.

| Area | Typical drift |
|---|---|
| Sources | a separate `[op]_perf.cpp` next to `[op]_test.cpp`; this is a defect unless it is an explicitly named, documented phase microbenchmark |
| Classification | a custom-zone phase benchmark presented as if it were functional L1-to-L1 perf |
| Sweep | perf-only values or axes, a different format set, hand-picked block shapes instead of the functional `input_dimensions` |
| Python checks | perf-only rejections (`perf does not support tilize`, `perf requires dest_index=0`) |
| Runtimes | perf omits a runtime functional emits (`NUM_FACES`, `NUM_BLOCKS`), or passes a different value |
| Run types | perf measures a subset (for example only `PACK_ISOLATE`), or a `static_assert` forbids one |
| INIT | a different init order, `PackMode`, tensor shape or literal (`num_faces = 4`) per run type; "prefill" work in isolate INIT |
| Addresses | any run type uses hard-coded L1 addresses instead of `buffer_A` / `buffer_Res` |
| Loop shape | isolates iterate differently from `L1_TO_L1`: other block sizes, `MAX_TILES_DEST` chunks instead of `NUM_BLOCKS × NUM_TILES_IN_BLOCK`, a hard-coded dst index |
| Parameters | the kernel picks values by build kind, such as `#ifdef LLK_PROFILER` stand-in zeros |
| Build kinds | normal and speed-of-light builds assign different semantic values to the same point, or distinct sweep points collapse to one generated build |
| Fixed values | a value fixed in the test body or a literal in the kernel (`DstSync::SyncHalf`) that no axis or CSV column records |
| Init calls | an init the functional loop repeats per block runs inside `TILE_LOOP` |

## 2. Python: one sweep, one runner

In the functional module:

```python
# Shared with the perf module so the two sweeps stay aligned.
OP_SWEEP = dict(formats=..., dest_acc=..., input_dimensions=[...])


def _run_op_test(<sweep args>, *, is_perf=False, perf_report=None, run_types=None, loop_factor=1):
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]
    # stimuli, golden, block split: computed the same way for both
    configuration = create_test_or_perf_config(
        is_perf=is_perf, run_types=run_types, test_config_kwargs={...}
    )
    if is_perf:
        configuration.run(perf_report)
        return
    # functional-only: result setup, collection, golden check
```

The perf module adds only measurement axes:

```python
@pytest.mark.perf
@parametrize(**OP_SWEEP, run_types=[ALL_PERF_RUN_TYPES], loop_factor=[32])
def test_perf_op(perf_report, <sweep args>, run_types, loop_factor):
    _run_op_test(<sweep args>, is_perf=True, perf_report=perf_report,
                 run_types=run_types, loop_factor=loop_factor)
```

Quasar has its own established shape for this (`_PERF_AXES`,
`PERF_RUN_TYPES_QUASAR`, `@pytest.mark.quasar`); see
[references/quasar.md](references/quasar.md).

Rules:

- Stimuli, golden, block split (`get_num_blocks_and_num_tiles_in_block`),
  templates and runtimes are built in one place. Perf never builds its own
  config.
- Perf control flow is explicit in the call graph. Pass `is_perf`,
  `perf_report`, `run_types` and `loop_factor` into the shared helper; do not
  smuggle them through module globals or use an exception for normal
  completion. The helper returns normally after `configuration.run`.
- Emit every template and runtime the kernel reads, in both modes. If perf
  lacks a field such as `INPUT_DIMENSIONS`, pass it; do not make the kernel
  guess.
- Make fixed values explicit. A constant set in the test body becomes a
  single-value axis (`loop_factor=[32]`), and every parameter the kernel
  reads comes from the config instead of a literal, so the CSV records what
  was measured.
- Sweep the tile shape the way the architecture's existing tests do, and
  derive faces and face rows from it rather than sweeping them separately.
  When an axis change renames pytest ids, find and update every place that
  hard-codes those ids (checklist in "Renames" below).
- Spell an axis the way the other architecture does; see "Canonical axis
  names" below.
- Build `templates` and `runtimes` in a form `perf/perf_schema_derive.py`
  can read statically: list literals, `+`, conditional expressions, and local
  helpers that return a list. It does not follow `.extend()` or `.append()`;
  write `templates = templates + ([...] if is_perf else [])`.
- Keep one arch-aware helper per sweep constraint in `helpers/constraints.py`,
  and delete wrappers that only forward to it.
  Drop variants that differ only in their id and build the same kernel.
- Prove a refactor that should not change the sweep: collected counts per
  architecture before and after, quoted in the commit. Every intermediate
  commit stays consistent; a helper removed in one commit is not called by a
  later one.
- No perf-only rejections. Reject a combination only when the hardware or the
  LLK cannot run it, and then reject it for functional too.
- Functional-only steps stay after the `is_perf` return: zero-filling the
  result for L1 accumulation, collecting results, the golden check.
- Narrow perf only as a documented subset: copy the sweep and filter an axis
  (`perf-coverage`, "Perf-only packaging"), or use the architecture's
  documented perf generator (Quasar tile shapes). Never add values that
  functional does not have.
- When perf sweeps values functional lacks (block shapes, `num_faces`),
  widen functional first, with a golden for each new value, and then share
  the sweep. Do not shrink perf to functional's smaller set without saying
  which perf points were dropped.
- Runtime values come from the same code in both modes. A value derived from
  the golden (a ReLU threshold, a clamp) is computed for perf too, so perf
  measures the configuration functional checks.
- `run_types` covers every stage the pipeline has. Leave one out only when the
  stage does not exist (unpack-to-dest without math).
- One `loop_factor` is enough. Use 32 (the convention) unless the module
  already publishes another value: changing it moves every published number,
  so do it in a separate, stated change. Each extra value multiplies the
  builds by the number of run types.
- Functional-only regression tests, such as a forced block shape, may stay
  unmatched. Name them in the PR.
- An explicitly named phase microbenchmark may keep standalone `PerfConfig`
  and a dedicated source, but it does not satisfy paired coverage. Name every
  artifact `*_phases`, keep normal paired perf beside it, and list the
  microbenchmark as intentionally unmatched.

## 3. Kernel: same INIT, same buffers, isolates as slices

For paired perf, merge `[op]_perf.cpp` into `[op]_test.cpp` and delete it.
An explicitly named phase microbenchmark is the only exception and remains a
separate published family, not the operation's perf coverage. Include
`counters.h`, `perf.h` and `profiler.h`. Open the setup scope with
`START_PERF_MEASURE("INIT")` and the repeated work with
`START_PERF_MEASURE("TILE_LOOP")`. The macro opens the profiler zone and, in
counter builds, the counter window; a bare `ZONE_SCOPED` loses the counters.
Branch with `if constexpr (PERF_RUN_TYPE == ...)`.

**Zone rules.** They apply to every zone the kernel opens, `UNINIT` included:
- End every zone with `PROFILER_SYNC()`. A zone's end timestamp is read when
  the RISC finishes issuing, not when the coprocessor finishes. Math and pack
  mostly issue `SEMWAIT` and MOPs, so without the sync their queued work falls
  out of the zone and into the next one: the zone reads low and the next
  zone absorbs the backlog.
- Run no op code outside a zone. Every init call goes in `INIT` or
  `TILE_LOOP`, and every uninit call goes in `UNINIT`, mocked and idle
  threads included. A harness stand-in for a preceding op is not op code
  and stays outside the zones.
- Open each zone on every thread in every run type, with the same name on
  every thread. `L1_TO_L1` pairs unpack's zone start with pack's zone end.
- Never leave a zone empty on every thread. Its `L1_TO_L1` then times only
  skew, and it can come out negative, which the runner rejects. If a template
  moves the uninit into `TILE_LOOP`, leave the last iteration's uninit in
  `UNINIT`.

**INIT.** One INIT sequence for every run type: the functional order, the
functional `PackMode`, the same runtime values, and no prefill. An isolate
thread with no partner neither needs nor gets real Dest or source contents.
The only allowed per-run-type difference is handshake setup: a thread that
runs without its partner clears or skips the Dest dvalid wiring that would
wait for it (see the architecture reference).

**Buffers.** Every run type, `L1_TO_L1` included, reads `buffer_A` (and
`buffer_B`) and writes `buffer_Res`, with the functional tile indexing. Do
not use hard-coded L1 addresses or a wrapped tile ring; they change the L1
traffic you measure.

**Loop bodies.** Put each thread's per-block work in a helper (identical
inline copies drift the first time one is edited). `L1_TO_L1` and that
thread's isolate call the same helper with the same `NUM_BLOCKS`,
`NUM_TILES_IN_BLOCK`, `DST_INDEX` and addresses, and repeat it `LOOP_FACTOR`
times. The two branches then differ only in sync, plus the Dest bookkeeping
that pack's section done carries (below the table):

Everything inside `TILE_LOOP` is measured as the operation's cost. Inventory
every instruction there that is harness setup rather than the operation, and
move one-time setup and clears to `INIT`. Before adding a Dest clear or
address reset, account for the implicit work the release path already does
(architecture reference, "Dest clearing in the measured loop"). A required
per-iteration harness step must also be present in the functional loop and
called out in the PR.

The same holds for init calls. When the functional loop repeats an init per
block and production calls it once, separately from the tile call, move it to
`INIT` in both modes rather than carrying it into `TILE_LOOP`.

| Run type | Unpack | Math | Pack |
|---|---|---|---|
| `L1_TO_L1` | real loop | wait for Dest → block helper → section done | wait for math → block helper → section done |
| `UNPACK_ISOLATE` | real loop | stand-in: clear the source dvalids unpack posts | empty |
| `MATH_ISOLATE` | stand-in: post the source dvalids math consumes | block helper, no Dest wait; section done on Quasar only | empty |
| `PACK_ISOLATE` | empty | empty | block helper, no math wait; section done on Quasar only |

Adapt the table to the real pipeline: an unpack-to-dest kernel may bypass
math, and a 4-TRISC Quasar kernel adds an SFPU column.

On Wormhole and Blackhole, `_llk_pack_dest_section_done_` is more than the
math semaphore: it also stalls on pack, clears the packed Dest half
(`ZEROACC`) and flips the packer's Dest bank. Without it, `PACK_ISOLATE`
skips the Dest clear and always packs bank 0, so part of the gap to
`L1_TO_L1` is that bookkeeping, not handshake cost. On Quasar,
`PACK_ISOLATE` keeps the section done (`_llk_pack_dest_semaphore_section_done_`),
so the pack-only number includes the stall, the clear and the bank flip that
production's pack pays every section; only the wait for math is dropped (see
the Quasar reference). Math's Quasar section done
(`_llk_math_dest_section_done_`) flips math's Dest bank in `SyncHalf`, so
`MATH_ISOLATE` keeps it the same way.

- Idle branches are empty and fall through to `PROFILER_SYNC()`; no early
  `return` inside the zone. Keep the same `if constexpr` chain shape in every
  thread.
- Uninit calls (`_llk_unpack_tilize_uninit_...`) go in an `UNINIT` zone after
  `TILE_LOOP` (`ZONE_SCOPED("UNINIT")` ... `PROFILER_SYNC()`), on every
  thread, for every run type. See the zone rules above. The exception is a
  template axis that measures the unpack side of production's per-block
  init/uninit cadence (`REINIT_PER_BLOCK` in `unpack_tilize_test.cpp`): it
  brackets each block with the unpack init/uninit inside `TILE_LOOP` and skips
  the trailing uninit. Its rows leave out the math and pack re-init of
  compute-API `tilize_init`/`tilize_uninit`; say so wherever the rows are
  quoted.
- Options such as tilize work in every run type. A `static_assert` that a
  feature is functional-only is drift.

### Source dvalid accounting

The stand-in count must match what the real partner does, exactly:

```text
stand-in count =
    LOOP_FACTOR
  × real operation invocations per loop
  × dvalid pulses per invocation
```

- Count the tiles and blocks actually consumed.
- Determine from the MOP whether the real path pulses per tile or per face,
  and whether math consumes SrcA, SrcB, or both.
- Unpack's and math's counts must agree, or the threads deadlock.
- Use the shared count helper where one exists
  (`_perf_src_handshake_iters_` in `tests/helpers/include/llk_lib_unpack_wrappers.h`
  on Wormhole and Blackhole) and the stand-in helpers named in the
  architecture reference. Count from the MOP code, not its comments.
- Do not shrink `TILE_CNT` to change the published per-tile number
  ([references/perf-facts.md](references/perf-facts.md), "Accounting").
- Never add a synthetic SET/CLEAR pair to flush the pipeline. An extra token
  can race the final operation and pollute a later run.

### Destination dvalid rules

Signal completion only to an active consumer:

- `L1_TO_L1`: keep the real producer-to-pack setup and section-done calls.
- `UNPACK_ISOLATE` and `MATH_ISOLATE`: do not signal the idle pack. On
  Quasar, `MATH_ISOLATE` still runs math's section done (see the run-type
  table), with a stand-in for pack's release.
- `PACK_ISOLATE`: pack without waiting for math. On Wormhole and Blackhole
  also without Dest section done, which drops its Dest clear and bank flip;
  on Quasar keep the section done (see the run-type table).

Architecture-specific state (Quasar wait masks, `set_up_dest_dvalid_per_thread`)
is in the references.

## 4. Parameters that compile in every build

`run_kernel` is not a template, so a discarded `if constexpr` branch must
still compile. Every name it uses must exist in every build.

```cpp
#ifndef SPEED_OF_LIGHT
    const std::uint32_t block_ct_dim = params.BLOCK_CT_DIM;   // runtime struct field
#else
    constexpr std::uint32_t block_ct_dim = BLOCK_CT_DIM;       // generated constant
#endif
```

- Select only on `SPEED_OF_LIGHT` (runtime field versus generated constant).
- The two sides must represent the same semantic value. Tile shape, dimensions,
  block counts and every other swept parameter come from the runtime field in
  a normal build and the corresponding generated constant in a
  speed-of-light build. Do not substitute a default full tile or another
  stand-in.
- For a changed parameter path, inspect generated `build.h` values and, when
  useful, the ELFs for representative points. Two sweep points that differ in
  a compile-time parameter must not silently produce identical generated
  constants or identical affected-thread ELFs.
- Never select parameter values on `LLK_PROFILER`
  ([references/perf-facts.md](references/perf-facts.md), "Build kinds"). A
  stand-in there silently returns wrong values when a config changes and
  hides untested code. This also covers choosing a value's source: do not
  make geometry compile-time under `LLK_PROFILER`, even when Python emits the
  same value as a template.
- A normal build reads trip counts and tile geometry from the runtime struct,
  so its loops may not unroll, and that cost is part of the normal-build
  number. Use the speed-of-light build to measure code cost without it.
- If a field is missing in one mode, fix the Python side, not the kernel.
- Use sources of truth such as `get_dest_max_tiles<...>()` and
  `TILE_WIDTH * TILE_HEIGHT`. Label literal arguments (`false /*untilize*/`)
  and check each label against the callee's parameter name.
- Use the target architecture's current LLK signatures. Do not copy calls
  from another architecture's or an older perf kernel.
- When Wormhole and Blackhole expose different signatures for the same call,
  add a wrapper in `tests/helpers/include/llk_lib_*_wrappers.h` instead of
  `#ifdef ARCH_BLACKHOLE` in the test source. Make the wrapper
  `static_assert` combinations an architecture lacks, and skip them in Python
  before building the config.

## 5. No dead paths

A kernel branch that no sweep value reaches is untested, and untested code
hides bugs. In the pack L1-accumulate test, tilize was never swept, and its read
offset stepped by `BLOCK_RT_DIM` instead of `BLOCK_CT_DIM`. Either sweep the
option in functional (and so in perf), with the matching golden
(`TilizeGolden`), or delete the branch.

Reachability is not enough for a regression variant. Trace the state it is
meant to perturb through the complete INIT order and prove that a later init
does not overwrite it before the operation under test. As a negative control,
disable the implementation fix and verify that the regression variant fails;
restore the fix and verify that it passes. If the variant passes without the
fix, it does not cover that behavior. Removing the setup perturbation instead
may legitimately leave a correct implementation passing.

## 6. Perf schema

Adding a template or runtime field adds CSV columns. Update the module's
entry in `helpers/perf/test_schemas.py` and bump its `version` once per PR,
relative to main. The hardware-free header gate fails on any drift. Bump only
when the column set differs from main: if main already bumped the entry to
the same columns, keep its version.

A new column that sweeps more than one value changes every existing point's
key. Declare the value the old rows ran in the entry's `column_defaults`
(e.g. `{"vector_mode": "VectorMode.RC"}`): the perf gate fills it into a
baseline that lacks the column, so the old points still match.

To record a value the kernel does not read, use a `TemplateParameter` whose
`convert_to_cpp` returns `""`. Never add it as a field of a runtime
parameter: `write_runtimes_to_L1` serializes every runtime field, so the
kernel's struct layout changes. A column takes its name from the dataclass
field, so name the field after the quantity it holds.

Column names are unique across all parameter classes;
`schema.assert_unique_columns` and the header gate fail on a duplicate. Before
adding a template class, check whether an existing one already has the field
and extend that one. `MATH_OP` carries `mathop`, `unary_extra` and `pool_type`,
and emits `POOL_TYPE` and the ternary operation constant, so reductions and
ternary tests use it instead of their own class.

After a rebase, check `wide_schema.py` and `wide_schema_quasar.py` for a
column added twice, once by each side.

`helpers/perf/wide_schema.py` is one table shared by Wormhole and Blackhole
modules; Quasar uses the separate `helpers/perf/wide_schema_quasar.py`. In the
schema for the target architecture:

- put every test-emitted configuration column above `_TIMING_COLUMNS`;
- add a shared column once, never once per module;
- qualify a generic name with the operation when it would be ambiguous in
  the shared warehouse;
- keep configuration, timing and provenance columns in their existing
  sections.

### Phase microbenchmarks

A phase microbenchmark reports custom internal zones instead of the
functional `L1_TO_L1` program:

- Use `perf_<op>_phases.py`, `test_perf_<op>_phases`,
  `<op>_phases_perf.cpp`, and schema key `perf_<op>_phases`.
- Keep architecture markers and report provenance explicit.
- Do not pair it in `compare_test_and_perf.py`, add a fake functional module,
  or use it as evidence that the operation has perf coverage.
- Add the normal `perf_<op>.py` pair separately when operation perf is
  required.
- Treat renaming as a schema/baseline migration. If the old name is reused by
  the new paired test, it cannot also be a `test_name_aliases` source; re-pin
  the phase baseline and state the history break.
- Do not introduce this pattern for a new operation without explicit reviewer
  agreement.

Use `perf_block_max8.py` plus `perf_block_max8_phases.py` as the concrete
paired-plus-phases example.

### Renames

- Record a renamed column in the entry's `aliases` (old -> new) and a renamed
  module in `test_name_aliases` (old -> current). A column rename changes the
  column set, so bump `version` as above. The perf gate matches older baselines
  through these maps (`perf-regression-check`, "Interpreting results").
- Check each place that names the old spelling: `tests/perf_split_costs.json`
  and `tests/perf_split_costs_sol.json`, the ids hard-coded in
  `hardware_free/kernels/test_gathering_config.py`, `test_schemas.py`,
  `wide_schema.py` and `wide_schema_quasar.py`, the kernel source filename, and
  the gate's sparse checkout in `.github/workflows/llk-perf-gate-impl.yaml`
  when a new reader of the catalog is added.
- Prove the rename changed nothing else: collected pytest ids per architecture
  before and after are identical except for the renamed token.
- Merging one module into another (`perf_math_matmul` into `perf_matmul`): keep the
  function names, delete the merged entry, map both old names to the survivor in
  its `test_name_aliases`, and add the two split costs under the survivor. The
  collected ids of each function must match apart from the module prefix.
- A column that is a function of other key columns goes in the entry's
  `derived_columns` and leaves the point key. Prove an older baseline still
  matches: an old report against a new one has no new or missing points.

### Canonical axis names

One spelling per quantity on every architecture, in the axis, the test
function argument and the CSV column. The comparer and the dashboard join on
these names, so a second spelling shows up as two one-sided axes.

| Quantity | Name | Notes |
|---|---|---|
| Dest sync mode | `dest_sync` | not `dest_sync_mode` |
| Math operation | `mathop` | not `math_op`, `ternary_mathop`; `op` only for kernel-variant strings that are not a `MathOperation` |
| Pool or reduce kind | `pool_type` | not `reduce_pool`, `reduce_pool_type` |
| Tile count | `tile_cnt` | check the module's meaning first ([perf-facts](references/perf-facts.md), "Accounting and comparability") |
| Dest accumulation | `dest_acc` | |
| Data formats | `formats` | |

Reuse the name the other architecture already uses; never rename one side
only. Give the Wormhole/Blackhole and Quasar modules of one op the same stem
(`perf_pack_l1_acc` and `perf_pack_l1_acc_quasar`); pairing is in
`perf-coverage`, "How the comparer works".

## 7. Repair a run type

1. Read the kernel, both Python modules, and the latest
   `perf_data/latest/<module>/<module>.post.csv`.
2. Map every producer and consumer handshake: SrcA and SrcB dvalids between
   unpack and math, Dest dvalids between unpack or math and pack, and any
   semaphore-based unpack-to-dest sync.
3. Inspect the LLK MOP when pulse counts are not explicit, and derive the
   exact count for one invocation. Do not copy counts blindly.
4. Fix the branch. Compile a focused sweep (`run-test --k`), then run all run
   types together: sticky state shows only when one run type follows another.
5. Check the numbers against the plausibility list in `perf-report`
   ("Validate the artifact"). A hang means a stand-in count or a sync step is
   wrong. Values near 2048, 4096 or 8192, or a healthy first variant followed
   by slow ones, mean a handshake, section-done or wait-mask bug.
6. Run the functional test, including unpack-to-dest and Dest-accumulation
   variants when they exist.
7. Restore the full sweep after focused debugging.

Do not change LLK library code before ruling out a test-kernel orchestration
bug.

## 8. Validate

Run device and simulator tests through `run-test`; perf sweeps take `--perf`.

1. **Compile** every architecture the test runs on, normal and
   `--speed-of-light`, functional and perf.
2. **Functional** on hardware or the simulator, both modes.
3. **Perf**, all run types, through `run-test --perf`.
4. **Plausibility and determinism**: `perf-report`, "Validate the artifact".
5. **Coverage**: `perf-coverage`. Expect every coverage axis identical and
   only measurement axes ignored.
6. **Host-only suite**, which includes the schema header gate:
   `tests/run_hardware_free.sh`.
7. **Against main**: `perf-regression-check`. Check match coverage first
   (its "Interpreting results"), and read deltas with its "Layout
   sensitivity" section before calling anything a regression.
8. **CI cost**: when the build count changes a lot, update the split costs
   ([references/perf-facts.md](references/perf-facts.md), "CI").
9. **Attribute every move.** For each published number that changes, report
   every run type, not only `L1_TO_L1` and the one that moved most. Confirm
   each cause by experiment: revert the suspected change, re-measure, and
   restore it. A plausible mechanism is not a cause. Quote exact deltas in
   commits and the PR, not a rounded bound.
10. **After a rebase** onto a main that changed the same test, re-measure
    against the new main, drop commits main already contains, and re-derive
    the commit and PR text from the new base.

## PR description

Derive the description from the final diff, not the issue title. State:

- which drift was removed;
- every functional fix or newly unskipped functional test included with the
  perf coverage;
- any measured-loop or accounting change, including runtime loops or harness
  work that moves published numbers, with the delta for every run type and
  its verified cause;
- whether the perf module/schema entry already existed on main versus being
  added by this PR;
- the isolate model (the table above, as implemented);
- any intentionally unmatched functional tests;
- the schema version change;
- after an axis or module rename, the dashboard aliases that can go (`axis_maps.json`, `report_data.py` in the dashboard repository, not held here);
- split-cost changes and why their build-count estimate changed;
- when rows no longer match the old catalog, that the baseline needs a re-pin;
- the validation actually run, per architecture, and what was not measured
  (for example Blackhole on a Wormhole-only host).

## Do not

- keep a second kernel source for perf;
- add perf-only sweep values, rejections, stimuli or init steps;
- use module globals or exceptions to hide the functional/perf control flow;
- give an isolate a different loop structure, address set or dst index than
  `L1_TO_L1`;
- add redundant setup, clears or per-block inits inside `TILE_LOOP`;
- choose parameter values, or their source, on `LLK_PROFILER`;
- keep a feature branch that no sweep exercises;
- weaken functional assertions;
- narrow the permanent sweep to make a run finish;
- declare success from pytest alone without the plausibility checks.
