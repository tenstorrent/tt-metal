---
name: perf-coverage
description: Check and fix that LLK test sweeps line up - functional test_*.py versus perf_*.py on one architecture, and Blackhole versus Quasar (or Wormhole versus Blackhole) for functional and perf - using compare_test_and_perf.py. Use when a perf sweep may have drifted from its functional sweep, when narrowing a perf sweep, when running compare_test_and_perf.py --arch / --dir / --cross-arch, when pairing BH and QSR families, unbundling composite parametrize axes, splitting lumped perf wrappers, or equalizing approx_mode / mathop / formats without faking ISA.
user_invocable: true
---

# Perf Coverage

## Goal

Make sweeps comparable, in this priority order:

1. **Same-architecture test versus perf**: the perf sweep is the functional
   sweep, plus measurement axes, minus documented narrowings.
2. **Cross-architecture perf versus perf** and **functional versus
   functional**: shared families and axes use the same names, and the
   remaining differences are real ISA or datapath differences.

Never edit one architecture's sweep only to make another's comparison look
identical. Never invent an axis or op the other ISA cannot run.

Read `test-development` first for the overall test-change workflow. Related:
`functional-test` (author the functional side and classify unmatched
functions), `perf-test` (the one-kernel, one-runner contract this skill
checks), `quasar-test-coverage` (choose the Quasar functional sweep), and
`perf-report` (run a sweep). Cross-architecture specifics are in
[references/bh-vs-qsr.md](references/bh-vs-qsr.md), with a worked example in
[references/bh-vs-qsr-binary-sfpu.md](references/bh-vs-qsr-binary-sfpu.md).

## How the comparer works

Script: `tests/python_tests/compare_test_and_perf.py`. Run it from
`tests/python_tests` with `tests/.venv` active (created by
`tests/setup_external_testing_env.sh`; a git worktree has none, so use the
main checkout's). It reads `@parametrize`; it does not run tests or touch a
device. It cannot see values set inside a test body, runtimes, or run types
fixed inside a `PerfConfig` call: read the code for those (`perf-test`,
"Inventory the drift").

**Pairing**

- Same-architecture files: `test_<op>.py` with `perf_<op>.py`. Quasar files
  are in `quasar/` and end in `_quasar.py`.
- Cross-architecture files: `--cross-arch LEFT RIGHT --kind perf` or
  `--kind func`. Quasar stems drop a trailing `_quasar`. Wormhole and
  Blackhole share files, which are imported once per `CHIP_ARCH`.
- Functions: strip `test_perf_`, `perf_test_`, `test_` or `perf_`, then a
  trailing `_quasar` and `_perf` or `_test`. One lumped wrapper cannot pair
  with several functional families; split it. When BH has `_float` and `_int` functions and Quasar has one, split
  the Quasar perf function on `input_format.is_integer()` instead of adding an
  exception (`perf_transpose_dest_quasar.py`, `perf_unpack_tilize_quasar.py`).
  A Quasar module whose name differs from the WH/BH one is renamed to match
  (`perf_sfpu_where_quasar.py` became `perf_sfpu_ternary_quasar.py`); keep the
  catalog entry in `helpers/perf/test_schemas.py` and its `test_name_aliases`
  in step, and the sibling `test_<op>_quasar.py` must have the same stem,
  because the schema gate derives columns through it. A functional-only
  Quasar module follows the same rule, and its functions take the name of the
  WH/BH family they drive (`test_reduce_block_max_row_quasar.py` became
  `test_reduce_block_max_quasar.py` with `test_reduce_block_max_runtime_quasar`,
  so its later perf twin `perf_reduce_block_max_quasar.py` paired with
  `perf_reduce_block_max.py` without a rename).
- Name a new Quasar-only function (no WH/BH ISA path) with a trailing
  `_quasar`, not an infix: `test_perf_reduce_mxfp4_2x_gapool_quasar`
  normalizes to `reduce_mxfp4_2x_gapool`, and the cross-arch comparer reports
  it under "unmatched - no counterpart found", which is expected for it.
  Some older functions still use the infix (`test_reduce_quasar_dest_depth`,
  `test_matmul_custom_no_mop_quasar_float32`); they are left as they are.
  A function rename keeps the module's catalog entry, `test_name_aliases` and
  split costs (all keyed by module); prove the collected ids differ only in
  the renamed token (`perf-test`, "Renames").
- `CROSS_ARCH_FUNCTION_EXCEPTIONS` pairs a function that lives in a different
  module on the other side. Use it only for that. Two modules of one op whose
  stems differ (`pack_dest_bank` against `pack_l1_acc`) are a naming bug: rename
  the module (`perf-test`, "Renames").
- A same-architecture `perf_<stem>.py` with no `test_<stem>.py`, whose
  measured program lives only in `test_<different_stem>.py`, is a naming
  defect, not a comparer exception. Split or rename the functional module so
  directory discovery pairs it. Importing a shared runner or helper from
  another module is fine when the same-stem functional module exists.
- An explicitly named `perf_<op>_phases.py` phase microbenchmark is outside
  functional/perf comparison. List it as intentionally perf-only; do not add
  a fake functional file or patch discovery to hide it.
- `perf_block_max8.py` is the concrete paired module;
  `perf_block_max8_phases.py` is its intentionally unmatched phase benchmark.

**Axes**

- Verdicts are per axis value set, not per combination. Yes+No on both sides
  is `identical` even if one side uses Yes for one op only.
- Flattening does not rename axes. A dataclass on axis `formats` becomes
  `formats.input`; the same fields packed into a bundled axis (as the Quasar
  SFPU `formats_dest_acc` axis was before it was unbundled) become
  `formats_dest_acc.formats.input` and never meet. Tuples flatten to type
  names (`str`, `MathOperation`), which collide across ops. Unbundle the test
  axes; do not special-case a dataclass in the comparer.
- The comparer joins axes by exact name; `AXIS_ALIASES` is empty (a spelling
  mismatch is fixed in the test, see the table below). It splits a tuple axis whose name is exactly
  the other side's axes (`dest_sync_dest_acc`) when each slot has the same
  type. It does not read schema `aliases`; those serve the perf gate
  (`perf-regression-check`).
- Ignored: only the measurement axes `run_types`, `loop_factor`,
  `iterations`, `is_perf`. Everything else is coverage.

**Import.** `--arch` sets one `CHIP_ARCH`. `--cross-arch` sets it per side
and reloads already-imported modules. Pass Quasar paths as
`quasar/test_*_quasar.py`. A mixed `test_` plus `perf_` pair under
`--cross-arch` is an error; compare those with `--arch`.

## Same-architecture workflow

1. Run the comparer for the pair (commands below), once per architecture the
   test runs on: Wormhole and Blackhole import the same file differently.
2. Classify each difference:

   | Class | Example | Action |
   |---|---|---|
   | Perf-only value or axis | perf sweeps a format functional lacks | remove it from perf, or add it to functional with a golden |
   | Functional-only value | perf has no tilize | share the sweep (`perf-test`, "Python") |
   | Functional-only axis that changes the MOP | `num_faces` swept only in functional | share it; perf must measure each MOP functional checks |
   | Perf-only packaging | a shared sweep multiplied by the run types is too big | narrow in the perf module, as below |
   | Same axis, different spelling | `math_op` against `mathop`, `reduce_pool` against `pool_type` | rename in the test (`perf-test`, "Canonical axis names"); never alias in the comparer |
   | Documented perf generator | Quasar `PERF_TILE_SIZES`, `DestSync.Half`; Blackhole fast untilize `DestSync.Half` | keep; it is the architecture's documented narrowing |
   | Functional-only axis | `runtime(...)` axes such as `tile_indices`, edge stimuli | keep; not a separate MOP. `runtime()` drops the axis from the compile key, so never wrap a value that reaches a template (a scalar or alpha emitted as a compile-time constant): its variants would share one ELF |

3. Fix the tests, not the comparer, and rerun until only expected
   differences remain.

### Perf-only packaging

A functional sweep shared into perf is multiplied by the run-type count. To
keep a point functional-only, copy the sweep in the perf module and narrow
that axis. Do not edit the functional sweep:

```python
_FLOAT_PERF_SWEEP = {
    **_func.FLOAT_SWEEP,
    "approx_mode": _perf_approx_modes,  # Yes/No only where the kernel reads it
}
```

A keyword after `**FLOAT_SWEEP` for a key the dict already holds raises
`TypeError`; replace the key in a copy instead. Do not add a declared-count
assertion. Pin a perf axis that the kernel ignores (for example
`approx_mode=No` for kernels that never read it) instead of multiplying
builds by it.

### Unbundling an existing generator

A generator that returns a list of tuples becomes flat axes with
`helpers.param_config.flat_axes(names, combinations)`:
`@parametrize(**flat_axes(NAMES, COMBOS))`. The cross product equals the
original list as a set of cases; the order can differ, because cases are grouped
by first-seen value. Columns wrapped in `runtime()` stay runtime-only. Prefer a
callable axis (`dest_acc=lambda formats: ...`) when the dependency is simple.

## Commands

```bash
cd tests/python_tests && source ../.venv/bin/activate   # or the main checkout's tests/.venv

# Same architecture, one pair
python3 compare_test_and_perf.py --arch wormhole  test_<op>.py perf_<op>.py
python3 compare_test_and_perf.py --arch blackhole test_<op>.py perf_<op>.py
python3 compare_test_and_perf.py --arch quasar \
  quasar/test_<op>_quasar.py quasar/perf_<op>_quasar.py

# Same architecture, whole folder
python3 compare_test_and_perf.py --arch blackhole
python3 compare_test_and_perf.py --dir quasar --arch quasar

# Cross architecture
python3 compare_test_and_perf.py --cross-arch blackhole quasar --kind perf
python3 compare_test_and_perf.py --cross-arch blackhole quasar --kind func
python3 compare_test_and_perf.py --cross-arch wormhole blackhole --kind func

# Which values keep each side's rows unmatched, per blocker axis
python3 compare_test_and_perf.py --cross-arch blackhole quasar --kind perf --blockers-detail
```

Without a device, the test modules import `ttexalens` and fail with
`cannot import name 'CallstackEntry'` under a stale system Python. Use
`tests/.venv/bin/python` with `LLK_HARDWARE_FREE=1`.

Reading `blockers`: a number is how many unmatched configurations would pair up
if that one axis were ignored. Sort the values from `--blockers-detail` into
sweep-list choices (fixable) and ISA differences. WH/BH `Bfp4_b`/`Bfp8_b`/`Fp8`
against Quasar `Mx*`/`Int4` is an ISA difference, not a gap: do not edit a
sweep to hide it. Blocker counts overlap across axes, so do not sum them.

## Reading a report

- `[=]` identical value set
- `[~]` one side is a subset
- `[x]` both sides have the axis, and the sets differ
- `[T]` / `[P]` functional-only or perf-only, on a same-architecture compare
- `[B]` / `[Q]` / `[W]` one architecture only, on a cross-architecture compare
- `[i]` ignored measurement axis

Success for test versus perf: every coverage axis identical, except named
functional-only axes and the architecture's documented perf narrowing.

Success across architectures: shared packaging axes identical or an honest
subset, and every remaining difference named as ISA or datapath in the PR.

## After sweep edits

A sweep edit can change CSV columns. Run the host-only suite, which includes
the schema header gate: `tests/run_hardware_free.sh`. Bump the schema version
only when columns change ([perf-facts](../perf-test/references/perf-facts.md),
"Accounting").

## Do not

- patch `compare_test_and_perf.py` to hide a packaging difference;
- take the Cartesian product of format, `dest_acc` or `approx_mode` values
  the kernel cannot run together;
- override a shared sweep with a keyword after `**SWEEP` (`TypeError`);
- shrink both sides to their intersection just to print `identical`;
- declare success from a green report after dropping real ops.
