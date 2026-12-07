---
name: quasar-perf-test
description: Entry point for Quasar LLK perf tests - creating or repairing perf_[op]_quasar.py, wiring PerfConfig, implementing UNPACK_ISOLATE / MATH_ISOLATE / PACK_ISOLATE / SFPU_ISOLATE, choosing PERF_TILE_SIZES or dest-fill matrices, or investigating implausible Quasar perf metrics and dvalid handshakes. Routes to perf-test and its Quasar reference.
user_invocable: true
---

# Quasar Perf Test

Start with `test-development`. If the functional module or sweep is new or
changes, apply `functional-test` and `quasar-test-coverage` before the perf
workflow.

The perf-test contract is the same on every architecture, so it lives in one
skill. For Quasar work:

1. Read `perf-test` (`.claude/skills/perf-test/SKILL.md`) and follow it. It
   covers the shared sweep and runner, the kernel structure, the run-type
   table, source and Dest dvalid accounting, the repair workflow, and
   validation.
2. Read its Quasar reference,
   `.claude/skills/perf-test/references/quasar.md`, for what differs on
   Quasar: the `_PERF_AXES` harness, `PERF_RUN_TYPES_QUASAR`,
   `select_perf_tile_sizes()` and `generate_perf_input_dimensions()`, wait
   masks, `set_up_dest_dvalid_per_thread`, and the known Quasar stand-in
   counts.

Axis, argument and CSV column names: `perf-test`, "Canonical axis names".

Related: `quasar-test-coverage` chooses the functional sweep that perf
inherits; `perf-coverage` compares Quasar test versus perf, and Blackhole
versus Quasar.

For matmul, use the named case sets in
`quasar/test_matmul_quasar.py`; do not recreate their geometry in the perf
module. `matmul` owns real-buffer long K, `math_matmul` owns short-K full and
tiny tiles, and `math_matmul_dest_handoff` owns repeated independent outputs.
See `perf-test/references/quasar.md`, "Matmul", for accounting and strict
Blackhole comparison rules.
