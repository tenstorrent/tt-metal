# Merge-gate test selection from ttsim coverage

The LLK perf merge gate skips the tests in `../perf_merge_gate_drop_<arch>.txt`
(`LLK_PERF_DROP_LIST`, pytest `--drop-list`). A test that is not in the file runs, so new
and renamed tests always run.

## How the drop list is made

1. Run the merge-gate suite (`-m "perf and not accuracy and not nightly"`, non-SoL,
   `LLK_PERF_RUN_TYPES=L1_TO_L1`) on ttsim built with coverage recording
   (`ttsim_coverage.patch` on tenstorrent/ttsim v1.17.0: `libttsim_cov_enable` /
   `libttsim_cov_dump`), with `-p helpers.ttsim_coverage` and
   `LLK_TTSIM_COV_DIR=<dir>`. Compile with `--run-simulator` too, so BRISC is built for ttsim.
   Each kernel launch writes the RISC-V control-flow edges of BRISC and the three TRISCs, the
   Tensix instruction words each thread executed, the config register writes, and the test's
   sweep values.
2. `analyze.py` turns these into items per test: edges as `function@file:line` (from the
   test's own ELFs), instructions decoded with ttsim's ISA table (value fields masked), config
   and SETC16 fields by name (address fields dropped).
3. `select_cover.py --sizes total --kinds EISCOZ` picks the smallest set that keeps every item,
   plus, per code path (module and set of executed functions), the tests with the smallest and
   the largest problem size.
4. `drop_list.py` writes every other test that has coverage.
5. `replay.py` maps the regressed points of past merge-gate reports to today's tests and shows
   which runs the full suite and the kept set flag.
