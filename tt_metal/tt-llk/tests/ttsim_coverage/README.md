# Merge-gate test selection from ttsim coverage

The LLK perf merge gate skips the parameter values that
`../python_tests/helpers/perf_merge_gate_skip.py` lists per architecture and test function
(`LLK_PERF_MERGE_GATE_SUBSET=true`, pytest `--merge-gate-subset`). Values and test functions
that are not listed run, so new tests and new parameter values always run.

## How the skip rule is made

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
3. `skip_rule.py --arch <arch> items.jsonl.gz full_nodes.txt` writes the rule for one
   architecture. Per test function it drops parameter values, the one that removes the most
   tests first, while the remaining tests keep every item of the function, plus, per code path
   (module and set of executed functions), the tests with the smallest and the largest problem
   size (`select_cover.py --sizes total`). `GROUPS` in the module makes some axes act as one
   axis of tuples (`test_perf_math_matmul`: shape, data format). Format the module with black.
4. `select_cover.py --eval kept.txt` shows the share of the items a node list keeps.
5. `replay.py` maps the regressed points of past merge-gate reports to today's tests and shows
   which runs the full suite and the kept set flag.
