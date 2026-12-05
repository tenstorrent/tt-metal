# Quasar simulator benchmark for tilize, untilize, tiled reshape and slice

`bench_tm_ops_sim.py` runs each manifest case in its own process on a Quasar simulator, reads the device
profiler after every op, checks the output bit for bit against PyTorch, and writes one TSV row per (shape, run).
It exits 2 if any row was not exact and 3 if a case crashed, timed out or gave no kernel measurement, so it doubles
as a regression check for the Quasar-only kernels of these ops. A failed case contributes no rows, and its log is
named on stderr.

Run it from the tt-metal root with the tree built and its venv active:

    python tests/ttnn/nightly/unit_tests/operations/experimental/quasar/perf/bench_tm_ops_sim.py \
        --sim-dir ~/sim/qsr --manifest tests/ttnn/nightly/unit_tests/operations/experimental/quasar/perf/manifest_tm_ops.json \
        --out results.tsv

`--sim-dir` holds `libttsim.so` and the SoC descriptor as `soc_descriptor.yaml` (see the ttsim README for the
Quasar setup). `manifest_tm_ops.json` carries the 14 shapes the Quasar changes were measured with, and for each
case the data types it is valid for. Two options choose what runs, so no shape is listed twice:

- `--dtypes` picks the data types: `bfloat16` by default, which is the short run (about 4 minutes on the
  performance simulator), a comma list such as `bfloat16,float32`, or `all`.
- `--memcfg` picks where the tensors live: `DRAM` by default, `L1`, or `DRAM,L1` for both.
- `--list` prints the cases the options select without running them.

`--dtypes all --memcfg DRAM,L1` is the full run. The tilize and untilize cases do not list `uint8`: on Quasar
those two ops return wrong data for uint8 with or without the changes measured here (issue #62255), and a run
that included them could never pass.

TSV columns: `span_cycles` is the program span from the first kernel start to the last kernel end anywhere on the
grid, in simulator cycles; `busiest_cluster_span_cycles` is the longest span of a single cluster, first kernel
start to last kernel end on that cluster, and `start_spread_cycles` is the time between the first and the last
cluster's start. The host starts the clusters one by one under slow dispatch, so when the spread is large
`span_cycles` mostly measures the launch; compare ops by `busiest_cluster_span_cycles`, and read it knowing that
clusters which started late shared the memory links with fewer neighbours.
`cyc_per_tile_per_cluster` is span times active clusters over output tiles;
`lifetime_by_risc` is each RISC's kernel lifetime as a fraction of the span, waits included, which says which
harts finished early and nothing about how busy one was; `exact` is true when the output has the reference's
shape and bytes, so +0 and -0 differ. Run 0 carries cold
caches and compiles; report run 1. `zones_report.py` prints per-zone statistics from a profiler CSV.
