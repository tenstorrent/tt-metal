# whole_page (perf experiment, g6_slice)

Idea: a 16/32-bit TILE selection whose row AND column begins are tile-aligned moves whole input tiles
(page_copy) instead of (a) row_runs face-row runs for a partial last tile row, and (b) LEFT_HALF_LAST_COL
half-tile runs for a narrow (<= 16 col) last tile column. Padding rows/cols land in output padding.

- `exp/` : private copy of the op (kernels unchanged). Diff vs the real op: `whole_page.diff`.
- Knobs: env G6_WP_ROWS / G6_WP_COL (0/1), G6_WP_GUARD (0 = unguarded). Default = guarded a+b.
- Timing: `BENCH_OP_MODULE=ttnn.operations.g6_slice.perf_experiments.whole_page.exp.g6_slice \
  generated/meta/g6_slice/bench/p1/sweep.sh <tag> new <ids>`; sweeps tagged `whole_page_*` in that folder.
- `sets.json`: affected production ids (a: row offset 0 + partial last tile row; b: narrow last col).
- `results/whole_page_results.json`: per id stock / base / a-only / b-only / a+b (unguarded) / guarded.
- `results/*.py`: analysis (run from the tt-metal root; not imported by ttnn: results/ has no __init__).

Outcome: unguarded, (a)/(b) win 25-50 % on latency-bound cells but lose up to 2x on DRAM-bound cells
whose padding bytes dominate (W=12 x 1152 pages, H=1 x 1940 pages). Guard = extra bytes moved
<= max(192 KiB, 1/32 of the program's bytes) on DRAM, <= 512 KiB on L1 interleaved, always on width-sharded.
