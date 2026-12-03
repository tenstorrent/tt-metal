# lean_tiny: cut the fixed per-core chain of cores that move only a few pages

Board: Blackhole p150b, 1350 MHz, 110 workers, chip 0. Metric: DEVICE KERNEL DURATION, median of launches 2..12.

## What it is
`exp/` is a copy of the op (HEAD 0a25a44dfe3) with env knobs; the reader/writer kernels are untouched.
`diff_vs_op.patch` is the exact diff against the real op.

- `G6L_WHOLE=1`: whole_page routing (a TILE slice whose row and column begins are tile-aligned is a page_copy of
  whole tiles; narrow last columns and short last rows land in output padding). Lean needs it for the A cells.
- `G6L_LEAN=<mode>`: cores holding <= `G6L_LEAN_MAX` (8) pages of a page_copy / stick_copy program (interleaved,
  host-list begins) run ONE kernel `kernels/g6_slice_lean.cpp`: issue reads -> read barrier -> [stick realign]
  -> issue writes -> write barrier. No CB handshake and no second kernel. Modes: nc0/nc1/br0/br1 (RISC/NoC),
  dyn (NCRISC, DM_DYNAMIC_NOC, reads NoC0 and writes NoC1), auto (<= 2 cores: nc0, else dyn).
- `G6L_L1OWN=out|in`: for L1-interleaved cells, each page runs on the core that owns its output page (out: the read
  lands straight in the output page, no write) or its input page (in: no read). Bank->core table from
  `ttnn._ttnn.reports.get_buffer_pages`, built once per device on the host.
- `G6L_STREAM=1`: multi-page lean cores write page k when its read lands (per-page transaction ids).
- `G6L_RAW=1`: hand-written bank address math instead of TensorAccessor.
- Probe knobs: `G6L_MAX_CORES`, `G6L_CORE_ORDER=edge|edge_spread`, `G6L_CORE_SCAN=1`, kernel define `LEAN_STOP=1..4`.

Recommended: `G6L_WHOLE=1 G6L_LEAN=auto G6L_L1OWN=out` (no stream).

## Reproduce
    export BENCH_OP_MODULE=ttnn.operations.g6_slice.perf_experiments.lean_tiny.exp.g6_slice
    G6L_WHOLE=1 G6L_LEAN=auto G6L_L1OWN=out generated/meta/g6_slice/bench/p1/sweep.sh lean_tiny_x new 1478,1941
    tools/sweep_chunks.sh <stock|whole|lean|dyn|rec> 0..7   # the 552-id domain sweep (tools/chunk*.txt)
    python3 tools/summarize.py <lean|dyn|rec>; python3 tools/compose_auto.py
`tools/` has no `__init__.py`, so `ttnn.operations` never imports it. Do not put scripts with top-level code
next to `__init__.py` files under `perf_experiments/`, because `ttnn.operations` imports every module in the package tree.

## Results
results_{lean,dyn,rec,auto}.json hold per-id numbers (stock, base = current op, whole, variant).
