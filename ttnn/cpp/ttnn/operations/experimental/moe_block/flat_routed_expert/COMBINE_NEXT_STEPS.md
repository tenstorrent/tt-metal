# Expert + combine (Galaxy): what to try next

Target: `routed_experts_combine` for GLM-5.3 4x4 10K (accumulators on the ports). Numbers below come from the
single-chip pseudo combine (`FLAT_PSEUDO_PORTS`, see `FLAT_GLM16_PERF_WORKLOG.md`), not from a Galaxy run.

## 1. Validate and enable what is on the branch (first Galaxy run)

| Change | Where | Pseudo-combine effect |
|---|---|---|
| Lean hand-off loop (no division per row) | `y_row_major.hpp`, already active | M320 -2.4% |
| Down matmul on the Blackhole row MOP with row-major y | `down_compute.cpp`, default on | M480 -4.3% (64 experts/chip -3.1%) |
| Trailers spread over the 32 y writers | kernel ready; combine host must pass the writer count in hand-off arg 4 (`combine_program.cpp` l1 args) | M320 -4%, M480 -1..-3% |

Run `test_experts_combine_checks` (accuracy, determinism, reroute, perf) against the recorded baselines.

The branch must go in as a whole: commit `a422d59e9ce` (down custom_mm) hangs with row-major y; a later commit fixes
it.

## 2. Same per-row diet in the combine's own kernels

With accumulators on the ports, the port and accumulator roles share the same RISCs, so per-row cost there limits row
throughput. The per-row paths have modulo operations on runtime values:

- `combine_port_writer.cpp`: 482/544 (`sent % NH`), 574 (`% A`), 583 (`% grants_per_source`), 596 (`% dep`)
- `accumulator_reader.cpp`: 321/411 (`% rdep[k]`), 362 (`% QL`), 507/521 (`% grants_per_source`)

First capture NoC event traces on the Galaxy (`TT_METAL_DEVICE_PROFILER_NOC_EVENTS=1`) and analyze them with
`zz_noc_bench/` (`noc_links.py`, `y_spacing.py`, `h_gaps.py`) to see which RISC is busy.

## 3. Destination-ordered rows (routing planner)

Order each expert's rows by destination port, then token (today: token, then source chip). Nothing downstream depends
on the order. Enables:

- stateful NoC writes per destination run: 25 instead of 43 cycles per small write (microbenchmark)
- one landed-counter update and fewer grant checks per run instead of per row
- consecutive packets of a writer on the same route

## 4. Fewer, larger hand-off writes

Small writes cost the sender about 43 cycles each regardless of size. The tile hand-off (whole row tiles to the ports,
untilize on the ports) costs 1-2% instead of 6-8%, but needs idle port TRISCs and port L1, which accumulators on ports
do not have. Use it only where the combine runs with ports apart, together with item 3 (otherwise ports forward
~7/8 of each tile's rows, which costs more than it saves).

## 5. Cross-op

- Preload the first experts' weights during dispatch: -3.4% .. -5.9% upper bound (block-like config).
- Dispatch writes x as bfp8 rows: halves the x DRAM reads.

## Measured, not worth retrying

Hand-off on the down BRISC (also with dynamic NoC), pull grants, staggered writers, bfp8-sized rows alone, a second
command buffer for the hand-off.

## Key facts behind this

- A small NoC write costs the sending RISC ~43 cycles (25 stateful) regardless of size; large writes run at ~60 B/cycle.
- Many-to-few traffic is limited by where dimension-order routes merge (NOC0: X then Y, NOC1: Y then X): the same
  32-to-8 traffic ran at 61 or 174 B/cycle depending on the NoC and receiver arrangement.
- The hand-off cost was the issuing RISC's per-row work, not NoC bandwidth (NoC traces: no saturated link).
