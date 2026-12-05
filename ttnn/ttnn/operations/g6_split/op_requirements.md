# Operation Requirements: g6_split

## Definition
- **Formula**: `K = max(ceil(N_d / s), 1)`; `out_k[.., i_d, ..] = x[.., k*s + i_d, ..]` for `0 <= i_d < L_k`, where `L_k = s` (k < K-1) and `L_{K-1} = N_d - (K-1)s`. A bit-exact copy with no arithmetic.
- **PyTorch Reference**: `[p.clone() for p in torch.split(x, split_size, dim)]`
- **Import Path**: `from ttnn.operations.g6_split import g6_split`
- **Function Signature**: `g6_split(input_tensor: ttnn.Tensor, split_size: int, dim: int = 0) -> list[ttnn.Tensor]`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes this by updating SUPPORTED.
> **Checkbox protocol**: The implementer marks `[x]` when the refinement is complete and all tests pass. Mark `[~]` when real work landed but at least one named axis value is deferred; the queue treats it as completed and surfaces it as partial. Mark `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, and so on. Never use `Refinement 1.5`, `Refinement 1 (follow-up)` or a fresh number. Put follow-ups immediately after their parent so the queue runs them before later refinements: a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: alignment = tile_aligned only
- **SUPPORTED op-specific axes**: every `dim` in [-4, 3]; every `split_size >= 1` with tile-boundary cuts (shorter last piece included); 1 ≤ K ≤ 256
- **Placement**: DRAM interleaved
- **Cores**: full compute grid. Contiguous flat-page ranges come from `split_work_to_cores(row_wise=True)`: 110 cores on BH for production
- **Compute config**: none (no compute kernel; a data-movement-only op)
- **Golden baseline**: 7 / 7 axis-tagged cells pass, plus 3 regression tests (10/10 per the verifier CLI)
- **Device perf (flagged case)**: about 72.7 µs, roughly 437 GB/s and ≈ 1.17× of the BH theoretical DRAM bound

**Generality queue: empty.** `TARGET − SUPPORTED = ∅` on every axis (dtype, layout and alignment). `feature_spec.py` deliberately limits TARGET to the production config (BB-22), and `INVALID = []`. No generality refinement exists to file. Under the 2:1 cadence, the remaining phases are therefore perf only, on the flagged case.

### [ ] Refinement 1 — Speed up the perf-flagged production split

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` is flagged `attention: PERF FOCUS`. It is x `(1, 1, 32, 248320)` bfloat16 TILE DRAM-interleaved, `split_size = 62080`, `dim = 3`, giving 4 pieces of `(1, 1, 32, 62080)`. Its perf goal is within 1.35× of the hardware bound: 15.89 MB read plus 15.89 MB written once, with a ≈ 62 µs floor at 512 GB/s. The op is already at ≈ 1.17×, so this pass targets what remains of the gap to the bound.

The case is DRAM-bandwidth-bound:
- device time is flat from 44 to 110 cores;
- block and depth co-tunes (bt 8/16/32/64, depth 1/2/3) are flat within noise.

So drop occupancy and block size as levers. Pick from the DRAM-side patterns in `ttnn/ttnn/operations/examples/master.md`:
- **`bank_stagger` / bank affinity.** Note that core start pages already rotate through all 8 banks, because `71 mod 8 = 7`. A plain start-offset stagger (op_design lamp L3) is therefore probably a no-op. Bank-affine assignment, or ordering reads and writes so the concurrent read and write streams hit disjoint banks, is the variant worth measuring. Piece k's write bank is `(p − 4k) mod 8` relative to the read bank, because `1940 mod 8 = 4`.
- **`trid_double_issue`.** Keep reads on the wire across the per-block barrier (op_design lamp L4).
- **Writer-side barrier granularity.** Today the writer issues one `noc_async_writes_flushed` per block.

No SUPPORTED change. The block knobs stay single-source in `plan_work()`.

**Verifier notes**: the only refinement in the queue, because no generality work exists. Expected gain is small (≤ ~7% realistic). The noise band is 2–3% (`eval/prompts/perf_rules.txt`): the three back-to-back calls in `test_g6_split_perf_bench.py` already spread by about 2%. Keep or revert each lever on its own measurement. Use `tests/ttnn/unit_tests/operations/g6_split/test_g6_split_perf_bench.py` under `scripts/run_safe_pytest.sh --profile --no-py-zones` and read DEVICE KERNEL DURATION.

**Done when**: one of these holds:
- **(a)** A lever lands with a device-ns win beyond the 3% noise band on the flagged shape. The flagged case stays bit-exact, the golden suite is green (all 6 loose cases plus the cartesian cell), and the guard set shows no regression. There is one kernel path × TILE × DRAM-interleaved, so the guard set is the flagged shape plus its K = 1 form (`LOOSE_CASES[3]`: `split_size = 248320`), which is the only other > 32-tile cell.
- **(b)** Every lever named above is measured and reverted, with before/after device-ns recorded in `changelog.md`. That establishes the op is at its practical DRAM bound.
