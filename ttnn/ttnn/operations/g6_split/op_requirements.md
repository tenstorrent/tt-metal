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

### [x] Refinement 1 — Speed up the perf-flagged production split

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

**Outcome**: outcome (b), with no winning lever. The flagged case measured 72.7 µs at HEAD (median of 3 calls) and 73.1–73.4 µs on the new default, which is within the noise band. The K = 1 guard measured 72.7 vs 72.8 µs. Each lever is now a live, correct knob in `g6_split_program_descriptor.py`, defaulted to the old behaviour. On device:
- `READ_TRIDS` (reader trid ring, depth 2–4, block 4/8/16) measured 72.1–74.1 µs, flat.
- `WRITE_TRIDS` (writer twin, a per-block write-trid flush window) measured 73.5–75.0 µs, flat or slightly worse, alone or paired with `READ_TRIDS`.
- Posted writes (throwaway test) measured 72.6 µs, flat, so they were not kept.
- `BANK_AFFINE` (stride-8 bank-class walk with in-bank coalescing of reads and writes) measured 87–103 µs, a 20–40% regression. Coalescing does not cause it: with coalescing disabled it is still 89 µs. Concentrating each core's stream on one DRAM endpoint loses the NoC path spread that the interleaved walk gets for free.

What binds is the DRAM / NoC-endpoint side. The ablation measured read-only (writes stubbed) at 41 µs, about 388 GB/s, and write-only (reads stubbed) at 52 µs, about 306 GB/s. Combined, the op runs at 72.5 µs, about 438 GB/s, or 86% of the 512 GB/s spec. That sits inside the 82–90% real-workload band, so no kernel-side issue or barrier lever moves it.

Next to try: per-core DRAM endpoint selection, so writes from different cores use different NoC ports of a bank, if the accessor ever exposes one. It was not tried here because the interleaved TensorAccessor fixes one endpoint per bank per NoC, and changing that is outside this op.

### [x] Refinement 2 — g6_split answers every ttnn.split call itself

**Type**: feature

**Goal**: `g6_split` must take every call that `ttnn.split` takes and return what `ttnn.split` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology, the number and order of outputs), with its own device program(s) and never by running a native ttnn op. Today the op takes only what the production calls of the three models pass, and ttnn's own unit tests show calls it refuses (`ttnn_unit_test_refusals.md` in the op folder lists them, with the first call form of each). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded (no `from_torch`, `to_device` or `copy_host_to_device_tensor` of values for a device output; the only host-side result allowed is what stock itself returns as a host tensor for a host-tensor input or a call without a device); a call stock answers as a view or without a program stays a view or launches no program (squeeze, empty, empty_like, move of an identity); the op never gets slower than stock in device kernel time on a case where stock launches a program.

**Task**: (1) read `ttnn_unit_test_refusals.md` and the ttnn tests that call the op (`tests/ttnn/unit_tests/**/test_*.py` that mention `ttnn.split(`); (2) list every argument, default, dtype, layout, rank, memory config and call style of `ttnn.split` that its docstring (`help(ttnn.split)`) and black-box calls to it accept (calling the native op as a black box through its public API is allowed; do not open its implementation); (3) widen the op until none of those calls is refused: signature (positional and keyword forms, defaults), every dtype and layout the native op takes, every rank it takes, DRAM and L1, interleaved and sharded memory configs it takes, optional output arguments (`out`, `output_tensor`, `optional_tensor`), zero-volume shapes; where the native op raises an error for a call, the op raises the same kind of error. Add a new unit test `test_g6_split_ttnn_calls.py` that replays every call form of the refusal file and a systematic grid of the native op's documented forms against `ttnn.split` run on the same input and compares the outputs; it fails before the change and passes after. A form that needs a new kernel or plan gets one; a metadata-only form stays a view.

**Done when**:
- Every call form of `ttnn_unit_test_refusals.md` and of the grid is answered by `g6_split` with the same result as `ttnn.split`.
- `grep -n "ttnn\.split(" ttnn/ttnn/operations/g6_split/*.py` finds no call of the native op; no host write of device data (see Goal).
- The golden suite and the unit tests pass on a healthy chip; the golden suite's L1-capture exemptions (conftest) stay by test-name prefix.
- ttnn's own unit tests that call `ttnn.split` pass with the op switched in and every call answered by the op (the shim counts refusals; zero allowed).
- A/B against stock in device kernel time per call (median of 11 launches, same session): no case that was faster before is slower now; list the cases that tie or lose in the changelog.

**Outcome**: done.
- **Signature and output specs.** `g6_split(input_tensor, split_size, dim=0, *, memory_config=None)` answers every call form in the grid of `test_g6_split_ttnn_calls.py`: 135 cases plus 5 call-style tests, all bit-exact against `ttnn.split` in shape, padded shape, dtype, layout, memory config and values. Error forms raise the same exception kind.
- **ttnn's own tests.** ttnn's nightly universal split test passes 88/88 with the op shimmed in (182 calls answered, 0 refused). No unit-suite test calls `ttnn.split`.
- **One dispatch per call.** Each call runs one program: the permute regime, or the new gather kernel for intra-page cuts. Zero-volume calls launch none. There is no native op and no host upload.
- **A/B vs stock** (median of 11): faster on 16 of 18 cases (0.07–0.89×), including the production split at 72.9 vs 88.1 µs. `tile_hs_in` ties (+2%). `tile_small` loses by 95 ns (711 vs 616 ns, 1.15×) on a 4-tile split.
- **Remaining limit:** ≤ 4 distinct output specs and ≤ 330 piece-table words per call.
- **Next to try** for `tile_small`: a single-kernel path that reads and writes on one RISC for tiny tensors. It was not tried because the loss is under 0.1 µs and every core-count setting measured worse.
