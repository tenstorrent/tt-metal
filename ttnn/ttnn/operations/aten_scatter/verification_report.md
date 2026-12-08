# Verification Report: aten_scatter (Phase 0: `index_copy_rows`)

Board: Blackhole p150b, 11×10 compute grid. Date: 2026-12-04. All device runs through `scripts/run_safe_pytest.sh`
(`--dev` for correctness), `scripts/tt-probe.sh --dev`, or `eval/eval_test_runner.sh`.

## Code Review

Scope read: `aten_scatter.py`, `aten_scatter_program_descriptor.py`, `kernels/index_copy_rows_{args.hpp,reader.cpp,writer.cpp}`,
`op_design.md`, `l1_ledger.md`, the acceptance / perf / trace tests, `eval/prompts/aten_scatter.txt`, and the golden
`feature_spec.py` / `helpers.py` / `test_golden.py` / `test_regression.py`.

**Fixed in place.**

1. **The block partition is defined once on the device side (DRY).** The reader computed each block's extent inline.
   The writer computed it again in its own lambda, and both computed `ceil(core_src_tiles / block_src_tiles)` and the
   band's valid rows (`v_t = min(32, n − 32t)`) separately. The reader's `cb_reserve_back`/`cb_push_back` and the
   writer's `cb_wait_front`/`cb_pop_front` must agree on that partition, so one formula edited without the other
   desyncs the CB (a hang) the moment a refinement turns `block_src_tiles`. These now live in one place,
   `kernels/index_copy_rows_args.hpp` (`num_blocks`, `block_extent`, `band_valid_rows`), and both kernels call them.
2. **The streamed regime's buffer depth is a named knob.** `src_block_depth = 2 if … else 1` had the depth as an
   inline literal in the host derivation. It is now the module constant `STREAMED_SRC_BLOCK_DEPTH = 2`, read at call
   time like `MIN_SRC_TILES_PER_CORE` and `MAX_BLOCK_BYTES`. The design's overlap lamp ("depth 2–3") is now a
   knob-turn, and tests can monkeypatch it. `probes/probe_002.py` turned it to 3 (with `MAX_BLOCK_BYTES` = 3 tiles,
   `MIN_SRC_TILES_PER_CORE` = 8) on the acceptance test's three streamed shapes: all bit-exact. `op_design.md` (Parameters, Buffer-depth knobs, Single sources) and
   `l1_ledger.md` (symbol table, footprint bound) are updated to match.

After both fixes: acceptance 19/19 and precision baseline 5/5 (`--dev`), golden unchanged. Device-ns unchanged
within noise: decode 1599→1566, prefill 2826→2793, chat_turn 2164→2122, scattered_slots 8333→8339.

**Checked and found correct (no change needed).**
- Kernel syntax `void kernel_main()`, includes `api/dataflow/dataflow_api.h`, `TensorAccessor` everywhere (no
  `InterleavedAddrGen`).
- CB sync. `cb_src_block`: one reserve/push of `block_src_tiles` per block (reader) against one wait/pop of the same
  per block (writer). The ragged last block narrows only the reads and writes, never the quantum.
  `cb_index_entries` is writer-only scratch with no push/pop, as designed.
- Contract correctness of the data path:
  - Signed clamp to `[0, H−1]` before any address.
  - Only rows `j < v_t` are addressed, so src padding never reaches x.
  - Index entries `j ≥ e_t` are never read, and face 1's row is read only when `e_t > 16`.
  - The whole-tile test is exactly `v = 32 ∧ p0 % 32 = 0 ∧ p_j = p0 + j`.
  - Runs break at both src and x 16-row halves.
  - `noc_async_writes_flushed()` comes before `cb_pop_front`, and one `noc_async_write_barrier()` closes the kernel.
  - `invalidate_l1_cache()` runs after each index read barrier (Blackhole RISC L1 cache).
- Program cache. The generic_op hash covers kernel core ranges, CT args and CB sizes, not RT values
  (`generic_op_device_operation.cpp:78-139`). Shape scalars and buffer addresses are RT args, so a new index or src on
  the same shapes is a cache hit with fresh args. The two-step decode test and the golden `qwen3_decode` (steps=2)
  confirm it.
- Helper usage. No kernel_lib helper applies. The op is raw partial-tile byte moves that must never pass the
  unpacker/packer. `op_design.md` §"Helpers considered and rejected" covers each candidate. There is no cross-core
  traffic, so the multicast helper does not apply either.
- No broadcast or reduce paths exist, so the broadcast-efficiency checks do not apply.

**Extended probe (a gap found in review).** The acceptance test reaches `rows_src_partition_streamed` only with
`MAX_BLOCK_BYTES` monkeypatched to 3 tiles. `probes/probe_001.py` (`tt-probe.sh --dev`) ran the natural streamed
regime at its real block size, 128 bf16 tiles, with a 512 KiB double-buffered `cb_src_block`. It also ran a wide row
and the face-2 span boundary. Every case was bit-exact on every element:

| Probe | Shape / index | src tiles | Result |
|-------|---------------|-----------|--------|
| streamed, permutation | x (1,8,16384,128), n=16384 random perm (runs of 1) | 16384 | exact |
| streamed, whole tiles | same, arange(16384) | 16384 | exact |
| wide row | x (1,1,64,8192), n=3 | 256 | exact |
| face-2 boundary | x (2,3,96,96), n=17 | 18 | exact |

**Deferred to refinements (architectural only).** None from the code review. Perf headroom found here goes to the
perf refinements (R3, R6, R8 in `op_requirements.md`).

### Prompt rules (`eval/prompts/aten_scatter.txt` § Rules) — all MUST; all hold for Phase 0

| Rule | Status |
|------|--------|
| One program per call, own kernels, no other ttnn op, no host round trip, no intermediate DRAM tensor | ✓ One `ttnn.generic_op` per non-empty call. An empty index dispatches none, which the prompt allows ("an empty index needs none"). |
| Write in place, return x | ✓ `generic_op([index, src, x])` with x last; returns the `x` object |
| Untouched elements keep their bits (NaN payloads, −0.0, subnormals) | ✓ Face-row writes, no read-modify-write, nothing through the unpacker/packer (golden `test_special_values[bfloat16-index_copy_rows]`) |
| Plain values bit-exact | ✓ (precision baseline: 0 bit mismatches on 5 shapes) |
| No race | ✓ Source split, and distinct entries never share 16 B |
| src padding never reaches x; index padding never used as an index; x padding only fill or zero | ✓ (golden `test_padding_never_leaks[index_copy_rows_last_row]`) |
| No write outside x / read outside src and index for any entry | ✓ Clamp before addressing (acceptance `test_out_of_range_entries_stay_inside_x`, guard tensors on both sides unchanged) |
| Second call with the same shapes hits the program cache | ✓ |
| Reductions (float32 accumulation, RNE once, …) | n/a: `reduce` ⊂ {None} in Phase 0. The rule re-arms at R4. |

No soft (prefer/consider/avoid) rules are present, so there are no advisories.

## Registry Conformance

- `INPUT_TAGGERS` has four taggers, verbatim from the prompt and in the prompt's order. Each has the
  `(inputs, axes)` signature.
- `SUPPORTED` declares every axis the kernel gates on: dtype, layout, mode, src_kind, dim_kind, alignment, reduce,
  include_self.
- `EXCLUSIONS = []`.
- `validate()` runs the 13 ValueError contract checks in `op_design.md`'s order, then the per-axis `SUPPORTED` check
  (`UnsupportedAxisValue`), then `EXCLUSIONS` (`ExcludedCell`). The public entry point calls it first.
- The op file does **not** declare `INVALID`.
- No drift fixes were needed: `xpass_drift` and `xfail_wrong_mode` are both 0.

**INVALID audit** (`eval/golden_tests/aten_scatter/feature_spec.py`): `INVALID = [{"reduce": None, "include_self": False}]`.
- It is a canonicalization-only multi-axis entry. Both axes are op arguments, not tensor properties, and
  `include_self` is meaningless without a reduce.
- It shrinks the universe: `validate()` and `axes.classify_call` both tag a plain write `include_self=True`, so the
  cell can never be produced.
- No cross-tensor coupling, and no "not yet supported" entries.
- The canonical bf8b+ROW_MAJOR entry is not needed: neither `bfloat8_b` nor `ROW_MAJOR_LAYOUT` is in `TARGET`.
- The op is not norm-like (no weight axes).

**Well-formed; no change requested.**

## L1 Ledger Audit

- **Ledger currency.** There are two CBs in the code and two rows in the ledger. Size expressions match the
  allocation:
  - `cb_src_block`: `src_block_depth · block_src_tiles · tile_bytes`.
  - `cb_index_entries`: `index_pages · 128 B`, where `128 = 2 · index_face_row_bytes`.

  Per-cell values were re-derived from the host code: decode 4/1/1, prefill 4/1/2, chat 4/1/1, slots 4/1/2. The
  symbol table and footprint bound were updated for `STREAMED_SRC_BLOCK_DEPTH`.
- **Capacity vs live set.**
  - *Over*: `cb_src_block` keeps a whole tile slot for a partial band (`v_t < 32`). This is justified: the DRAM read
    must land at its tile offset mod 64, and the span starts at offset 0. Depth 2 appears only when a next block
    exists, which is a recorded pipelining decision.
  - *Under*: `cb_src_block` spans `src_tile` and its capacity scales with `block_src_tiles`. `cb_index_entries` spans
    the block's bands and scales with `ceil((block_src_tiles + Wt − 1)/Wt)`, capped by `Ht_s`. Neither is a collapsed
    extent.

  No findings.
- **Page format vs DEST.** Not applicable: there is no compute kernel and no DEST. Both pages are dataflow-only
  payloads (raw x.dtype tile bytes, int32 entries).
- **Disjoint lifetime.** The two CBs' lifetimes overlap within a block, and their formats differ. The ledger states
  why they cannot alias. No unjustified pair.
- **Bounds / closed form.** Every capacity symbol (`tile_bytes`, `block_src_tiles`, `src_block_depth`, `index_pages`,
  `MAX_BLOCK_BYTES`, `STREAMED_SRC_BLOCK_DEPTH`) is bounded in the symbol table with its predicate. The op dimension
  `Ht_s` enters only through `min(Ht_s, ·)`. Closed form:
  `L1 ≤ STREAMED_SRC_BLOCK_DEPTH·MAX_BLOCK_BYTES + (MAX_BLOCK_BYTES/tile_bytes + 1)·128 B` (512 KiB + 16.1 KiB at the
  defaults). The natural-streamed probe allocated this worst case and passed.
- **Data-movement budget.**
  - It is present and consistent with the implemented split. Each src valid region crosses DRAM once (partial-band
    padding rows inside one span are counted), each written x row piece once, and x is never read. The index re-read
    (≤ 128 B per band per core) is counted.
  - The cheapest-traffic split (flattened src tiles) is the one implemented. `rows_dest_partition` and `index_mcast`
    are `rejected` regime rows with positive reasons: more index bytes and data-dependent balance; a serial hop on the
    critical path to save ≤ (cores − 1)·128 B.
- **Block-size defaults.**
  - The interleaved default is "spread across the full grid, then the coarsest block". The op departs from it with
    `MIN_SRC_TILES_PER_CORE = 4`, which caps the grid (decode 8 cores, prefill 32). The implementer justified this by
    measurement: decode 1545/1562/1573/1803 ns and prefill 3036/2991/2907/3725 ns at 1/2/4/8 tiles per core. Trace
    time grows with the core count, and the trace gate is the binding one for decode. Within the chosen core count
    the block is the whole assignment (coarsest).
  - The same knob costs the many-run cells. scattered_slots measured 5153 ns at 1 tile per core (32 cores) against
    8361 ns at 4 (8 cores), because it is bound by the per-core face-row write issue rate. **Folded into Refinement 6
    (perf)**, whose scope covers this knob and the writer-issue-rate lamp. It is not a standalone ledger refinement.
- **Per-core footprint.** `src_block_depth·block_src_tiles·tile_bytes` (scales with `block_src_tiles`, i.e. with
  `MAX_BLOCK_BYTES` and the per-core assignment, and with `STREAMED_SRC_BLOCK_DEPTH` in the streamed regime), plus
  `index_pages·128 B` (scales with `block_src_tiles/Wt`, capped by `Ht_s`). Phase 0 golden cells: 8 KiB + 128–256 B
  per core.

## Precision Baseline

`tests/ttnn/unit_tests/operations/aten_scatter/test_aten_scatter_precision_baseline.py` (5/5 pass, `--dev`).
- Values are 3·N(0,1) bfloat16. Metrics are over the written elements. Bit mismatches are counted over the whole of
  x.
- PCC uses `comp_pcc` and abs errors use `comp_allclose`.
- Relative RMS is RMS error over the reference's std, as in `eval/metrics.py`.
- ULP is the distance on the ordered bfloat16 integer line.
- The ratio is `actual / expected` over finite, non-zero reference elements.

| Shape | n | Written elems | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | Bit mismatches (all of x) | Ratio median [p5, p95] |
|-------|---|---------------|-----|-------------|--------------|------------------|---------|---------------------------|------------------------|
| (32,32) dim 0 | 1 | 32 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0 [1.0, 1.0] |
| (1,8,1024,128) dim 2 (qwen3_decode) | 1 | 1,024 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0 [1.0, 1.0] |
| (1,8,256,128) dim −2 (chat_turn, 46..60) | 15 | 15,360 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0 [1.0, 1.0] |
| (2,4,128,64) dim 2 (scattered_slots) | 40 | 20,480 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0 [1.0, 1.0] |
| (1,8,1024,128) dim 2 (qwen3_prefill) | 128 | 131,072 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0 [1.0, 1.0] |

**Assessment.** Exact. A plain write moves bits, and nothing touches the unpacker, packer or DEST. The got/true ratio
is exactly 1.0 everywhere, so there is no scale signature, and the scale-vs-precision triage has nothing to route.
Special bit patterns (NaN payloads, ±inf, −0.0, subnormals) are covered exactly by the golden
`test_special_values[bfloat16-index_copy_rows]` and the acceptance `test_special_values`.

**Recommended tolerances.** Plain writes are exact: every written element has src's bits (a bfloat16 NaN as any NaN)
and every untouched element keeps x's. These are `helpers.check_scatter`'s rules, so the defaults hold. The float
reduction bounds (`helpers` TOLERANCES: `(n−1)·2⁻²³·Σ|t|`, bfloat16 rounded once) re-arm at R4.

## Verifier CLI Summary

Golden suite: `eval/eval_test_runner.sh eval/golden_tests/aten_scatter/ <results>`, then `python3 -m eval.verify_supported`.
The committed artifacts are `ttnn/ttnn/operations/aten_scatter/verifier_report.json` (the default run, L1 capture
on) and `verifier_report_no_l1_capture.json` (the same suite with `EVAL_CAPTURE_L1=0`).

| Category | Default runner (L1 capture ON) | `EVAL_CAPTURE_L1=0` |
|----------|-------------------------------|---------------------|
| supported_pass | 6 | 7 |
| xfail_expected | 36 | 36 |
| invalid_skipped | 0 | 0 |
| supported_fail | **1** — `test_empty_index[index_copy]`, category `other`: `L1ProfilingError: peak_total=0` | 0 |
| xpass_drift | 0 | 0 |
| xfail_wrong_mode | 0 | 0 |
| no_axes_found | 1 — `test_invalid_call_raises_value_error`, **failed**, same `L1ProfilingError` | 1 (passed) |
| Runner | 6/44 passed, 2 failed | 8/44 passed, 0 failed |

**The one `supported_fail` is an eval-harness artifact, not an op defect.**
- `eval_test_runner.sh` turns on `EVAL_CAPTURE_L1=1` by default (eval submodule `3fc744fa`, "Capture per-test L1 usage
  on graded eval runs").
- `eval/l1_profiling.capture_for_item` raises `L1ProfilingError` whenever the test's graph capture shows a peak L1 of
  0 bytes.
- Two Phase 0 gate items correctly allocate no L1:
  - `test_empty_index[index_copy]`: an empty index is a no-op that dispatches nothing. The prompt says "one program
    per call (none for an empty index)", and the op design says the same.
  - `test_invalid_call_raises_value_error`: every call raises `ValueError` in `validate()` before any program is
    built.
- Both pass with the capture off (second column), and both pass under `run_safe_pytest.sh`.
- I did not "fix" this in the op. A dummy program for the empty index would contradict the spec and would exist only
  to feed the instrument. The contract test cannot allocate L1 for any op, because no op dispatches on a malformed
  call.
- **Action for the harness owners:** have `capture_for_item` record a null peak (not raise) when the test dispatched
  no program, or exempt these items.
- Until then, every refinement will see these two items plus the R2/R4 empty-index items
  (`test_empty_index[scatter_value]`, `[scatter_add]`) fail under the default runner. `op_requirements.md` tells
  implementers to confirm them with `EVAL_CAPTURE_L1=0`.

The 36 `xfail_expected` items map one-to-one onto Refinements 1, 2, 4, 5 and 7 in `op_requirements.md`
(3 + 9 + 5 + 3 + 16 = 36). The queue has no gap.

### Performance at Phase 0 (measured here, Tracy op CSV `DEVICE KERNEL DURATION`, one fresh run)

| Cell | Tiles (perf_rules) | Cores | Device ns | Trace / call | Prompt gate | Floor (prompt) |
|------|--------------------|-------|-----------|--------------|-------------|----------------|
| qwen3_decode | 1024 | 8 | 1566 | 1.94 µs | ≤ 2.5 µs device, ≤ 3.0 µs trace ✓ | 1.44 µs / 1.80 µs on 8 cores; 1.23 µs on 32 |
| qwen3_prefill | 1024 | 32 | 2793 | 3.32 µs | ≤ 4.0 µs device ✓ | 3.00 µs (32 cores), 2.69 µs (110) |
| chat_turn | 256 | 8 | 2122 | — | report only (stock 454.3 µs) | — |
| scattered_slots | 64 | 8 | 8339 | — | none | 5153 ns measured at 32 cores (grid lamp) |

## Recommendations

- **Queue order** (`op_requirements.md`):
  - R1 (index_copy cols + outer) and R2 (scatter + value) land the full contract of perf target 1, `topp_mask`:
    bf16, TILE, scatter, tensor, cols, tile_aligned.
  - R3 is that perf slot (≤ 100 µs gate).
  - R4 (reductions, a scheme-change) and R5 (non_aligned) come next, hardest first.
  - R6 is perf on the KV-cache write path.
  - R7 (float32 / int32) comes last among the generality refinements. It is the cheapest axis, and it extends every
    path the earlier refinements built.
  - R8 is perf (top-p stretch).
- **Rectangle rule.** The prompt states that SUPPORTED is a rectangle: each new value must work with every value
  already supported. The golden cases are a sparse sample of that rectangle. Each refinement must claim, and should
  spot-test, the combinations the cases skip, e.g. a value src on cols/outer, or a reduce on cols/outer and with a
  value.
- **Paths that already pass must not slow down** (prompt). Every refinement that adds a variant should re-measure
  qwen3_decode, qwen3_prefill and chat_turn device-ns against the table above.
- **Sparse long-row scatters** (rep_penalty_mask, rep_penalty_scores: 128 entries into one 4748-tile row; suppress_tokens,
  one_hot): R2's destination-owned scheme must not make these pay for the whole row. Owners should read-modify-write
  only the touched face rows or tiles. This is recorded in R2's notes, so the topp_mask-shaped routing does not
  become the only regime.
- **L1 / memory pressure:** none at Phase 0. The worst case is ≤ 528 KiB per core, in the streamed regime.
- **Numerical precision:** nothing to act on in Phase 0. The reduction precision contract (float32 accumulation,
  never a bfloat16 accumulator or the matrix unit's 19-bit source registers, round once RNE, int32 wrap) is a MUST
  rule and belongs to R4.
