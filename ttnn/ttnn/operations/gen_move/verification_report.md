# Verification Report: gen_move

Op: per-core L1 memmove of an L1 BLOCK_SHARDED bfloat8_b tensor into a freshly allocated tensor of
the same spec (release → allocate → one program, or none at d = 0). One dataflow kernel
(NCRISC/NoC0) on the shard grid, zero CBs, no compute kernel.

## Code Review

Fixed in place:

1. **BB-21 profiler zones were missing.** The design names `G6_MOVE_PLAN` / `G6_MOVE_COPY` /
   `G6_MOVE_BARRIER` zones. The kernel had none, so all of its time would have read as
   un-zoned waiting. Added `DeviceZoneScopedN` zones: `G6_MOVE_PLAN` (derive_move_plan),
   `G6_MOVE_COPY` (the chunk loop), `G6_MOVE_BARRIER` (each inter-chunk barrier, nested in COPY), and
   `G6_MOVE_RETIRE` (the final barrier, which is a blocking wait and so needs its own zone). Checked
   with `TT_METAL_DEVICE_PROFILER=1`: the acceptance suite passes, and `profile_log_device.csv` holds
   all four zones (BARRIER only on overlapping calls). The plain build compiles them out:
   device-ns is unchanged within noise (golden L0 903 → 859 ns).
2. **Duplicate alignment literal.** The kernel hard-coded `16` in a `static_assert` and an
   `ASSERT`, while the host has `L1_ALIGN = 16`. The kernel now uses the hardware's `L1_ALIGNMENT`
   macro and also `static_assert`s that `shard_bytes` is aligned.
3. **Block knob missing from the Python cache key.** `MAX_CHUNK_BYTES` (the block-extent knob)
   becomes a CT arg, but `_cache_key` did not include it. A perf pass that turns the knob at runtime
   would have replayed a stale cached descriptor. It is now part of the key.
4. **The builder is now parameterized (DRY + testability).** Split `build_program(tensor)` into a
   thin wrapper over `build_program_for(shard_bytes, grid, max_chunk_bytes=None)`.
   `effective_max_chunk_bytes` resolves the knob from one place: the explicit argument, else the
   module constant. Removed the unused `shard_bytes_of` import in `gen_move.py`.
5. **Test gap: the ascending (d < 0) branch was never exercised.** The checkout's top-down best-fit
   allocator cannot produce d < 0, so neither the golden suite nor the acceptance test ever ran the
   ascending branch. Small |d| (many chunks) and the `MAX_CHUNK_BYTES` knob were not exercised
   either. Added `test_gen_move_kernel_regimes.py`. It drives the op's own cached program at pinned
   (src, dst) inside a 16-tile-per-core scratch shard and covers 10 cases:
   - d ∈ {−4352, −1088, −7616, +1088, +3264, ±8704}
   - the knob at 1088 B on a disjoint copy, 544 B (sub-tile chunks) and 2176 B

   **Mutation check:** with the copy direction inverted in the kernel, all 7 overlapping cases fail
   and the 3 disjoint ones pass. The test is sensitive to the ordering hazard.

Nothing deferred for architectural reasons.

### Prompt-rule check (`eval/prompts/gen_move.txt` `## Rules`)

| Rule | Status |
|------|--------|
| No unpacker / engine / packer | ✓ no compute kernel; self-aimed NoC read of raw bytes |
| Release before allocate, by the allocator, with the input's spec | ✓ `deallocate(force=True)` then `allocate_tensor_on_device(spec)`; only an `is_allocated()` query between them |
| Overlap: no output byte written before the source bytes it covers are read | ✓ chunk ≤ \|d\|, direction set by the sign of d, barrier per chunk. Verified at d = +4352 (golden) and at d < 0 / small \|d\| (new kernel test) |
| Nothing placed in L1 over released source | ✓ zero CBs, zero scratch (`lowest` setup passes) |
| d = 0 → no program, tensor on that storage | ✓ host returns before `generic_op`; `last_plan()` = `no_program` |
| Own program, no delegated op | ✓ one `generic_op` with the op's own kernel |
| Repeat call with another d is right for the current d | ✓ addresses are raw common RT args, and the generic-op hash covers only `common_runtime_args.size()`, not the values. The `repeat_d` golden case and the acceptance test pass |
| Bytes stay in the core's own L1 | ✓ `UnicastEndpoint` self + `local_addr(src, noc_id)`; 0 DRAM, 0 cross-core |
| Nothing allocated/freed between release and output allocation | ✓ the descriptor is fetched or built before the release |
| Input reports released; no second handle | ✓ `force=True`; raises if still allocated |
| BB-01 one program / BB-03 no in-flight transactions | ✓ / ✓ final `async_read_barrier` (RETIRE) |
| BB-04 kernel-config fit in every build flavour | ✓ plain, `--dev` (implementer) and profiler-zone build (verifier) all launch |
| BB-05 L1 ≤ 1347776 B | ✓ op-owned L1 = 0 B |
| BB-07 no host rebuild, complete cache key | ✓ Python descriptor cache, keyed on shape/dtype/layout/memory_config/page size and now also `MAX_CHUNK_BYTES` |
| BB-08 plan report | ✓ `last_plan()` |
| BB-17 few rectangular core ranges | ✓ the kernel runs on the shard grid = 1 rectangle in production |
| BB-21 zones + role dump | ✓ zones added (fix 1); `core_roles()` |

Soft advisories: none applicable.

## Registry Conformance

- `INPUT_TAGGERS = {}`, `SUPPORTED = {dtype: [bfloat8_b], layout: [TILE]}`, `EXCLUSIONS = []`, and
  `validate()` checks SUPPORTED then EXCLUSIONS (raising `UnsupportedAxisValue` / `ExcludedCell`).
  The structural checks (`RuntimeError` / `ValueError`) run first, and all of `validate()` runs
  before the release. `validate()` is the first line of `gen_move()`. The op file declares no
  `INVALID`.
- No SUPPORTED auto-fixes were needed (`xpass_drift` = 0).
- **INVALID audit** (`feature_spec.py`): `INVALID = []`. This is correct:
  - TARGET has no `ROW_MAJOR` layout, so the canonical bf8b + ROW_MAJOR cell cannot occur.
  - There is no cross-tensor coupling (the op has one tensor).
  - The op is not norm-like.
- **TARGET − SUPPORTED = ∅** on both axes (`dtype`, `layout`). The `xfail_expected` bucket is
  empty, so there is no generality gap to queue (see `op_requirements.md`).

## Design Conformance

- **Algorithm**: matches. `ordered_copy` with chunk = min(MAX_CHUNK_BYTES, |d|, S), descending for
  d > 0 and ascending for d < 0, barrier per chunk when overlapping; `disjoint_copy` is the
  |d| ≥ S specialisation of the same loop; `no_program` on the host.
- **Topology / RISC ownership**: one NCRISC kernel, no CB, no writer, no compute, as designed.
- **Work distribution**: the shard grid (64 cores, 1 rectangle); every core moves its own resident
  shard. The machine is filled exactly as far as the physical shard allows.
- **Blocking-model fidelity**:
  - The block knob `MAX_CHUNK_BYTES` is a single host constant feeding a CT arg. The kernel derives
    the effective chunk, direction and chunk count from it plus the RT addresses, with no duplicate
    literal.
  - The knob is now exercised by the tests (1088 / 544 / 2176 B).
  - The sharded default holds: one block = the whole resident shard, clamped only by the overlap
    mechanism cap.
  - There is no per-unit expression failure: at Phase 0 the disjoint regime is one `async_read` plus
    one barrier. The per-chunk barrier of the overlapping regime is the hazard chain the design
    requires, not a collapsed knob.

## L1 Ledger Audit

- **Currency**: the ledger says zero CBs; the implementation declares `cbs=[]`. ✓ The symbol table
  (`S`, `MAX_CHUNK_BYTES`, `d`, `chunk_bytes`) matches the code (Phase 0 `MAX_CHUNK_BYTES = None` ⇒
  whole shard).
- **Capacity vs live set**: n/a, no buffers. The "phase boundary as storage" anti-pattern was
  avoided by construction: the NoC read lands directly in `dst`.
- **Page format vs DEST width**: n/a (no DEST; raw bfloat8_b bytes).
- **Disjoint lifetime / sharing**: n/a.
- **Bounds / closed form**: the op-owned footprint is `0` B for every shape and every d; `S` is
  bounded by the validated shard spec. ✓
- **Data-movement budget**: 0 DRAM crossings and 0 cross-core bytes; each byte is read once and
  written once in its own L1. This is consistent with the code, and the cheapest split is the one
  implemented. ✓
- **Block-size defaults**: the sharded default held (whole shard, mechanism-capped).
- **Per-core footprint**: `L1_op = 0`. The output's `S` bytes replace the input's released `S`.
  No term scales with any knob.
- **Golden L1 capture**: the peak per-core L1 recorded by the runner (8704 / 17408 / 21760 B) is
  the test's own tensors (x, the helper tensors and the output), not op scratch.

## Precision Baseline

`tests/ttnn/unit_tests/operations/gen_move/test_gen_move_precision_baseline.py`. BB-22 restricts the
suite to c1, so the usual shape sweep is replaced by the four regime-selecting storage setups plus
two shared-exponent-stressing distributions.

| Case (c1 (1,1,2048,256) bf8b) | Regime | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | got/true median (p5/p95) |
|-------------------------------|--------|-----|-------------|--------------|------------------|---------|--------------------------|
| none, randn | no_program (d=0) | 1.0 | 0 | 0 | 0 | 0 | 1.0 (1.0/1.0) |
| above_full, randn | disjoint (d=+8704) | 1.0 | 0 | 0 | 0 | 0 | 1.0 (1.0/1.0) |
| above_half, randn | ordered_up (d=+4352) | 1.0 | 0 | 0 | 0 | 0 | 1.0 (1.0/1.0) |
| lowest, randn | disjoint (d=+8704) | 1.0 | 0 | 0 | 0 | 0 | 1.0 (1.0/1.0) |
| above_half, wide-range (×10^±4) | ordered_up | 1.0 | 0 | 0 | 0 | 0 | 1.0 (1.0/1.0) |
| above_full, uniform [0,100) | disjoint | 1.0 | 0 | 0 | 0 | 0 | 1.0 (1.0/1.0) |

**Assessment**: bit-exact in every regime. The kernel test also shows bit equality for d < 0 and
for small |d|. The golden `test_stored_bytes` falls back to value grading because this ttnn build
exposes no raw host-buffer byte view (`raw_bytes` returns None; probe_001). The values of
whole-tile bfloat8_b moves are bit-exact, and the kernel never touches the tile format.
**Recommended tolerances**: exact (unchanged `helpers.TOLERANCES`).

## Verifier CLI Summary

`eval/eval_test_runner.sh eval/golden_tests/gen_move/` + `eval.verify_supported` (final code):

- supported_pass: 9
- xfail_expected: 0
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0

Unit suite `tests/ttnn/unit_tests/operations/gen_move/`: 49 passed. That is 8 acceptance + 10 kernel
regimes + 6 precision + 25 bench rows; the bench rows act as plain tests outside the eval runner.

## Performance measurement (device-ns, Blackhole, real-time profiler)

Bench: `tests/ttnn/unit_tests/operations/gen_move/perf/test_gen_move_perf_bench.py`, run with
`eval/eval_test_runner.sh` so that `device_kernel_ns` is captured. The op's own cached program runs
at pinned d, on the production grid 8×8 with S = 8704 B. Each case has 5 reps, warm.

| Case | d | Median ns | Range |
|------|---|-----------|-------|
| floor (src == dst: launch + plan, no copy) | 0* | 728 | 709–785 |
| **up_half (perf-flagged regime, golden L0)** | +4352 | **873** | 839–905 |
| up_full (disjoint) | +8704 | 790 | 769–830 |
| down_half | −4352 | 908 | 902–913 |
| up_tile (8 chunks) | +1088 | 1211 | 1199–1255 |

\* The host never launches at d = 0; this row only measures the launch floor of a 64-core
one-kernel program.

Golden rows agree: L0 above_half 859–903 ns and L2 above_full 769–821 ns.

Reading:
- The call is **launch-bound**. About 728 ns of the 873 ns is a 64-core program that does nothing.
- The copy itself costs about 62 ns when disjoint.
- The overlapping regime adds about 85 ns: two serialized chunks, each a full read round trip
  behind a barrier.
- At small |d| the barrier chain dominates: +483 ns at 8 chunks.

The lever that recovers this is pipelining the hazard chain with transaction ids (Refinement 1).
Taking the disjoint time as the practical bound of this case, the flagged case currently sits at
about 1.10× it, inside the lead's 1.35× goal. The remaining headroom is ≈ 85 ns (≈ 10 %).

The incumbent (stock ttnn) baseline is not measured here; the trailing perf pass measures it at
run time per the feature_spec note.

## Recommendations

- **Refinement queue = perf only** (TARGET == SUPPORTED). One perf refinement on the flagged case,
  the trid-pipelined hazard chain (`op_requirements.md`). After it, the call should be within about
  60 ns of the launch floor, and no further device-side perf refinement is justified.
- **Host-side (not device-ns, so not a refinement)**:
  - `ttnn.generic_op` recomputes `compute_program_descriptor_hash` on every call, hashing the kernel
    source path, core ranges and CT args.
  - Setting `ProgramDescriptor.custom_program_hash` from the Python cache key would skip that hash.
    That is a host-latency win for traced/untraced model runs.
  - Worth a measurement in a host-perf pass. It does not move device-ns.
- **Overlap from below** is not buildable through the allocator in this checkout. It is now covered
  at the kernel level by `test_gen_move_kernel_regimes.py`, not only by reading.
- **Raw-byte grading**: `helpers.raw_bytes` returns None in this build, so `test_stored_bytes`
  grades by values. If a byte view becomes available, the shared exponents get checked directly.
  The golden suite owns this, not the op.
