# Phase 2f-C — `spl_rfft_r4_compute.cpp` implementation spec (BH)

Prerequisite: Phase 2f-A landed. Phase 2f-B's NUM_TILES=2 reader generalization
is already live (see `spl_r4_reader.cpp:63` — `NUM_TILES ∈ {2, 4}` supported).

Target: a compute kernel that does the r4 butterfly loop (from `spl_r4_compute.cpp`)
for PASS A, followed by the SFPU unscramble (from `spl_rfft_compute.cpp` lines 268-358)
for PASS B.

## File to create

`ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/compute/spl_rfft_r4_compute.cpp`

## Structure

Copy `spl_rfft_compute.cpp` as the starting point, then swap PASS A with the r4
butterfly code from `spl_r4_compute.cpp`. PASS B stays verbatim.

## Section-by-section instructions

### Section 1: Header comment (new file prologue)

Replace the opening comment block (`spl_rfft_compute.cpp:1-61`) with a description
that notes:
- This is the r4 variant of the rfft compute kernel
- PASS A uses r4 butterflies + optional r2 cleanup (from `spl_r4_compute.cpp`)
- PASS B is the SFPU unscramble (same as `spl_rfft_compute.cpp`)
- CB budget: ~42, fits on BH (64 CBs), overflows WH (32 CBs)
- BH-only dispatch

### Section 2: Includes and args (copy from `spl_rfft_compute.cpp:63-71`)

Keep identical. Add `constexpr bool HAS_R2_CLEANUP = (LOG2_N % 2u) != 0u;`
(from `spl_r4_compute.cpp:62`).

### Section 3: Constants

From `spl_r4_compute.cpp:53-85`:
```
constexpr uint32_t kMaxInTileR4Stages = 5u;
constexpr uint32_t IN_TILE_R4_STAGES = ((LOG2_N / 2u) < kMaxInTileR4Stages) ? ...;
constexpr uint32_t CROSS_TILE_R4_STAGES = (LOG2_N / 2u) - IN_TILE_R4_STAGES;
constexpr uint32_t BUTTERFLIES_PER_ROW = IN_TILE_R4_STAGES + CROSS_TILE_R4_STAGES;
constexpr uint32_t R2_CLEANUP_BFLYS_PER_ROW = HAS_R2_CLEANUP ? (NUM_TILES / 2u) : 0u;
```

Note: BUTTERFLIES_PER_ROW meaning is DIFFERENT from the rfft kernel's definition
(r4 counts butterflies in stage units, r2 counts in bfly units). Use new names
or be very careful.

Keep `HALF_TILES` from the rfft kernel (needed for PASS B).

### Section 4: Helper primitives

Two versions exist of `sfpu_binop_push`:
- `spl_r4_compute.cpp:89-114` — single-tile version used by r4
- `spl_rfft_compute.cpp:104-144` — tile-indexed version (needed for PASS B's
   multi-tile Z_K / Z_MK / UNSCR CBs)

**Keep ALL the rfft kernel's primitives** (`sfpu_binop_pack_at`, `sfpu_binop_push_at`,
`sfpu_binop_push`, `cmul_at`, `cmul`, `combine_and_scale_pack_at`). They are strict
supersets of the r4 kernel's primitives.

**Also need** `sfpu_binop_pack_at_slot` from `spl_r4_compute.cpp:118-141` — this
is the absolute-indexed pack used by the r4 butterfly to write Y_OUT slots in
deterministic order (y0, y2, y1, y3). Add it to the new kernel.

### Section 5: Static asserts

```cpp
static_assert(
    NUM_TILES == 2u,
    "spl_rfft_r4_compute Phase 2f-C: supports NUM_TILES=2 (N_logical=4096 rfft, "
    "inner N=2048). N_logical=8192 (NUM_TILES=4) deferred — needs cross-tile r4 "
    "loop restructure in reader.");
static_assert(
    LOG2_N == 11u,
    "spl_rfft_r4_compute Phase 2f-C: supports LOG2_N=11 (inner N=2048 for "
    "rfft N_logical=4096).");
static_assert(HALF_TILES == 1u,
    "spl_rfft_r4_compute Phase 2f-C: supports HALF_TILES=1 (N_logical=4096).");
```

### Section 6: CB declarations in `kernel_main()`

**All r4 butterfly CBs** (from `spl_r4_compute.cpp:199-211`):
```cpp
DataflowBuffer cb_x0_r(dfb::x0_r), cb_x0_i(dfb::x0_i);
DataflowBuffer cb_x1_r(dfb::x1_r), cb_x1_i(dfb::x1_i);
DataflowBuffer cb_x2_r(dfb::x2_r), cb_x2_i(dfb::x2_i);
DataflowBuffer cb_x3_r(dfb::x3_r), cb_x3_i(dfb::x3_i);
DataflowBuffer cb_wh_r(dfb::w_half_r), cb_wh_i(dfb::w_half_i);
DataflowBuffer cb_wq_r(dfb::w_quarter_r), cb_wq_i(dfb::w_quarter_i);
DataflowBuffer cb_wn_r(dfb::w_q_nj_r), cb_wn_i(dfb::w_q_nj_i);
DataflowBuffer cb_y_r(dfb::y_out_r), cb_y_i(dfb::y_out_i);
DataflowBuffer cb_a1_r(dfb::a1_r), cb_a1_i(dfb::a1_i);
DataflowBuffer cb_b1_r(dfb::b1_r), cb_b1_i(dfb::b1_i);
DataflowBuffer cb_c1_r(dfb::c1_r), cb_c1_i(dfb::c1_i);
DataflowBuffer cb_d1_r(dfb::d1_r), cb_d1_i(dfb::d1_i);
DataflowBuffer cb_tw_r(dfb::tw_r), cb_tw_i(dfb::tw_i);
```

**All PASS B CBs** (from `spl_rfft_compute.cpp:210-221`):
```cpp
DataflowBuffer cb_z_k_r(dfb::z_k_r);
// ... z_k_i, z_mk_r, z_mk_i, outer_tw_r, outer_tw_i, const_half, int_a_r, ...
```

The two sets don't overlap. On BH (64 CBs) all declarations fit.

### Section 7: Per-row structure

```cpp
for (uint32_t row = 0; row < batch_per_core; ++row) {
    // ── PASS A: r4 butterfly loop ──
    // Copy verbatim from spl_r4_compute.cpp:216-294 (the main r4 loop body).

    // ── PASS A.5: r2 cleanup butterflies (NUM_TILES/2 = 1 at N=2048) ──
    // Copy verbatim from spl_r4_compute.cpp:300-330 (the HAS_R2_CLEANUP block).

    // ── PASS B: SFPU unscramble ──
    // Copy verbatim from spl_rfft_compute.cpp:268-364 (from cb_z_k_r.wait_front
    // through the final cb_z_mk_i.pop_front(HALF_TILES)).
}
```

## CRITICAL compatibility question: where does PASS A output land?

**This is the one real engineering decision in 2f-C.**

- `spl_r4_compute.cpp` writes butterfly outputs to `dfb::y_out_r/i` (4-slot CB
  per butterfly; 2-slot per r2 cleanup butterfly).
- `spl_rfft_compute.cpp` writes butterfly outputs to `dfb::out0_r/i` and
  `dfb::out1_r/i` (single-tile, pair per butterfly).

The **rfft WRITER** (`spl_writer_rfft.cpp`) reads from OUT0/OUT1 and uses them
to build Z_K/Z_MK via integer memcpy. If PASS A now writes to Y_OUT instead,
the writer must be changed accordingly.

**This means Phase 2f-D (reader/writer) is NOT independent of 2f-C.** The writer
contract changes.

### Option A (recommended): Writer reads Y_OUT

Create `spl_writer_rfft_r4.cpp` that:
1. Waits on Y_OUT (4 slots per r4 butterfly, 2 slots per r2 cleanup).
2. Does the same integer memcpy → Z_K/Z_MK logic as the r2 writer, but reads
   from Y_OUT instead of OUT0/OUT1.
3. Keeps the same Z_K/Z_MK output contract so PASS B sees identical inputs.

### Option B (if A proves complex): intermediate copy

Add a tiny compute-side "repack" step at end of PASS A that copies
Y_OUT[0..3] → OUT0, OUT1 pairs. Costs extra SFPU time but keeps the writer
untouched.

**Recommend Option A.** Clean, no perf hit, matches the r4 complex-FFT
factory's design where downstream kernels learn to consume Y_OUT.

## Testability

After 2f-C compiles (regardless of whether it runs):
- The existing `spl_rfft_compute.cpp` should NOT be touched.
- Dispatch gate (2f-E) will route only the BH-N_logical=4096 case to the new
  kernel. WH + all other sizes continue through the old kernel.
- Regression gate: `test_rfft_matches_torch[N=4096]` on BH should pass with
  the new kernel, and on WH should still pass with the old kernel.

## Scope estimate

- Section 1-6 (new file skeleton): 1-2 hrs
- Section 7 (stitching PASS A + B + cleanup): 2-3 hrs
- Writer adaptation (Option A, Phase 2f-D): 3-4 hrs
- Factory + dispatch (Phase 2f-E): 2-3 hrs
- Debug + correctness + perf (Phase 2f-F): 4-8 hrs

**Total: 12-20 hrs = 2-3 days of focused BH work.**

## Hand-off for Claude Code or next session

1. Read this spec top to bottom.
2. Read `spl_r4_compute.cpp` entirely (375 lines).
3. Read `spl_rfft_compute.cpp` entirely (370 lines).
4. Create `spl_rfft_r4_compute.cpp` following Sections 1-7.
5. Create `spl_writer_rfft_r4.cpp` following Option A in the compatibility section.
6. Add `single_pass_large_rfft_r4_factory.cpp` (parallel to the existing rfft
   factory, parallel to `single_pass_large_r4_factory.cpp`).
7. Wire the dispatch gate in `rfft_device_operation.cpp` for BH only.
8. Build with `./build_metal.sh` (not `cmake --build --target ttnn` — see
   notes/12 for why).
9. Run `TT_FFT_USE_RFFT_R4=1 pytest tests/.../test_rfft_matches_torch.py -k 4096 -v`
10. If pass, run `pytest tests/.../test_rfft2d_perf_cryoem -v` and record ms.

Target: **~25-30 ms** at 4096² 2-D on BH (vs current 61 ms).
