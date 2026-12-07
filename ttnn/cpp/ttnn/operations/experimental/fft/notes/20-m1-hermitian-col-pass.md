# M1 — Widen rfft-r4 to N=8192 BH + Hermitian col-pass compression

**Target**: 50.12 ms → ~35-40 ms per 4096² frame
**Date**: Dec 7, 2026
**Status**: Spec. Not started.

---

## 1. Context

Phase 2f-D landed Dec 6. Current numbers (BH, 4096² per frame):

| pass                     | time     | notes |
|--------------------------|----------|-------|
| row (rfft-r4 BH)         | 28.12 ms | N=4096 only (Phase 2f-D scope) |
| col (complex SPL)        | 21.99 ms | N=4096 on 2048 cols (already Hermitian-compressed via rfft packing) |
| **total (measured)**     | **50.12 ms** | |

The col-pass number ALREADY benefits from Hermitian symmetry — the (N/2+1)
scipy-packed rfft output means we only run 2048 col FFTs instead of 4096.
That's the "free" Hermitian win built into the row-pass output layout.

M1 is therefore NOT about discovering Hermitian — it's about:

1. **Widen rfft-r4 to N=8192** on BH (unlock 8192² for customer use case)
2. **Further compress col pass** via row-batch-level Hermitian: when B batches
   of real frames are processed together, the col FFT itself receives data
   that has frame-wise Hermitian structure. Pack two real-input col FFTs into
   one complex FFT (classic "pack two real FFTs" trick).

## 2. Scope — two independent sub-phases

### M1-A: Widen rfft-r4 to N_logical=8192 (bigger scope, lower risk)

**Current blocker**: `spl_rfft_r4_compute.cpp`, `spl_rfft_r4_reader.cpp`, and
`spl_rfft_r4_program_spec.hpp` all hard-static_assert on:

- `LOG2_N == 11` (inner N=2048, logical N=4096)
- `NUM_TILES == 2`
- `HALF_TILES == 1`

For N_logical=8192: inner N=4096, LOG2_N=12 (EVEN → **no r2 cleanup needed**),
NUM_TILES=4, HALF_TILES=2.

**Changes needed**:

1. `spl_rfft_r4_compute.cpp`:
   - Loosen static_asserts to allow {11, 12} and {2, 4} and {1, 2}
   - PASS A r4 loop: already generic (spl_r4_compute.cpp handles both). Verify.
   - PASS B SFPU unscramble: this is where HALF_TILES=2 matters. Port the
     generalized `sfpu_binop_push_atile` and flat-indexed Z_MK loop from
     Phase 2c-2 compute kernel (see `spl_rfft_compute.cpp`).
   - Remove the `HAS_R2_CLEANUP` branch for N_logical=8192 (LOG2_N=12 is even).

2. `spl_rfft_r4_reader.cpp`:
   - Loosen static_asserts same as compute.
   - Verify r4 cross-tile stage (CROSS_TILE_R4_STAGES=1 at LOG2_N=12) works.
     Already coded as "comment stub" in current reader — port the body from
     `spl_r4_reader.cpp` lines 320-382.
   - r2 cleanup block compiles out when `HAS_R2_CLEANUP=false`.

3. `spl_rfft_r4_program_spec.hpp`:
   - `make_dataflow_buffers(num_tiles)`: HALF_TILES=2 means PASS B CBs
     (OUTER_TW, Z_K/MK, UNSCR_K/MK) need 2 entries instead of 1.
   - CB total budget: ~42 → ~44 (two more entries in each HALF-sized CB).
     Still fits BH's 64. Confirm.

4. `single_pass_large_rfft_r4_factory.cpp`:
   - Loosen `N_logical == 4096u` TT_FATAL to accept {4096, 8192}.

5. `rfft_device_operation.cpp` dispatch:
   - Route BH + N_logical ∈ {4096, 8192} to new factory.

**Expected perf win**: not primarily a speedup — it's coverage. If customer
has 8192² use case (they mentioned it as a future workload), we support it.
If row pass at N=8192 lands at similar ns/pt as N=4096 (~7 ns/pt_logical),
that's ~57 ms per 8192² row-pass on BH.

**Risk**: HALF_TILES=2 unscramble is the only non-trivial piece. Phase 2c-2
already did this port for the r2 rfft compute kernel — reuse that pattern.

**ETA**: ~1-2 days on BH (iterate on compile errors).

### M1-B: Pack two real col-FFTs into one complex col-FFT (perf win)

**Observation**: After row-rfft, we have `(B, N, N/2)` complex tiles (B frames,
each N rows × N/2 cols). To do the col-FFT, we transpose and process each of
the N/2 cols independently.

But our per-call overhead is bounded below by the N=4096 complex SPL kernel
(~2.7 ms at B=256). To fully hide this overhead, we want to pack TWO cols into
ONE complex FFT.

**Trick**: Given two real sequences `a[n]`, `b[n]` of length N, compute
`c[n] = a[n] + i·b[n]` and do ONE N-point complex FFT. From `C[k] = FFT(c)`:
- `A[k] = (C[k] + conj(C[N-k])) / 2`
- `B[k] = (C[k] - conj(C[N-k])) / (2i)`

**But**: after our row-rfft, the cols are ALREADY complex (not real). So this
trick doesn't directly apply. Need to think more carefully.

**Correct trick for 2-D rfft**: Given that the 2-D input was real, the 2-D
output has `Y[j, k] = conj(Y[N-j, N-k])`. We only need j ∈ [0, N/2]. Combined
with the row-rfft giving k ∈ [0, N/2], we only need the (N/2+1, N/2+1)
quadrant of the full Y. Current col pass computes N cols worth of output then
"discards" the redundant half implicitly — we're already at N/2 cols.

**So the col-pass is already optimally compressed. The only remaining wins are**:

- **(a) Fused 2-D kernel** that overlaps row and col compute (M2 target).
- **(b) Vector-mode SFPU** that does 8x throughput per element (M3 target).
- **(c) Larger per-call batch** to amortize per-call overhead — currently
  256 cols per call. If we can push to 512 cols per call (needs more L1),
  we get ~1.1-1.2× via amortization. Low-risk, quick win.

**Recommendation**: M1-B focuses on (c) — bump the SPL per-call batch from
256 to 512 for the col-pass case. Expected win: ~2 ms off the 22 ms col pass.

**ETA**: ~1 day.

## 3. Combined M1 impact

| metric                       | current  | M1-A alone | M1-A + M1-B |
|------------------------------|----------|------------|-------------|
| 4096² per frame (kernels)    | 50 ms    | 50 ms      | ~48 ms      |
| 8192² per frame (kernels)    | (not supported) | ~220 ms | ~210 ms |
| vs customer 988 ms baseline  | 19.7×    | 19.7×      | ~20.6×      |

The headline M1 number isn't the perf win — it's the **coverage extension**
to 8192 and the elimination of risk around the "fits BH only at 4096"
limitation. After M1, the full rfft+r4 kernel family supports {4096, 8192}
on BH and lays the foundation for M2 (fused 2-D) which is the real speedup.

## 4. Hard dependencies

- M1-A must land before M2. M2 (fused 2-D) assumes the row-pass can produce
  tile-aligned outputs for any supported N.
- M1-B is independent of M1-A but gated on L1 budget — need to confirm the
  2× batch size doesn't push us past the 1.5 MB per-core L1 limit.

## 5. Open questions

1. Does Phase 2c-2 compute kernel's generalized unscramble port cleanly to
   the rfft-r4 compute kernel? Need to diff the two and identify the exact
   helper functions to copy over.

2. For M1-A at N_logical=8192, the inner FFT is N=4096 with 4 tiles. The
   r4 cross-tile stage (currently commented out in spl_rfft_r4_reader.cpp)
   needs the full implementation from spl_r4_reader.cpp. Verify the write
   barrier / CB handshake matches.

3. For M1-B, what's the actual L1 headroom at B=256 today? If we have
   > 400 KB free, bumping to B=512 is safe.
