// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_writer_rfft.cpp — BRISC1 writer for the SPL rfft path (Phase 2c).
//
// PHASE 2c REWRITE — unscramble FP moved to compute kernel (SFPU).  This
// writer now does ONLY integer-memcpy + L1↔L1 DMA + a tiny number of
// scalar FP patches for the DC, Nyquist, and HALF special cases
// (constant-time, independent of N).
//
// Per batch row:
//   1. Preload OUTER_TW_R/I ONCE at kernel start (lifetime-persistent for
//      the compute kernel).
//   2. Wait STATE (reader has finished inner FFT).  STATE holds Z[0..N-1]
//      in NUM_TILES = 2 tiles (N_INNER = 2048).
//   3. Build Z_K (= STATE tile 0, direct) via L1↔L1 DMA — compute reads it.
//   4. Build Z_MK (= STATE tile 1 reversed so Z_MK[i] = Z[N-i]) via scalar
//      integer-copy loop (reversed → can't use DMA).  Set Z_MK[0] = 0.
//   5. Push Z_K_R/I, Z_MK_R/I → compute picks them up.
//   6. Wait UNSCR_K_R/I, UNSCR_MK_R/I (compute pushes once SFPU unscramble
//      is done).
//   7. Patch:
//        UNSCR_K[0].re  = Zr[0] + Zi[0]   (DC)
//        UNSCR_K[0].im  = Zr[0] - Zi[0]   (Nyquist, scipy packing)
//      (These overwrite the compute-produced junk at k=0 — the W^0 = 1+0i
//       case of the general formula doesn't land on scipy packing.)
//   8. In-place re-reverse UNSCR_MK so UNSCR_MK[i] holds X[HALF + i]
//      (direct output layout for tile 1).  Patch UNSCR_MK[0] with
//      X[HALF] = (Re(Z[HALF]), -Im(Z[HALF])) — scalar 2 loads + 1 negate.
//   9. DMA UNSCR_K_R/I → out tile 0; DMA UNSCR_MK_R/I → out tile 1.
//  10. Pop STATE, UNSCR_K/MK.
//
// Phase 2c-2 scope: NUM_TILES ∈ {2, 4} (N_logical ∈ {4096, 8192}).
// HALF_TILES = NUM_TILES / 2 output tiles per side.  The reversal and
// re-reversal loops are indexed over the flat HALF-element range so
// they are correct for both scopes.  Factory enforces the hard limit.
//
// Total writer-side FP cost per row: ~3 scalar FP ops (DC, Nyquist, HALF
// negate) — negligible vs the old ~12 ops × 1023 iterations.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"

constexpr uint32_t kTileBytes = 4096u;
constexpr uint32_t kTileElems = 1024u;
constexpr uint32_t N_INNER = get_arg(args::N);
constexpr uint32_t NUM_TILES = get_arg(args::num_tiles_per_row);
constexpr uint32_t HALF = N_INNER / 2u;
constexpr uint32_t HALF_TILES = NUM_TILES / 2u;
constexpr uint32_t HALF_BYTES = HALF_TILES * kTileBytes;

static_assert(NUM_TILES == 2u || NUM_TILES == 4u,
              "Phase 2c-2 spl_writer_rfft supports NUM_TILES ∈ {2, 4} (N_logical ∈ {4096, 8192}).");

FORCE_INLINE void async_local_memcpy(
    Noc& noc, uint32_t src_l1, uint32_t dst_l1, uint32_t n_bytes,
    uint32_t my_noc_x, uint32_t my_noc_y) {
    CoreLocalMem<uint32_t> src(src_l1);
    UnicastEndpoint dst;
    noc.async_write(src, dst, n_bytes, {}, {.noc_x = my_noc_x, .noc_y = my_noc_y, .addr = dst_l1});
}

void kernel_main() {
    const uint32_t base_row_idx = get_arg(args::base_row_idx);
    const uint32_t batch_per_core = get_arg(args::batch_per_core);
    // Writer also gets noc_x/noc_y from the factory for L1↔L1 DMA fast path.
    // (Added via factory runtime args — see single_pass_large_rfft_factory.cpp.)
    const uint32_t my_noc_x = get_arg(args::noc_x);
    const uint32_t my_noc_y = get_arg(args::noc_y);

    const auto out_r_gen = TensorAccessor(tensor::out_r);
    const auto out_i_gen = TensorAccessor(tensor::out_i);
    const auto outer_tw_r_gen = TensorAccessor(tensor::outer_tw_r);
    const auto outer_tw_i_gen = TensorAccessor(tensor::outer_tw_i);

    Noc noc;
    DataflowBuffer cb_state_r(dfb::state_r);
    DataflowBuffer cb_state_i(dfb::state_i);
    DataflowBuffer cb_outer_tw_r(dfb::outer_tw_r);
    DataflowBuffer cb_outer_tw_i(dfb::outer_tw_i);
    DataflowBuffer cb_z_k_r(dfb::z_k_r);
    DataflowBuffer cb_z_k_i(dfb::z_k_i);
    DataflowBuffer cb_z_mk_r(dfb::z_mk_r);
    DataflowBuffer cb_z_mk_i(dfb::z_mk_i);
    DataflowBuffer cb_unscr_k_r(dfb::unscr_k_r);
    DataflowBuffer cb_unscr_k_i(dfb::unscr_k_i);
    DataflowBuffer cb_unscr_mk_r(dfb::unscr_mk_r);
    DataflowBuffer cb_unscr_mk_i(dfb::unscr_mk_i);

    // ── Preload OUTER_TW ONCE (persistent for kernel lifetime) ──────
    // OUTER_TW CBs are HALF_TILES single-tile entries.  Only tiles
    // 0..HALF_TILES-1 are used by the unscramble (W^k for k ∈ [0, HALF)).
    cb_outer_tw_r.reserve_back(HALF_TILES);
    cb_outer_tw_i.reserve_back(HALF_TILES);
    for (uint32_t t = 0; t < HALF_TILES; ++t) {
        noc.async_read(outer_tw_r_gen, cb_outer_tw_r, kTileBytes,
                       {.page_id = t}, {.offset_bytes = t * kTileBytes});
        noc.async_read(outer_tw_i_gen, cb_outer_tw_i, kTileBytes,
                       {.page_id = t}, {.offset_bytes = t * kTileBytes});
    }
    noc.async_read_barrier();
    cb_outer_tw_r.push_back(HALF_TILES);
    cb_outer_tw_i.push_back(HALF_TILES);

    for (uint32_t b = 0; b < batch_per_core; ++b) {
        const uint32_t row = base_row_idx + b;

        // ── Wait for inner FFT result ──
        cb_state_r.wait_front(1);
        cb_state_i.wait_front(1);
        const uint32_t state_r_l1 = cb_state_r.get_read_ptr();
        const uint32_t state_i_l1 = cb_state_i.get_read_ptr();

        volatile tt_l1_ptr float* const Zr =
            reinterpret_cast<volatile tt_l1_ptr float*>(state_r_l1);
        volatile tt_l1_ptr float* const Zi =
            reinterpret_cast<volatile tt_l1_ptr float*>(state_i_l1);

        // ── Build Z_K (= state[0..HALF-1] direct) via L1→L1 DMA ──
        // Z_K_R/I are HALF_TILES single-tile entries in L1; those entries are
        // contiguous (num_entries × entry_size layout), so a single DMA of
        // HALF_BYTES bytes fills all HALF_TILES tiles in order.
        cb_z_k_r.reserve_back(HALF_TILES);
        cb_z_k_i.reserve_back(HALF_TILES);
        const uint32_t z_k_r_l1 = cb_z_k_r.get_write_ptr();
        const uint32_t z_k_i_l1 = cb_z_k_i.get_write_ptr();
        async_local_memcpy(noc, state_r_l1, z_k_r_l1, HALF_BYTES, my_noc_x, my_noc_y);
        async_local_memcpy(noc, state_i_l1, z_k_i_l1, HALF_BYTES, my_noc_x, my_noc_y);

        // ── Build Z_MK (= Z reversed over the upper half) via scalar integer-copy ──
        // Z_MK[i] = Z[N_INNER - i]        for i ∈ [1, HALF-1]
        // Z_MK[0] = 0                     (unused — DC/Nyquist handled by writer patch)
        //
        // We index STATE as a flat N_INNER-element array (tiles are
        // contiguous in L1) so this loop is correct for any HALF_TILES:
        //   HALF_TILES = 1 (N=4096): HALF = 1024, N_INNER = 2048
        //   HALF_TILES = 2 (N=8192): HALF = 2048, N_INNER = 4096
        cb_z_mk_r.reserve_back(HALF_TILES);
        cb_z_mk_i.reserve_back(HALF_TILES);
        const uint32_t z_mk_r_l1 = cb_z_mk_r.get_write_ptr();
        const uint32_t z_mk_i_l1 = cb_z_mk_i.get_write_ptr();
        volatile tt_l1_ptr uint32_t* const z_mk_r_u32 =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z_mk_r_l1);
        volatile tt_l1_ptr uint32_t* const z_mk_i_u32 =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z_mk_i_l1);
        volatile tt_l1_ptr uint32_t* const state_r_u32 =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(state_r_l1);
        volatile tt_l1_ptr uint32_t* const state_i_u32 =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(state_i_l1);
        z_mk_r_u32[0] = 0u;
        z_mk_i_u32[0] = 0u;
        for (uint32_t i = 1; i < HALF; ++i) {
            z_mk_r_u32[i] = state_r_u32[N_INNER - i];
            z_mk_i_u32[i] = state_i_u32[N_INNER - i];
        }

        // Make sure Z_K DMA has landed before compute reads it.
        noc.async_write_barrier();
        cb_z_k_r.push_back(HALF_TILES);
        cb_z_k_i.push_back(HALF_TILES);
        cb_z_mk_r.push_back(HALF_TILES);
        cb_z_mk_i.push_back(HALF_TILES);

        // ── Capture special-case scalars from STATE before popping ──
        // We need Z[0], Z[HALF] for the DC/Nyquist/HALF patches, and we
        // can pop STATE while compute runs the unscramble (compute only
        // sees Z_K/Z_MK — STATE is no longer needed after this point).
        const float Zr0 = Zr[0];
        const float Zi0 = Zi[0];
        const float Zr_half = Zr[HALF];  // state tile 1 index 0
        const float Zi_half = Zi[HALF];
        cb_state_r.pop_front(1);
        cb_state_i.pop_front(1);

        // ── Wait for compute to deliver UNSCR_K / UNSCR_MK ──
        // Each CB is HALF_TILES single-tile entries; compute pushes them
        // back-to-back at the end of the Pass B loop.
        cb_unscr_k_r.wait_front(HALF_TILES);
        cb_unscr_k_i.wait_front(HALF_TILES);
        cb_unscr_mk_r.wait_front(HALF_TILES);
        cb_unscr_mk_i.wait_front(HALF_TILES);
        const uint32_t unscr_k_r_l1 = cb_unscr_k_r.get_read_ptr();
        const uint32_t unscr_k_i_l1 = cb_unscr_k_i.get_read_ptr();
        const uint32_t unscr_mk_r_l1 = cb_unscr_mk_r.get_read_ptr();
        const uint32_t unscr_mk_i_l1 = cb_unscr_mk_i.get_read_ptr();

        volatile tt_l1_ptr float* const Xkr =
            reinterpret_cast<volatile tt_l1_ptr float*>(unscr_k_r_l1);
        volatile tt_l1_ptr float* const Xki =
            reinterpret_cast<volatile tt_l1_ptr float*>(unscr_k_i_l1);
        volatile tt_l1_ptr float* const Xmkr =
            reinterpret_cast<volatile tt_l1_ptr float*>(unscr_mk_r_l1);
        volatile tt_l1_ptr float* const Xmki =
            reinterpret_cast<volatile tt_l1_ptr float*>(unscr_mk_i_l1);

        // ── Patch k=0 (DC + Nyquist), scipy packing ──
        Xkr[0] = Zr0 + Zi0;
        Xki[0] = Zr0 - Zi0;

        // ── In-place re-reverse UNSCR_MK so UNSCR_MK[i] = X[HALF + i] ──
        // After compute, UNSCR_MK[i] = X[N_INNER - i] for i ∈ [1, HALF-1],
        // and UNSCR_MK[0] is garbage from Z_MK[0]=0.  We want output tile 1
        // layout: out[i] = X[HALF + i] for i ∈ [0, HALF-1].
        //   out[0]     = X[HALF]            (writer patch below)
        //   out[i]     = X[HALF + i]        (i ∈ [1, HALF-1])
        //            = X[N_INNER - (HALF - i)]
        //            = UNSCR_MK[HALF - i]
        // Swap-based reversal: swap (i, HALF - i) for i ∈ [1, HALF/2 - 1].
        // After swap:
        //   new UNSCR_MK[i]        = old UNSCR_MK[HALF - i] = X[HALF + i]  ✓
        //   new UNSCR_MK[HALF - i] = old UNSCR_MK[i]        = X[HALF + (HALF-i)] = X[N_INNER - i]
        //   The second write produces X[N_INNER - i] in slot HALF-i, which for i ∈ [1, HALF/2-1]
        //   maps to slot j ∈ [HALF/2+1, HALF-1].  We need out[j] = X[HALF + j] for all j.
        //   For j = HALF - i: X[N_INNER - i] = X[HALF + (HALF - i)] = X[HALF + j]  ✓
        // So one swap pass suffices.  UNSCR_MK[HALF/2] stays put (self-swap).
        // UNSCR_MK_I also needs a UNARY NEGATE — compute produces
        //   UNSCR_MK_I[i] = +0.5·(A_i_dbl + WD_r_dbl)
        // but the correct value is −0.5·(...).  We flip the sign bit
        // (uint32 XOR with 0x80000000) during the swap, which costs the
        // same single cycle as the swap itself.  This is exact for all
        // finite IEEE-754 floats and NaNs don't appear in FFT outputs
        // for sane inputs.  (Writer-side negate saves one DFB slot that
        // would otherwise go to CONST_NEG_HALF — see spec.)
        constexpr uint32_t kSignBit = 0x80000000u;
        volatile tt_l1_ptr uint32_t* const Xmkr_u32 =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(unscr_mk_r_l1);
        volatile tt_l1_ptr uint32_t* const Xmki_u32 =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(unscr_mk_i_l1);
        for (uint32_t i = 1; i < HALF / 2u; ++i) {
            const uint32_t j = HALF - i;
            const uint32_t tr = Xmkr_u32[i]; Xmkr_u32[i] = Xmkr_u32[j]; Xmkr_u32[j] = tr;
            const uint32_t ti = Xmki_u32[i] ^ kSignBit;
            const uint32_t tj = Xmki_u32[j] ^ kSignBit;
            Xmki_u32[i] = tj;
            Xmki_u32[j] = ti;
        }
        // Self-swap element at i = HALF/2 doesn't enter the loop; negate here.
        Xmki_u32[HALF / 2u] ^= kSignBit;

        // ── Patch slot 0 of UNSCR_MK with X[HALF] = (Re(Z[HALF]), -Im(Z[HALF])) ──
        // Derivation: at k = HALF, mk = N_INNER - HALF = HALF (self-mirror).
        //   A = (Z[HALF] + Z*[HALF]) / 2 = (Re(Z[HALF]), 0)
        //   D = (Z[HALF] - Z*[HALF]) / 2 = (0, Im(Z[HALF]))
        //   W^HALF = exp(-πi/2) = (0, -1)
        //   iW = i · W^HALF = (1, 0)
        //   iWD = iW · D = (0, Im(Z[HALF]))
        //   X[HALF] = A - iWD = (Re(Z[HALF]), -Im(Z[HALF]))
        // NOTE: slot HALF (= k = HALF in 0..N_INNER-1 indexing) is also the
        // FIRST slot of output tile 1 (tile 1 covers output indices HALF..N_INNER-1).
        Xmkr[0] = Zr_half;
        Xmki[0] = -Zi_half;

        // ── DMA out ──
        // Output tensor pages are N_INNER fp32 = NUM_TILES tiles per row.
        //   out tile 0 (indices 0..HALF-1)       ← UNSCR_K
        //   out tile 1 (indices HALF..N_INNER-1) ← UNSCR_MK (re-reversed)
        noc.async_write(cb_unscr_k_r, out_r_gen, HALF_BYTES,
                        {.offset_bytes = 0}, {.page_id = row, .offset_bytes = 0});
        noc.async_write(cb_unscr_k_i, out_i_gen, HALF_BYTES,
                        {.offset_bytes = 0}, {.page_id = row, .offset_bytes = 0});
        noc.async_write(cb_unscr_mk_r, out_r_gen, HALF_BYTES,
                        {.offset_bytes = 0}, {.page_id = row, .offset_bytes = HALF_BYTES});
        noc.async_write(cb_unscr_mk_i, out_i_gen, HALF_BYTES,
                        {.offset_bytes = 0}, {.page_id = row, .offset_bytes = HALF_BYTES});
        noc.async_write_barrier();

        cb_unscr_k_r.pop_front(HALF_TILES);
        cb_unscr_k_i.pop_front(HALF_TILES);
        cb_unscr_mk_r.pop_front(HALF_TILES);
        cb_unscr_mk_i.pop_front(HALF_TILES);
    }
    // OUTER_TW intentionally never popped — persistent for kernel lifetime.
}
