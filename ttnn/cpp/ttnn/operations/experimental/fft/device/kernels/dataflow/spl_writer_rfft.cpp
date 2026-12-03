// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_writer_rfft.cpp — BRISC1 writer for the SPL rfft path.
//
// Difference vs spl_writer.cpp:
//   - Preloads outer unscramble twiddles W[k] = exp(-2πik/N_logical),
//     k ∈ [0, N_inner), from tensor::outer_tw_r / outer_tw_i ONCE at
//     kernel start into dfb::outer_tw_r / outer_tw_i (persistent across
//     all batch rows handled by this core).
//   - For each batch row, converts the inner FFT result Z[k] in STATE
//     into the half-length rfft output X[k] via in-place unscramble:
//
//       Z[0]                   → X[0]   (slot 0 — scipy packing)
//       X[N_inner] (Nyquist)   → also packed into slot 0 (imag)
//       pair (k, mk=N_inner-k) → slots k and mk  for k ∈ [1, half-1]
//       X[half] (self-mirror)  → slot half  for k = half = N_inner/2
//
//   - Writes the resulting (B, N_inner) fp32 tensors to out_r / out_i.
//
// Unscramble math (derived in notes/06-rfft-design.md):
//
//   A = ½(Z[k] + Z*[mk])                                       (Hermitian even)
//   D = ½(Z[k] - Z*[mk])                                       (Hermitian odd)
//   X[k]  = A        − i·W^k · D
//   X[mk] = (Ar + iWDr, -Ai - iWDi)                            (derived from W^mk = -conj(W^k))
//
// k=0:    X[0].re = Re(Z[0]) + Im(Z[0])   (DC,      real)
//         X[N_inner].re = Re(Z[0]) − Im(Z[0])  (Nyquist, real, packed into slot 0 imag)
// k=half: (self-mirror) X[half] = (Re(Z[half]), -Im(Z[half]))  (via general formula)
//
// N here refers to the INNER FFT length (N_inner = N_logical / 2).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

constexpr uint32_t kTileBytes = 4096u;
constexpr uint32_t N_INNER = get_arg(args::N);
constexpr uint32_t NUM_TILES = get_arg(args::num_tiles_per_row);

void kernel_main() {
    const uint32_t base_row_idx = get_arg(args::base_row_idx);
    const uint32_t batch_per_core = get_arg(args::batch_per_core);

    const auto out_r_gen = TensorAccessor(tensor::out_r);
    const auto out_i_gen = TensorAccessor(tensor::out_i);
    const auto outer_tw_r_gen = TensorAccessor(tensor::outer_tw_r);
    const auto outer_tw_i_gen = TensorAccessor(tensor::outer_tw_i);

    Noc noc;
    DataflowBuffer cb_state_r(dfb::state_r);
    DataflowBuffer cb_state_i(dfb::state_i);
    DataflowBuffer cb_outer_tw_r(dfb::outer_tw_r);
    DataflowBuffer cb_outer_tw_i(dfb::outer_tw_i);

    // ── Preload outer twiddles ONCE (persistent for kernel lifetime) ──
    cb_outer_tw_r.reserve_back(1);
    cb_outer_tw_i.reserve_back(1);
    const uint32_t outer_tw_r_l1 = cb_outer_tw_r.get_write_ptr();
    const uint32_t outer_tw_i_l1 = cb_outer_tw_i.get_write_ptr();
    for (uint32_t t = 0; t < NUM_TILES; ++t) {
        noc.async_read(outer_tw_r_gen, cb_outer_tw_r, kTileBytes,
                       {.page_id = t}, {.offset_bytes = t * kTileBytes});
        noc.async_read(outer_tw_i_gen, cb_outer_tw_i, kTileBytes,
                       {.page_id = t}, {.offset_bytes = t * kTileBytes});
    }
    noc.async_read_barrier();
    cb_outer_tw_r.push_back(1);
    cb_outer_tw_i.push_back(1);

    volatile tt_l1_ptr float* const Wr =
        reinterpret_cast<volatile tt_l1_ptr float*>(outer_tw_r_l1);
    volatile tt_l1_ptr float* const Wi =
        reinterpret_cast<volatile tt_l1_ptr float*>(outer_tw_i_l1);

    const uint32_t HALF = N_INNER / 2u;

    for (uint32_t b = 0; b < batch_per_core; ++b) {
        const uint32_t row = base_row_idx + b;

        cb_state_r.wait_front(1);
        cb_state_i.wait_front(1);
        const uint32_t state_r_l1 = cb_state_r.get_read_ptr();
        const uint32_t state_i_l1 = cb_state_i.get_read_ptr();

        volatile tt_l1_ptr float* const Zr =
            reinterpret_cast<volatile tt_l1_ptr float*>(state_r_l1);
        volatile tt_l1_ptr float* const Zi =
            reinterpret_cast<volatile tt_l1_ptr float*>(state_i_l1);

        // ====================================================================
        // ⚠ TEMPORARY DIAGNOSTIC — output is numerically GARBAGE while this
        // block is active.  We are isolating whether the per-row scalar FP
        // unscramble (software-emulated float on NCRISC) is the perf bug.
        // If perf drops from ~51 ns/pt to ~23 ns/pt with this skip, confirmed.
        // Revert this file after measurement.
        // ====================================================================
#if 1  // RFFT DIAGNOSTIC: skip unscramble
        (void)Zr; (void)Zi; (void)Wr; (void)Wi; (void)HALF;
#else
        // ── k = 0: DC + Nyquist, both real, packed into slot 0 ──
        const float Zr0 = Zr[0], Zi0 = Zi[0];
        Zr[0] = Zr0 + Zi0;   // X[0].re        (DC)
        Zi[0] = Zr0 - Zi0;   // X[N_inner].re  (Nyquist, scipy convention)

        // ── Pair loop: k ∈ [1, HALF - 1], mk = N_INNER - k ──
        // Reads slots k and mk, writes slots k and mk.  Since k < HALF ≤ mk and
        // the next iteration touches slots (k+1, mk-1) which are strictly
        // inside [k+1, mk-1] (i.e. ≠ k and ≠ mk), the in-place update is safe.
        for (uint32_t k = 1; k < HALF; ++k) {
            const uint32_t mk = N_INNER - k;
            const float Zrk = Zr[k];
            const float Zik = Zi[k];
            const float Zrm = Zr[mk];
            const float Zim = Zi[mk];

            // A = ½(Z[k] + Z*[mk]) ;  D = ½(Z[k] - Z*[mk])
            const float Ar = 0.5f * (Zrk + Zrm);
            const float Ai = 0.5f * (Zik - Zim);
            const float Dr = 0.5f * (Zrk - Zrm);
            const float Di = 0.5f * (Zik + Zim);

            // i · W^k = (-Wi[k], Wr[k])
            const float Wrk = Wr[k];
            const float Wik = Wi[k];
            const float iWr = -Wik;
            const float iWi = Wrk;

            // i · W^k · D = (iWr·Dr - iWi·Di,  iWr·Di + iWi·Dr)
            const float iWDr = iWr * Dr - iWi * Di;
            const float iWDi = iWr * Di + iWi * Dr;

            // X[k]  = A − i·W^k·D
            const float Xkr = Ar - iWDr;
            const float Xki = Ai - iWDi;

            // X[mk] derived with W^mk = -conj(W^k) → X[mk] = (Ar + iWDr, -Ai - iWDi)
            const float Xmkr = Ar + iWDr;
            const float Xmki = -Ai - iWDi;

            Zr[k] = Xkr;
            Zi[k] = Xki;
            Zr[mk] = Xmkr;
            Zi[mk] = Xmki;
        }

        // ── Self-mirror k = HALF (only hit when N_INNER is even, always true here) ──
        // General formula reduces to X[HALF] = (Re(Z[HALF]), -Im(Z[HALF])) since
        // W^HALF = exp(-πi/2) = -i.  Compute via the full formula anyway so there's
        // one less special case to maintain.
        {
            const uint32_t k = HALF;
            const float Zrk = Zr[k];
            const float Zik = Zi[k];
            // mk = k, so Z[mk] = Z[k]
            const float Ar = Zrk;          // ½(Zrk + Zrk)
            const float Ai = 0.0f;         // ½(Zik - Zik)
            const float Dr = 0.0f;         // ½(Zrk - Zrk)
            const float Di = Zik;          // ½(Zik + Zik)
            const float Wrk = Wr[k];
            const float Wik = Wi[k];
            const float iWr = -Wik;
            const float iWi = Wrk;
            const float iWDr = iWr * Dr - iWi * Di;
            const float iWDi = iWr * Di + iWi * Dr;
            Zr[k] = Ar - iWDr;
            Zi[k] = Ai - iWDi;
        }
#endif  // RFFT DIAGNOSTIC skip

        // ── DMA STATE (now the unscrambled X) to output tensors ──
        for (uint32_t t = 0; t < NUM_TILES; ++t) {
            const uint32_t src_off = t * kTileBytes;
            const uint32_t dst_off = t * kTileBytes;
            noc.async_write(
                cb_state_r, out_r_gen, kTileBytes,
                {.offset_bytes = src_off}, {.page_id = row, .offset_bytes = dst_off});
            noc.async_write(
                cb_state_i, out_i_gen, kTileBytes,
                {.offset_bytes = src_off}, {.page_id = row, .offset_bytes = dst_off});
        }
        noc.async_write_barrier();

        cb_state_r.pop_front(1);
        cb_state_i.pop_front(1);
    }
    // Outer twiddles are intentionally never popped — they live for the
    // kernel lifetime so successive batch rows reuse the preloaded data.
}
