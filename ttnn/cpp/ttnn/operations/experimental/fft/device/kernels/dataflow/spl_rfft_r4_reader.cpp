// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_rfft_r4_reader.cpp — Phase 2f-D BRISC0 reader for the rfft-r4 BH path.
//
// Hybrid of:
//   - spl_reader_rfft.cpp preamble (raw real row load → pack → bit-reverse)
//   - spl_r4_reader.cpp butterfly loops (r4 scatter/gather + r2 cleanup)
//
// Per batch row:
//   1. Preload CONST_HALF (once at kernel start, lifetime-persistent).
//   2. Reserve STATE.
//   3. Load full raw real row (2·N_inner floats) into STAGING.
//   4. Pack: STATE_R[i] = staging[2i], STATE_I[i] = staging[2i+1].
//   5. Bit-reverse STATE in place over LOG2_N_inner bits.
//   6. r4 in-tile stages (q = 0 .. IN_TILE_R4_STAGES - 1):
//        - Load 3 twiddle tiles (W_HALF, W_QUARTER, W_Q_NJ) at page_id=q.
//        - Scatter all NUM_TILES tiles into X0..X3.
//        - Wait on Y_OUT (4 slots).
//        - Gather Y_OUT → STATE (inverse scatter).
//   7. r4 cross-tile stages (if any; none at N_inner=2048).
//   8. r2 cleanup butterflies (NUM_TILES/2 bflys at N_inner=2048).
//   9. push_back STATE.
//
// Scope: N_logical=4096 → N_inner=2048 → NUM_TILES=2, LOG2_N_inner=11,
// IN_TILE_R4_STAGES = 5, CROSS_TILE_R4_STAGES = 0, HAS_R2_CLEANUP = true,
// R2_CLEANUP_BFLYS_PER_ROW = 1.
//
// N refers to the INNER FFT length throughout (N_inner = N_logical / 2).
// The user-facing logical length is 2 * N (passed through TIn_R tensor
// shape at the factory level, not in this kernel).
//
// STATUS: UNTESTED — awaiting first BH build.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

constexpr uint32_t kTileBytes = 4096u;
constexpr uint32_t kTileElems = 1024u;
constexpr uint32_t kMaxInTileR4Stages = 5u;
constexpr uint32_t kScalarCutoff = 16u;  // bytes; matches spl_reader.cpp

constexpr uint32_t N = get_arg(args::N);  // inner N
constexpr uint32_t NUM_TILES = get_arg(args::num_tiles_per_row);  // inner num_tiles
constexpr uint32_t LOG2_N = get_arg(args::log2_N);  // inner log2_N
constexpr uint32_t IN_TILE_R4_STAGES =
    ((LOG2_N / 2u) < kMaxInTileR4Stages) ? (LOG2_N / 2u) : kMaxInTileR4Stages;
constexpr uint32_t CROSS_TILE_R4_STAGES = (LOG2_N / 2u) - IN_TILE_R4_STAGES;
constexpr uint32_t LOG2_NUM_TILES = LOG2_N - 10u;
constexpr bool HAS_R2_CLEANUP = (LOG2_N % 2u) != 0u;

// Raw row = 2·N_inner floats = 2·NUM_TILES tiles in DRAM.
constexpr uint32_t RAW_ROW_TILES = 2u * NUM_TILES;
constexpr uint32_t RAW_ROW_BYTES = RAW_ROW_TILES * kTileBytes;

static_assert(
    LOG2_N == 11u || LOG2_N == 12u,
    "spl_rfft_r4_reader M1-A scope: LOG2_N in {11, 12} (inner N=2048 for "
    "N_logical=4096, inner N=4096 for N_logical=8192).");
static_assert(
    NUM_TILES == 2u || NUM_TILES == 4u,
    "spl_rfft_r4_reader M1-A scope: NUM_TILES in {2, 4}.");

FORCE_INLINE uint32_t reverse10(uint32_t x) {
    uint32_t r = 0;
    for (uint32_t b = 0; b < 10u; ++b) {
        r = (r << 1) | ((x >> b) & 1u);
    }
    return r;
}

FORCE_INLINE uint32_t reverse_tile_bits(uint32_t x, uint32_t nbits) {
    uint32_t r = 0;
    for (uint32_t b = 0; b < nbits; ++b) {
        r = (r << 1) | ((x >> b) & 1u);
    }
    return r;
}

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
    const uint32_t my_noc_x = get_arg(args::noc_x);
    const uint32_t my_noc_y = get_arg(args::noc_y);

    // Tensor accessors.
    const auto in_r_gen = TensorAccessor(tensor::in_r);
    const auto wh_r_gen = TensorAccessor(tensor::w_half_r);
    const auto wh_i_gen = TensorAccessor(tensor::w_half_i);
    const auto wq_r_gen = TensorAccessor(tensor::w_quarter_r);
    const auto wq_i_gen = TensorAccessor(tensor::w_quarter_i);
    const auto wn_r_gen = TensorAccessor(tensor::w_q_nj_r);
    const auto wn_i_gen = TensorAccessor(tensor::w_q_nj_i);
    const auto r2_tw_r_gen = TensorAccessor(tensor::r2_tw_r);
    const auto r2_tw_i_gen = TensorAccessor(tensor::r2_tw_i);

    Noc noc;

    // CBs.
    DataflowBuffer cb_state_r(dfb::state_r);
    DataflowBuffer cb_state_i(dfb::state_i);
    DataflowBuffer cb_staging(dfb::staging);
    DataflowBuffer cb_x0_r(dfb::x0_r), cb_x0_i(dfb::x0_i);
    DataflowBuffer cb_x1_r(dfb::x1_r), cb_x1_i(dfb::x1_i);
    DataflowBuffer cb_x2_r(dfb::x2_r), cb_x2_i(dfb::x2_i);
    DataflowBuffer cb_x3_r(dfb::x3_r), cb_x3_i(dfb::x3_i);
    DataflowBuffer cb_wh_r(dfb::w_half_r), cb_wh_i(dfb::w_half_i);
    DataflowBuffer cb_wq_r(dfb::w_quarter_r), cb_wq_i(dfb::w_quarter_i);
    DataflowBuffer cb_wn_r(dfb::w_q_nj_r), cb_wn_i(dfb::w_q_nj_i);
    DataflowBuffer cb_y_r(dfb::y_out_r), cb_y_i(dfb::y_out_i);

    // Preload CONST_HALF once (lifetime-persistent for compute).
    DataflowBuffer cb_const_half(dfb::const_half);
    cb_const_half.reserve_back(1);
    {
        volatile tt_l1_ptr float* const half_tile =
            reinterpret_cast<volatile tt_l1_ptr float*>(cb_const_half.get_write_ptr());
        for (uint32_t i = 0; i < kTileElems; ++i) {
            half_tile[i] = 0.5f;
        }
    }
    cb_const_half.push_back(1);

    for (uint32_t b = 0; b < batch_per_core; ++b) {
        const uint32_t row = base_row_idx + b;

        // ── Reserve STATE for the inner packed complex row ──────────
        cb_state_r.reserve_back(1);
        cb_state_i.reserve_back(1);
        const uint32_t state_r_l1 = cb_state_r.get_write_ptr();
        const uint32_t state_i_l1 = cb_state_i.get_write_ptr();
        volatile tt_l1_ptr float* const state_r =
            reinterpret_cast<volatile tt_l1_ptr float*>(state_r_l1);
        volatile tt_l1_ptr float* const state_i =
            reinterpret_cast<volatile tt_l1_ptr float*>(state_i_l1);

        // ── 1a. Load raw real row into STAGING ──────────────────────
        cb_staging.reserve_back(1);
        const uint32_t staging_l1 = cb_staging.get_write_ptr();
        for (uint32_t t = 0; t < RAW_ROW_TILES; ++t) {
            const uint32_t page_off = t * kTileBytes;
            noc.async_read(
                in_r_gen, cb_staging, kTileBytes,
                {.page_id = row, .offset_bytes = page_off},
                {.offset_bytes = page_off});
        }
        noc.async_read_barrier();
        cb_staging.push_back(1);

        // ── 1b. Pack: STATE_R[i] = staging[2i], STATE_I[i] = staging[2i+1] ──
        volatile tt_l1_ptr float* const staging =
            reinterpret_cast<volatile tt_l1_ptr float*>(staging_l1);
        for (uint32_t i = 0; i < N; ++i) {
            state_r[i] = staging[2u * i];
            state_i[i] = staging[2u * i + 1u];
        }
        cb_staging.pop_front(1);

        // ── 2. Full LOG2_N-bit reversal ─────────────────────────────
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t tile_i = i >> 10;
            const uint32_t within_i = i & 1023u;
            const uint32_t j = reverse10(within_i) * NUM_TILES
                               + reverse_tile_bits(tile_i, LOG2_NUM_TILES);
            if (i < j) {
                float tr = state_r[i]; state_r[i] = state_r[j]; state_r[j] = tr;
                float ti = state_i[i]; state_i[i] = state_i[j]; state_i[j] = ti;
            }
        }

        // ── 3. In-tile r4 stages (same as spl_r4_reader.cpp) ────────
        for (uint32_t q = 0; q < IN_TILE_R4_STAGES; ++q) {
            const uint32_t S = 1u << (2u * q);
            const uint32_t group = 4u * S;
            const uint32_t num_groups = kTileElems / group;
            const uint32_t block_bytes = S * 4u;
            const bool use_dma = block_bytes >= kScalarCutoff;

            // Twiddle load.
            cb_wh_r.reserve_back(1); cb_wh_i.reserve_back(1);
            cb_wq_r.reserve_back(1); cb_wq_i.reserve_back(1);
            cb_wn_r.reserve_back(1); cb_wn_i.reserve_back(1);
            noc.async_read(wh_r_gen, cb_wh_r, kTileBytes, {.page_id = q}, {});
            noc.async_read(wh_i_gen, cb_wh_i, kTileBytes, {.page_id = q}, {});
            noc.async_read(wq_r_gen, cb_wq_r, kTileBytes, {.page_id = q}, {});
            noc.async_read(wq_i_gen, cb_wq_i, kTileBytes, {.page_id = q}, {});
            noc.async_read(wn_r_gen, cb_wn_r, kTileBytes, {.page_id = q}, {});
            noc.async_read(wn_i_gen, cb_wn_i, kTileBytes, {.page_id = q}, {});
            noc.async_read_barrier();
            cb_wh_r.push_back(1); cb_wh_i.push_back(1);
            cb_wq_r.push_back(1); cb_wq_i.push_back(1);
            cb_wn_r.push_back(1); cb_wn_i.push_back(1);

            // Scatter STATE tiles into X0..X3.
            cb_x0_r.reserve_back(1); cb_x0_i.reserve_back(1);
            cb_x1_r.reserve_back(1); cb_x1_i.reserve_back(1);
            cb_x2_r.reserve_back(1); cb_x2_i.reserve_back(1);
            cb_x3_r.reserve_back(1); cb_x3_i.reserve_back(1);
            const uint32_t x0r_l1 = cb_x0_r.get_write_ptr();
            const uint32_t x0i_l1 = cb_x0_i.get_write_ptr();
            const uint32_t x1r_l1 = cb_x1_r.get_write_ptr();
            const uint32_t x1i_l1 = cb_x1_i.get_write_ptr();
            const uint32_t x2r_l1 = cb_x2_r.get_write_ptr();
            const uint32_t x2i_l1 = cb_x2_i.get_write_ptr();
            const uint32_t x3r_l1 = cb_x3_r.get_write_ptr();
            const uint32_t x3i_l1 = cb_x3_i.get_write_ptr();

            for (uint32_t t = 0; t < NUM_TILES; ++t) {
                const uint32_t tile_r_l1 = state_r_l1 + t * kTileBytes;
                const uint32_t tile_i_l1 = state_i_l1 + t * kTileBytes;
                const uint32_t x_off = t * 256u * 4u;

                if (use_dma) {
                    for (uint32_t g = 0; g < num_groups; ++g) {
                        const uint32_t src_r = tile_r_l1 + (g * group) * 4u;
                        const uint32_t src_i = tile_i_l1 + (g * group) * 4u;
                        const uint32_t dst_off = x_off + (g * S) * 4u;
                        async_local_memcpy(noc, src_r,               x0r_l1 + dst_off, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_r + S * 4u,      x1r_l1 + dst_off, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_r + 2u * S * 4u, x2r_l1 + dst_off, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_r + 3u * S * 4u, x3r_l1 + dst_off, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_i,               x0i_l1 + dst_off, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_i + S * 4u,      x1i_l1 + dst_off, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_i + 2u * S * 4u, x2i_l1 + dst_off, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_i + 3u * S * 4u, x3i_l1 + dst_off, block_bytes, my_noc_x, my_noc_y);
                    }
                } else {
                    volatile tt_l1_ptr float* const tile_r =
                        reinterpret_cast<volatile tt_l1_ptr float*>(tile_r_l1);
                    volatile tt_l1_ptr float* const tile_i =
                        reinterpret_cast<volatile tt_l1_ptr float*>(tile_i_l1);
                    volatile tt_l1_ptr float* const x0r = reinterpret_cast<volatile tt_l1_ptr float*>(x0r_l1);
                    volatile tt_l1_ptr float* const x0i = reinterpret_cast<volatile tt_l1_ptr float*>(x0i_l1);
                    volatile tt_l1_ptr float* const x1r = reinterpret_cast<volatile tt_l1_ptr float*>(x1r_l1);
                    volatile tt_l1_ptr float* const x1i = reinterpret_cast<volatile tt_l1_ptr float*>(x1i_l1);
                    volatile tt_l1_ptr float* const x2r = reinterpret_cast<volatile tt_l1_ptr float*>(x2r_l1);
                    volatile tt_l1_ptr float* const x2i = reinterpret_cast<volatile tt_l1_ptr float*>(x2i_l1);
                    volatile tt_l1_ptr float* const x3r = reinterpret_cast<volatile tt_l1_ptr float*>(x3r_l1);
                    volatile tt_l1_ptr float* const x3i = reinterpret_cast<volatile tt_l1_ptr float*>(x3i_l1);
                    for (uint32_t g = 0; g < num_groups; ++g) {
                        for (uint32_t k = 0; k < S; ++k) {
                            const uint32_t src = g * group + k;
                            const uint32_t dst = t * 256u + g * S + k;
                            x0r[dst] = tile_r[src];
                            x0i[dst] = tile_i[src];
                            x1r[dst] = tile_r[src + S];
                            x1i[dst] = tile_i[src + S];
                            x2r[dst] = tile_r[src + 2u * S];
                            x2i[dst] = tile_i[src + 2u * S];
                            x3r[dst] = tile_r[src + 3u * S];
                            x3i[dst] = tile_i[src + 3u * S];
                        }
                    }
                }
            }
            if (use_dma) noc.async_write_barrier();
            cb_x0_r.push_back(1); cb_x0_i.push_back(1);
            cb_x1_r.push_back(1); cb_x1_i.push_back(1);
            cb_x2_r.push_back(1); cb_x2_i.push_back(1);
            cb_x3_r.push_back(1); cb_x3_i.push_back(1);

            // Wait on 4 Y_OUT slots and gather back to STATE.
            cb_y_r.wait_front(4);
            cb_y_i.wait_front(4);
            const uint32_t y_r_l1 = cb_y_r.get_read_ptr();
            const uint32_t y_i_l1 = cb_y_i.get_read_ptr();

            for (uint32_t t = 0; t < NUM_TILES; ++t) {
                const uint32_t tile_r_l1 = state_r_l1 + t * kTileBytes;
                const uint32_t tile_i_l1 = state_i_l1 + t * kTileBytes;
                const uint32_t y_off = t * 256u * 4u;

                if (use_dma) {
                    for (uint32_t g = 0; g < num_groups; ++g) {
                        const uint32_t dst_r = tile_r_l1 + (g * group) * 4u;
                        const uint32_t dst_i = tile_i_l1 + (g * group) * 4u;
                        const uint32_t src_off = y_off + (g * S) * 4u;
                        async_local_memcpy(noc, y_r_l1 + 0u * kTileBytes + src_off, dst_r,               block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, y_r_l1 + 1u * kTileBytes + src_off, dst_r + S * 4u,      block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, y_r_l1 + 2u * kTileBytes + src_off, dst_r + 2u * S * 4u, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, y_r_l1 + 3u * kTileBytes + src_off, dst_r + 3u * S * 4u, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, y_i_l1 + 0u * kTileBytes + src_off, dst_i,               block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, y_i_l1 + 1u * kTileBytes + src_off, dst_i + S * 4u,      block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, y_i_l1 + 2u * kTileBytes + src_off, dst_i + 2u * S * 4u, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, y_i_l1 + 3u * kTileBytes + src_off, dst_i + 3u * S * 4u, block_bytes, my_noc_x, my_noc_y);
                    }
                } else {
                    volatile tt_l1_ptr float* const tile_r =
                        reinterpret_cast<volatile tt_l1_ptr float*>(tile_r_l1);
                    volatile tt_l1_ptr float* const tile_i =
                        reinterpret_cast<volatile tt_l1_ptr float*>(tile_i_l1);
                    volatile tt_l1_ptr float* const y0r = reinterpret_cast<volatile tt_l1_ptr float*>(y_r_l1 + 0u * kTileBytes);
                    volatile tt_l1_ptr float* const y1r = reinterpret_cast<volatile tt_l1_ptr float*>(y_r_l1 + 1u * kTileBytes);
                    volatile tt_l1_ptr float* const y2r = reinterpret_cast<volatile tt_l1_ptr float*>(y_r_l1 + 2u * kTileBytes);
                    volatile tt_l1_ptr float* const y3r = reinterpret_cast<volatile tt_l1_ptr float*>(y_r_l1 + 3u * kTileBytes);
                    volatile tt_l1_ptr float* const y0i = reinterpret_cast<volatile tt_l1_ptr float*>(y_i_l1 + 0u * kTileBytes);
                    volatile tt_l1_ptr float* const y1i = reinterpret_cast<volatile tt_l1_ptr float*>(y_i_l1 + 1u * kTileBytes);
                    volatile tt_l1_ptr float* const y2i = reinterpret_cast<volatile tt_l1_ptr float*>(y_i_l1 + 2u * kTileBytes);
                    volatile tt_l1_ptr float* const y3i = reinterpret_cast<volatile tt_l1_ptr float*>(y_i_l1 + 3u * kTileBytes);
                    for (uint32_t g = 0; g < num_groups; ++g) {
                        for (uint32_t k = 0; k < S; ++k) {
                            const uint32_t dst = g * group + k;
                            const uint32_t src = t * 256u + g * S + k;
                            tile_r[dst]            = y0r[src];
                            tile_i[dst]            = y0i[src];
                            tile_r[dst + S]        = y1r[src];
                            tile_i[dst + S]        = y1i[src];
                            tile_r[dst + 2u * S]   = y2r[src];
                            tile_i[dst + 2u * S]   = y2i[src];
                            tile_r[dst + 3u * S]   = y3r[src];
                            tile_i[dst + 3u * S]   = y3i[src];
                        }
                    }
                }
            }
            if (use_dma) noc.async_write_barrier();
            cb_y_r.pop_front(4);
            cb_y_i.pop_front(4);
        }

        // ── 4. Cross-tile r4 stages (1 stage at N_inner=4096, 0 at N_inner=2048) ──
        // Exact port of spl_r4_reader.cpp cross-tile r4 loop (lines 320-382).
        // NUM_TILES=4 required for this loop to have any work (at N_inner=4096).
        for (uint32_t cs = 0; cs < CROSS_TILE_R4_STAGES; ++cs) {
            const uint32_t q = IN_TILE_R4_STAGES + cs;

            // Load 3 full twiddle tiles (W_HALF, W_QUARTER, W_Q_NJ) at page_id=q.
            cb_wh_r.reserve_back(1); cb_wh_i.reserve_back(1);
            cb_wq_r.reserve_back(1); cb_wq_i.reserve_back(1);
            cb_wn_r.reserve_back(1); cb_wn_i.reserve_back(1);
            noc.async_read(wh_r_gen, cb_wh_r, kTileBytes, {.page_id = q}, {});
            noc.async_read(wh_i_gen, cb_wh_i, kTileBytes, {.page_id = q}, {});
            noc.async_read(wq_r_gen, cb_wq_r, kTileBytes, {.page_id = q}, {});
            noc.async_read(wq_i_gen, cb_wq_i, kTileBytes, {.page_id = q}, {});
            noc.async_read(wn_r_gen, cb_wn_r, kTileBytes, {.page_id = q}, {});
            noc.async_read(wn_i_gen, cb_wn_i, kTileBytes, {.page_id = q}, {});
            noc.async_read_barrier();
            cb_wh_r.push_back(1); cb_wh_i.push_back(1);
            cb_wq_r.push_back(1); cb_wq_i.push_back(1);
            cb_wn_r.push_back(1); cb_wn_i.push_back(1);

            // Full-tile DMA: STATE[t] -> Xt for t in 0..3.
            cb_x0_r.reserve_back(1); cb_x0_i.reserve_back(1);
            cb_x1_r.reserve_back(1); cb_x1_i.reserve_back(1);
            cb_x2_r.reserve_back(1); cb_x2_i.reserve_back(1);
            cb_x3_r.reserve_back(1); cb_x3_i.reserve_back(1);
            const uint32_t x0r_l1 = cb_x0_r.get_write_ptr();
            const uint32_t x0i_l1 = cb_x0_i.get_write_ptr();
            const uint32_t x1r_l1 = cb_x1_r.get_write_ptr();
            const uint32_t x1i_l1 = cb_x1_i.get_write_ptr();
            const uint32_t x2r_l1 = cb_x2_r.get_write_ptr();
            const uint32_t x2i_l1 = cb_x2_i.get_write_ptr();
            const uint32_t x3r_l1 = cb_x3_r.get_write_ptr();
            const uint32_t x3i_l1 = cb_x3_i.get_write_ptr();

            async_local_memcpy(noc, state_r_l1 + 0u * kTileBytes, x0r_l1, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, state_i_l1 + 0u * kTileBytes, x0i_l1, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, state_r_l1 + 1u * kTileBytes, x1r_l1, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, state_i_l1 + 1u * kTileBytes, x1i_l1, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, state_r_l1 + 2u * kTileBytes, x2r_l1, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, state_i_l1 + 2u * kTileBytes, x2i_l1, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, state_r_l1 + 3u * kTileBytes, x3r_l1, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, state_i_l1 + 3u * kTileBytes, x3i_l1, kTileBytes, my_noc_x, my_noc_y);
            noc.async_write_barrier();

            cb_x0_r.push_back(1); cb_x0_i.push_back(1);
            cb_x1_r.push_back(1); cb_x1_i.push_back(1);
            cb_x2_r.push_back(1); cb_x2_i.push_back(1);
            cb_x3_r.push_back(1); cb_x3_i.push_back(1);

            // Wait, then gather Y_OUT[t] -> STATE[t].
            cb_y_r.wait_front(4);
            cb_y_i.wait_front(4);
            const uint32_t y_r_l1 = cb_y_r.get_read_ptr();
            const uint32_t y_i_l1 = cb_y_i.get_read_ptr();

            async_local_memcpy(noc, y_r_l1 + 0u * kTileBytes, state_r_l1 + 0u * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, y_i_l1 + 0u * kTileBytes, state_i_l1 + 0u * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, y_r_l1 + 1u * kTileBytes, state_r_l1 + 1u * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, y_i_l1 + 1u * kTileBytes, state_i_l1 + 1u * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, y_r_l1 + 2u * kTileBytes, state_r_l1 + 2u * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, y_i_l1 + 2u * kTileBytes, state_i_l1 + 2u * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, y_r_l1 + 3u * kTileBytes, state_r_l1 + 3u * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
            async_local_memcpy(noc, y_i_l1 + 3u * kTileBytes, state_i_l1 + 3u * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
            noc.async_write_barrier();
            cb_y_r.pop_front(4);
            cb_y_i.pop_front(4);
        }

        // ── 5. r2 cleanup butterflies (odd LOG2_N — N_inner=2048 has 1) ──
        if constexpr (HAS_R2_CLEANUP) {
            const uint32_t num_pairs = NUM_TILES / 2u;
            for (uint32_t c = 0; c < num_pairs; ++c) {
                // Load r2 cleanup twiddle tile (page_id=c).
                cb_wh_r.reserve_back(1); cb_wh_i.reserve_back(1);
                noc.async_read(r2_tw_r_gen, cb_wh_r, kTileBytes, {.page_id = c}, {});
                noc.async_read(r2_tw_i_gen, cb_wh_i, kTileBytes, {.page_id = c}, {});
                noc.async_read_barrier();
                cb_wh_r.push_back(1); cb_wh_i.push_back(1);

                // Scatter: even tile c → X0, odd tile c+num_pairs → X1.
                cb_x0_r.reserve_back(1); cb_x0_i.reserve_back(1);
                cb_x1_r.reserve_back(1); cb_x1_i.reserve_back(1);
                const uint32_t x0r_l1 = cb_x0_r.get_write_ptr();
                const uint32_t x0i_l1 = cb_x0_i.get_write_ptr();
                const uint32_t x1r_l1 = cb_x1_r.get_write_ptr();
                const uint32_t x1i_l1 = cb_x1_i.get_write_ptr();
                const uint32_t t_even = c;
                const uint32_t t_odd  = c + num_pairs;
                async_local_memcpy(noc, state_r_l1 + t_even * kTileBytes, x0r_l1, kTileBytes, my_noc_x, my_noc_y);
                async_local_memcpy(noc, state_i_l1 + t_even * kTileBytes, x0i_l1, kTileBytes, my_noc_x, my_noc_y);
                async_local_memcpy(noc, state_r_l1 + t_odd  * kTileBytes, x1r_l1, kTileBytes, my_noc_x, my_noc_y);
                async_local_memcpy(noc, state_i_l1 + t_odd  * kTileBytes, x1i_l1, kTileBytes, my_noc_x, my_noc_y);
                noc.async_write_barrier();
                cb_x0_r.push_back(1); cb_x0_i.push_back(1);
                cb_x1_r.push_back(1); cb_x1_i.push_back(1);

                // Wait on a 4-slot Y_OUT group (compute fills slots 0 and 1) and gather back.
                cb_y_r.wait_front(4);
                cb_y_i.wait_front(4);
                const uint32_t y_r_l1 = cb_y_r.get_read_ptr();
                const uint32_t y_i_l1 = cb_y_i.get_read_ptr();
                async_local_memcpy(noc, y_r_l1 + 0u * kTileBytes, state_r_l1 + t_even * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
                async_local_memcpy(noc, y_i_l1 + 0u * kTileBytes, state_i_l1 + t_even * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
                async_local_memcpy(noc, y_r_l1 + 1u * kTileBytes, state_r_l1 + t_odd  * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
                async_local_memcpy(noc, y_i_l1 + 1u * kTileBytes, state_i_l1 + t_odd  * kTileBytes, kTileBytes, my_noc_x, my_noc_y);
                noc.async_write_barrier();
                cb_y_r.pop_front(4);
                cb_y_i.pop_front(4);
            }
        }

        // Push STATE — writer drains it.
        cb_state_r.push_back(1);
        cb_state_i.push_back(1);
    }
}
