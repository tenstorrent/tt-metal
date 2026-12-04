// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_reader_rfft.cpp — BRISC0 reader for the SPL rfft path.
//
// Difference vs spl_reader.cpp:
//   - ONE input tensor (`in_r_gen`, holds the raw real row of length 2N_inner).
//   - Load full raw row into STAGING_RFFT CB (2 · N_inner · 4 B per core).
//   - Scalar in-L1 pack: STATE_R[i] = staging[2i], STATE_I[i] = staging[2i+1]
//     for i ∈ [0, N_inner).  One-shot cost per batch row (~4-8 us at N_inner=2048).
//   - Everything after pack is identical to spl_reader.cpp: full bit-reversal,
//     in-tile stages, cross-tile stages, DMA fast path at block ≥ 16 B.
//
// N here refers to the INNER FFT length (N_inner = N_logical / 2).  The
// user-facing logical length is 2*N.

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
constexpr uint32_t kMaxInTileStages = 10u;
constexpr uint32_t kScalarCutoff = 16u;  // bytes (sweep: 64/32/16 — 16 is NoC alignment floor)

constexpr uint32_t N = get_arg(args::N);  // inner N
constexpr uint32_t NUM_TILES = get_arg(args::num_tiles_per_row);  // inner num_tiles
constexpr uint32_t LOG2_N = get_arg(args::log2_N);
constexpr uint32_t TILES_PER_STAGE = (N / 2u) / kTileElems;
constexpr uint32_t IN_TILE_STAGES =
    (LOG2_N < kMaxInTileStages) ? LOG2_N : kMaxInTileStages;
constexpr uint32_t CROSS_TILE_STAGES = LOG2_N - IN_TILE_STAGES;
constexpr uint32_t LOCAL_PAIRS = kTileElems / 2u;
constexpr uint32_t LOG2_NUM_TILES = LOG2_N - kMaxInTileStages;

// Logical N_logical = 2 * N.  Raw row size in tiles = 2 * NUM_TILES.
constexpr uint32_t RAW_ROW_TILES = 2u * NUM_TILES;
constexpr uint32_t RAW_ROW_BYTES = RAW_ROW_TILES * kTileBytes;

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

    // Only the real-input tensor and inner SPL twiddles.
    const auto in_r_gen = TensorAccessor(tensor::in_r);
    const auto tw_r_gen = TensorAccessor(tensor::tw_r);
    const auto tw_i_gen = TensorAccessor(tensor::tw_i);

    Noc noc;
    DataflowBuffer cb_state_r(dfb::state_r);
    DataflowBuffer cb_state_i(dfb::state_i);
    DataflowBuffer cb_staging(dfb::staging);
    DataflowBuffer cb_even_r(dfb::even_r);
    DataflowBuffer cb_even_i(dfb::even_i);
    DataflowBuffer cb_odd_r(dfb::odd_r);
    DataflowBuffer cb_odd_i(dfb::odd_i);
    DataflowBuffer cb_out0_r(dfb::out0_r);
    DataflowBuffer cb_out0_i(dfb::out0_i);
    DataflowBuffer cb_out1_r(dfb::out1_r);
    DataflowBuffer cb_out1_i(dfb::out1_i);
    DataflowBuffer cb_tw_r(dfb::tw_r);
    DataflowBuffer cb_tw_i(dfb::tw_i);

    // ── Phase 2c: preload constant tiles ONCE (lifetime-persistent) ──
    // Compute kernel wait_front's these at startup and never pops.
    // Each tile is kTileElems = 1024 fp32 values; scalar fill is a
    // one-shot cost of ~3 × 1024 stores ≈ 2 us total per core.
    DataflowBuffer cb_const_half(dfb::const_half);
    DataflowBuffer cb_const_zero(dfb::const_zero);
    DataflowBuffer cb_const_neg_half(dfb::const_neg_half);
    cb_const_half.reserve_back(1);
    cb_const_zero.reserve_back(1);
    cb_const_neg_half.reserve_back(1);
    {
        volatile tt_l1_ptr float* const half_tile =
            reinterpret_cast<volatile tt_l1_ptr float*>(cb_const_half.get_write_ptr());
        volatile tt_l1_ptr float* const zero_tile =
            reinterpret_cast<volatile tt_l1_ptr float*>(cb_const_zero.get_write_ptr());
        volatile tt_l1_ptr float* const neg_half_tile =
            reinterpret_cast<volatile tt_l1_ptr float*>(cb_const_neg_half.get_write_ptr());
        for (uint32_t i = 0; i < kTileElems; ++i) {
            half_tile[i] = 0.5f;
            zero_tile[i] = 0.0f;
            neg_half_tile[i] = -0.5f;
        }
    }
    cb_const_half.push_back(1);
    cb_const_zero.push_back(1);
    cb_const_neg_half.push_back(1);

    for (uint32_t b = 0; b < batch_per_core; ++b) {
        const uint32_t row = base_row_idx + b;

        // ── Reserve STATE for the inner (packed) complex row ────────
        cb_state_r.reserve_back(1);
        cb_state_i.reserve_back(1);
        const uint32_t state_r_l1 = cb_state_r.get_write_ptr();
        const uint32_t state_i_l1 = cb_state_i.get_write_ptr();
        volatile tt_l1_ptr float* const state_r =
            reinterpret_cast<volatile tt_l1_ptr float*>(state_r_l1);
        volatile tt_l1_ptr float* const state_i =
            reinterpret_cast<volatile tt_l1_ptr float*>(state_i_l1);

        // ── 1a. Load full raw real row into STAGING_RFFT ────────────
        // Raw row is 2N floats = RAW_ROW_TILES tiles in DRAM.  The input
        // tensor is (B, 2N) ROW_MAJOR, so each page = 2N · 4 B.
        cb_staging.reserve_back(1);
        const uint32_t staging_l1 = cb_staging.get_write_ptr();
        for (uint32_t t = 0; t < RAW_ROW_TILES; ++t) {
            const uint32_t page_off = t * kTileBytes;
            noc.async_read(
                in_r_gen, cb_staging, kTileBytes,
                {.page_id = row, .offset_bytes = page_off}, {.offset_bytes = page_off});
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

        // Staging buffer no longer needed for this row — free slot.
        cb_staging.pop_front(1);

        // ── 2. Full LOG2_N-bit reversal on the inner-length row ────
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t tile_i = i >> 10;
            const uint32_t within_i = i & 1023u;
            const uint32_t j = reverse10(within_i) * NUM_TILES
                               + reverse_tile_bits(tile_i, LOG2_NUM_TILES);
            if (i < j) {
                float tr = state_r[i];
                state_r[i] = state_r[j];
                state_r[j] = tr;
                float ti = state_i[i];
                state_i[i] = state_i[j];
                state_i[j] = ti;
            }
        }

        // ── 3. In-tile Stockham stages 0..IN_TILE_STAGES-1 per tile ───
        //    (IDENTICAL to spl_reader.cpp from here down.)
        for (uint32_t t = 0; t < NUM_TILES; ++t) {
            const uint32_t tile_r_l1 = state_r_l1 + t * kTileBytes;
            const uint32_t tile_i_l1 = state_i_l1 + t * kTileBytes;
            volatile tt_l1_ptr float* const tile_r =
                reinterpret_cast<volatile tt_l1_ptr float*>(tile_r_l1);
            volatile tt_l1_ptr float* const tile_i =
                reinterpret_cast<volatile tt_l1_ptr float*>(tile_i_l1);

            for (uint32_t s = 0; s < IN_TILE_STAGES; ++s) {
                const uint32_t stride = 1u << s;
                const uint32_t group_size = stride << 1;
                const uint32_t mask = stride - 1u;
                const uint32_t num_groups = LOCAL_PAIRS / stride;
                const uint32_t block_bytes = stride * 4u;
                const bool use_dma = block_bytes >= kScalarCutoff;

                const uint32_t tw_tile = s * TILES_PER_STAGE;
                cb_tw_r.reserve_back(1);
                cb_tw_i.reserve_back(1);
                noc.async_read(tw_r_gen, cb_tw_r, kTileBytes, {.page_id = tw_tile}, {});
                noc.async_read(tw_i_gen, cb_tw_i, kTileBytes, {.page_id = tw_tile}, {});
                noc.async_read_barrier();
                cb_tw_r.push_back(1);
                cb_tw_i.push_back(1);

                cb_even_r.reserve_back(1);
                cb_even_i.reserve_back(1);
                cb_odd_r.reserve_back(1);
                cb_odd_i.reserve_back(1);
                const uint32_t even_r_l1 = cb_even_r.get_write_ptr();
                const uint32_t even_i_l1 = cb_even_i.get_write_ptr();
                const uint32_t odd_r_l1 = cb_odd_r.get_write_ptr();
                const uint32_t odd_i_l1 = cb_odd_i.get_write_ptr();

                if (use_dma) {
                    for (uint32_t g = 0; g < num_groups; ++g) {
                        const uint32_t src_even = tile_r_l1 + (g * group_size) * 4u;
                        const uint32_t src_odd  = tile_r_l1 + (g * group_size + stride) * 4u;
                        const uint32_t src_evi  = tile_i_l1 + (g * group_size) * 4u;
                        const uint32_t src_odi  = tile_i_l1 + (g * group_size + stride) * 4u;
                        const uint32_t dst_even = even_r_l1 + (g * stride) * 4u;
                        const uint32_t dst_odd  = odd_r_l1  + (g * stride) * 4u;
                        const uint32_t dst_evi  = even_i_l1 + (g * stride) * 4u;
                        const uint32_t dst_odi  = odd_i_l1  + (g * stride) * 4u;
                        async_local_memcpy(noc, src_even, dst_even, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_odd,  dst_odd,  block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_evi,  dst_evi,  block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_odi,  dst_odi,  block_bytes, my_noc_x, my_noc_y);
                    }
                    noc.async_write_barrier();
                } else {
                    volatile tt_l1_ptr float* const even_r =
                        reinterpret_cast<volatile tt_l1_ptr float*>(even_r_l1);
                    volatile tt_l1_ptr float* const even_i =
                        reinterpret_cast<volatile tt_l1_ptr float*>(even_i_l1);
                    volatile tt_l1_ptr float* const odd_r =
                        reinterpret_cast<volatile tt_l1_ptr float*>(odd_r_l1);
                    volatile tt_l1_ptr float* const odd_i =
                        reinterpret_cast<volatile tt_l1_ptr float*>(odd_i_l1);
                    for (uint32_t i = 0; i < LOCAL_PAIRS; ++i) {
                        const uint32_t group = i >> s;
                        const uint32_t pos = i & mask;
                        const uint32_t lo = group * group_size + pos;
                        const uint32_t hi = lo + stride;
                        even_r[i] = tile_r[lo];
                        even_i[i] = tile_i[lo];
                        odd_r[i] = tile_r[hi];
                        odd_i[i] = tile_i[hi];
                    }
                }
                cb_even_r.push_back(1);
                cb_even_i.push_back(1);
                cb_odd_r.push_back(1);
                cb_odd_i.push_back(1);

                cb_out0_r.wait_front(1);
                cb_out0_i.wait_front(1);
                cb_out1_r.wait_front(1);
                cb_out1_i.wait_front(1);
                const uint32_t o0r_l1 = cb_out0_r.get_read_ptr();
                const uint32_t o0i_l1 = cb_out0_i.get_read_ptr();
                const uint32_t o1r_l1 = cb_out1_r.get_read_ptr();
                const uint32_t o1i_l1 = cb_out1_i.get_read_ptr();

                if (use_dma) {
                    for (uint32_t g = 0; g < num_groups; ++g) {
                        const uint32_t dst_lo_r = tile_r_l1 + (g * group_size) * 4u;
                        const uint32_t dst_hi_r = tile_r_l1 + (g * group_size + stride) * 4u;
                        const uint32_t dst_lo_i = tile_i_l1 + (g * group_size) * 4u;
                        const uint32_t dst_hi_i = tile_i_l1 + (g * group_size + stride) * 4u;
                        const uint32_t src_o0r = o0r_l1 + (g * stride) * 4u;
                        const uint32_t src_o0i = o0i_l1 + (g * stride) * 4u;
                        const uint32_t src_o1r = o1r_l1 + (g * stride) * 4u;
                        const uint32_t src_o1i = o1i_l1 + (g * stride) * 4u;
                        async_local_memcpy(noc, src_o0r, dst_lo_r, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_o1r, dst_hi_r, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_o0i, dst_lo_i, block_bytes, my_noc_x, my_noc_y);
                        async_local_memcpy(noc, src_o1i, dst_hi_i, block_bytes, my_noc_x, my_noc_y);
                    }
                    noc.async_write_barrier();
                } else {
                    volatile tt_l1_ptr float* const o0r =
                        reinterpret_cast<volatile tt_l1_ptr float*>(o0r_l1);
                    volatile tt_l1_ptr float* const o0i =
                        reinterpret_cast<volatile tt_l1_ptr float*>(o0i_l1);
                    volatile tt_l1_ptr float* const o1r =
                        reinterpret_cast<volatile tt_l1_ptr float*>(o1r_l1);
                    volatile tt_l1_ptr float* const o1i =
                        reinterpret_cast<volatile tt_l1_ptr float*>(o1i_l1);
                    for (uint32_t i = 0; i < LOCAL_PAIRS; ++i) {
                        const uint32_t group = i >> s;
                        const uint32_t pos = i & mask;
                        const uint32_t lo = group * group_size + pos;
                        const uint32_t hi = lo + stride;
                        tile_r[lo] = o0r[i];
                        tile_i[lo] = o0i[i];
                        tile_r[hi] = o1r[i];
                        tile_i[hi] = o1i[i];
                    }
                }
                cb_out0_r.pop_front(1);
                cb_out0_i.pop_front(1);
                cb_out1_r.pop_front(1);
                cb_out1_i.pop_front(1);
            }
        }

        // ── 4. Cross-tile stages (all DMA — block is kTileBytes) ─────
        for (uint32_t cs = 0; cs < CROSS_TILE_STAGES; ++cs) {
            const uint32_t s = IN_TILE_STAGES + cs;
            const uint32_t stride_tiles = 1u << cs;
            const uint32_t group_tiles = stride_tiles << 1;
            const uint32_t num_groups = NUM_TILES / group_tiles;

            for (uint32_t g = 0; g < num_groups; ++g) {
                for (uint32_t pi = 0; pi < stride_tiles; ++pi) {
                    const uint32_t tile_a = g * group_tiles + pi;
                    const uint32_t tile_b = tile_a + stride_tiles;

                    const uint32_t tw_tile = s * TILES_PER_STAGE + pi;
                    cb_tw_r.reserve_back(1);
                    cb_tw_i.reserve_back(1);
                    noc.async_read(tw_r_gen, cb_tw_r, kTileBytes, {.page_id = tw_tile}, {});
                    noc.async_read(tw_i_gen, cb_tw_i, kTileBytes, {.page_id = tw_tile}, {});
                    noc.async_read_barrier();
                    cb_tw_r.push_back(1);
                    cb_tw_i.push_back(1);

                    const uint32_t a_r_l1 = state_r_l1 + tile_a * kTileBytes;
                    const uint32_t a_i_l1 = state_i_l1 + tile_a * kTileBytes;
                    const uint32_t b_r_l1 = state_r_l1 + tile_b * kTileBytes;
                    const uint32_t b_i_l1 = state_i_l1 + tile_b * kTileBytes;

                    cb_even_r.reserve_back(1);
                    cb_even_i.reserve_back(1);
                    cb_odd_r.reserve_back(1);
                    cb_odd_i.reserve_back(1);
                    const uint32_t even_r_l1 = cb_even_r.get_write_ptr();
                    const uint32_t even_i_l1 = cb_even_i.get_write_ptr();
                    const uint32_t odd_r_l1 = cb_odd_r.get_write_ptr();
                    const uint32_t odd_i_l1 = cb_odd_i.get_write_ptr();

                    async_local_memcpy(noc, a_r_l1, even_r_l1, kTileBytes, my_noc_x, my_noc_y);
                    async_local_memcpy(noc, a_i_l1, even_i_l1, kTileBytes, my_noc_x, my_noc_y);
                    async_local_memcpy(noc, b_r_l1, odd_r_l1,  kTileBytes, my_noc_x, my_noc_y);
                    async_local_memcpy(noc, b_i_l1, odd_i_l1,  kTileBytes, my_noc_x, my_noc_y);
                    noc.async_write_barrier();

                    cb_even_r.push_back(1);
                    cb_even_i.push_back(1);
                    cb_odd_r.push_back(1);
                    cb_odd_i.push_back(1);

                    cb_out0_r.wait_front(1);
                    cb_out0_i.wait_front(1);
                    cb_out1_r.wait_front(1);
                    cb_out1_i.wait_front(1);
                    const uint32_t o0r_l1 = cb_out0_r.get_read_ptr();
                    const uint32_t o0i_l1 = cb_out0_i.get_read_ptr();
                    const uint32_t o1r_l1 = cb_out1_r.get_read_ptr();
                    const uint32_t o1i_l1 = cb_out1_i.get_read_ptr();

                    async_local_memcpy(noc, o0r_l1, a_r_l1, kTileBytes, my_noc_x, my_noc_y);
                    async_local_memcpy(noc, o0i_l1, a_i_l1, kTileBytes, my_noc_x, my_noc_y);
                    async_local_memcpy(noc, o1r_l1, b_r_l1, kTileBytes, my_noc_x, my_noc_y);
                    async_local_memcpy(noc, o1i_l1, b_i_l1, kTileBytes, my_noc_x, my_noc_y);
                    noc.async_write_barrier();

                    cb_out0_r.pop_front(1);
                    cb_out0_i.pop_front(1);
                    cb_out1_r.pop_front(1);
                    cb_out1_i.pop_front(1);
                }
            }
        }

        cb_state_r.push_back(1);
        cb_state_i.push_back(1);
    }
}
