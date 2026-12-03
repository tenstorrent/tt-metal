// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_reader.cpp — BRISC0 reader for the single-pass-large Stockham FFT.
//
// PHASE 5b.1: full N=2048 FFT.
//   STATE holds the full row (NUM_TILES tiles) in one slot, so cross-tile
//   stages can scatter from any tile.
//
//   Per batch row:
//     1. Reserve one STATE slot (= NUM_TILES tiles in L1).
//     2. Load NUM_TILES input tiles into STATE at offsets 0, 1024, ...
//     3. Full LOG2_N-bit reversal of the row in place (crosses tiles).
//     4. For stage s = 0..IN_TILE_STAGES-1:
//          For each tile t: load twiddle, scatter STATE[t] → EVEN/ODD,
//          wait on OUT0/OUT1 from compute, gather back into STATE[t].
//     5. For cross-tile stage s = IN_TILE_STAGES..LOG2_N-1:
//          For each pair (tile_a, tile_b = tile_a + stride_tiles):
//            Load full twiddle tile (1024 twiddles), scatter
//            STATE[tile_a] → EVEN, STATE[tile_b] → ODD (full 1024 each),
//            wait on OUT0/OUT1, gather OUT0 → STATE[tile_a],
//                                        OUT1 → STATE[tile_b].
//     6. Push STATE → writer drains all NUM_TILES tiles to output.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

constexpr uint32_t kTileBytes = 4096u;
constexpr uint32_t kTileElems = 1024u;
constexpr uint32_t kMaxInTileStages = 10u;

constexpr uint32_t N = get_arg(args::N);
constexpr uint32_t NUM_TILES = get_arg(args::num_tiles_per_row);
constexpr uint32_t LOG2_N = get_arg(args::log2_N);
constexpr uint32_t TILES_PER_STAGE = (N / 2u) / kTileElems;
constexpr uint32_t IN_TILE_STAGES =
    (LOG2_N < kMaxInTileStages) ? LOG2_N : kMaxInTileStages;
constexpr uint32_t CROSS_TILE_STAGES = LOG2_N - IN_TILE_STAGES;  // 1 for N=2048
constexpr uint32_t LOCAL_PAIRS = kTileElems / 2u;  // 512, for in-tile stages

// 10-bit reverse of a value in [0, 1024).
FORCE_INLINE uint32_t reverse10(uint32_t x) {
    uint32_t r = 0;
    for (uint32_t b = 0; b < 10u; ++b) {
        r = (r << 1) | ((x >> b) & 1u);
    }
    return r;
}

// Log2(NUM_TILES)-bit reverse of a tile index.
FORCE_INLINE uint32_t reverse_tile_bits(uint32_t x, uint32_t nbits) {
    uint32_t r = 0;
    for (uint32_t b = 0; b < nbits; ++b) {
        r = (r << 1) | ((x >> b) & 1u);
    }
    return r;
}

void kernel_main() {
    const uint32_t base_row_idx = get_arg(args::base_row_idx);
    const uint32_t batch_per_core = get_arg(args::batch_per_core);

    const auto in_r_gen = TensorAccessor(tensor::in_r);
    const auto in_i_gen = TensorAccessor(tensor::in_i);
    const auto tw_r_gen = TensorAccessor(tensor::tw_r);
    const auto tw_i_gen = TensorAccessor(tensor::tw_i);

    Noc noc;
    DataflowBuffer cb_state_r(dfb::state_r);
    DataflowBuffer cb_state_i(dfb::state_i);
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

    // log2(NUM_TILES): number of bits in the tile index (0 for N=1024,
    // 1 for N=2048, 2 for N=4096, 3 for N=8192).
    constexpr uint32_t LOG2_NUM_TILES = LOG2_N - kMaxInTileStages;

    for (uint32_t b = 0; b < batch_per_core; ++b) {
        const uint32_t row = base_row_idx + b;

        cb_state_r.reserve_back(1);
        cb_state_i.reserve_back(1);
        const uint32_t state_r_l1 = cb_state_r.get_write_ptr();
        const uint32_t state_i_l1 = cb_state_i.get_write_ptr();
        volatile tt_l1_ptr float* const state_r =
            reinterpret_cast<volatile tt_l1_ptr float*>(state_r_l1);
        volatile tt_l1_ptr float* const state_i =
            reinterpret_cast<volatile tt_l1_ptr float*>(state_i_l1);

        // ── 1. Load full row into STATE (NUM_TILES tiles) ──────────────
        for (uint32_t t = 0; t < NUM_TILES; ++t) {
            const uint32_t page_off = t * kTileBytes;
            noc.async_read(
                in_r_gen, cb_state_r, kTileBytes,
                {.page_id = row, .offset_bytes = page_off}, {.offset_bytes = t * kTileBytes});
            noc.async_read(
                in_i_gen, cb_state_i, kTileBytes,
                {.page_id = row, .offset_bytes = page_off}, {.offset_bytes = t * kTileBytes});
        }
        noc.async_read_barrier();

        // ── 2. Full LOG2_N-bit reversal of the row in place ────────────
        // Index i in [0, N) is (tile_i * 1024 + within_i).
        // Reversed index j = reverse10(within_i) * NUM_TILES
        //                    + reverse_tile_bits(tile_i).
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

        // ── 3. In-tile Stockham stages 0..IN_TILE_STAGES-1 per tile ────
        for (uint32_t t = 0; t < NUM_TILES; ++t) {
            volatile tt_l1_ptr float* const tile_r = state_r + t * kTileElems;
            volatile tt_l1_ptr float* const tile_i = state_i + t * kTileElems;

            for (uint32_t s = 0; s < IN_TILE_STAGES; ++s) {
                const uint32_t stride = 1u << s;
                const uint32_t group_size = stride << 1;
                const uint32_t mask = stride - 1u;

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
                volatile tt_l1_ptr float* const even_r =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_even_r.get_write_ptr());
                volatile tt_l1_ptr float* const even_i =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_even_i.get_write_ptr());
                volatile tt_l1_ptr float* const odd_r =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_odd_r.get_write_ptr());
                volatile tt_l1_ptr float* const odd_i =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_odd_i.get_write_ptr());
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
                cb_even_r.push_back(1);
                cb_even_i.push_back(1);
                cb_odd_r.push_back(1);
                cb_odd_i.push_back(1);

                cb_out0_r.wait_front(1);
                cb_out0_i.wait_front(1);
                cb_out1_r.wait_front(1);
                cb_out1_i.wait_front(1);
                volatile tt_l1_ptr float* const o0r =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_out0_r.get_read_ptr());
                volatile tt_l1_ptr float* const o0i =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_out0_i.get_read_ptr());
                volatile tt_l1_ptr float* const o1r =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_out1_r.get_read_ptr());
                volatile tt_l1_ptr float* const o1i =
                    reinterpret_cast<volatile tt_l1_ptr float*>(cb_out1_i.get_read_ptr());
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
                cb_out0_r.pop_front(1);
                cb_out0_i.pop_front(1);
                cb_out1_r.pop_front(1);
                cb_out1_i.pop_front(1);
            }
        }

        // ── 4. Cross-tile Stockham stages IN_TILE_STAGES..LOG2_N-1 ─────
        // For N=2048 this is a single stage (s=10) pairing tile 0 ↔ tile 1.
        // Full 1024 butterflies per pair.  EVEN gets tile_a's 1024 elements,
        // ODD gets tile_b's 1024 elements, twiddle is exp(-2πi k / 2^(s+1))
        // for k=0..1023 — exactly 1024 unique values fitting one tile.
        for (uint32_t cs = 0; cs < CROSS_TILE_STAGES; ++cs) {
            const uint32_t s = IN_TILE_STAGES + cs;
            const uint32_t stride_tiles = 1u << cs;     // 1 tile for s=10, 2 for s=11, 4 for s=12.
            const uint32_t group_tiles = stride_tiles << 1;
            const uint32_t num_groups = NUM_TILES / group_tiles;

            for (uint32_t g = 0; g < num_groups; ++g) {
                for (uint32_t pi = 0; pi < stride_tiles; ++pi) {
                    const uint32_t tile_a = g * group_tiles + pi;
                    const uint32_t tile_b = tile_a + stride_tiles;

                    // Each pi within a stage uses a DIFFERENT twiddle tile.
                    // Within the first group, tile_a = pi (at offset pi*1024
                    // in the row) uses row twiddle indices (pi*1024 ..
                    // pi*1024 + 1023), which is the (s*TILES_PER_STAGE + pi)-th
                    // tile of the global twiddle table.  For pi=0 this
                    // reduces to the previous Phase 5b.1 code.
                    const uint32_t tw_tile = s * TILES_PER_STAGE + pi;
                    cb_tw_r.reserve_back(1);
                    cb_tw_i.reserve_back(1);
                    noc.async_read(tw_r_gen, cb_tw_r, kTileBytes, {.page_id = tw_tile}, {});
                    noc.async_read(tw_i_gen, cb_tw_i, kTileBytes, {.page_id = tw_tile}, {});
                    noc.async_read_barrier();
                    cb_tw_r.push_back(1);
                    cb_tw_i.push_back(1);

                    volatile tt_l1_ptr float* const a_r = state_r + tile_a * kTileElems;
                    volatile tt_l1_ptr float* const a_i = state_i + tile_a * kTileElems;
                    volatile tt_l1_ptr float* const b_r = state_r + tile_b * kTileElems;
                    volatile tt_l1_ptr float* const b_i = state_i + tile_b * kTileElems;

                    cb_even_r.reserve_back(1);
                    cb_even_i.reserve_back(1);
                    cb_odd_r.reserve_back(1);
                    cb_odd_i.reserve_back(1);
                    volatile tt_l1_ptr float* const even_r =
                        reinterpret_cast<volatile tt_l1_ptr float*>(cb_even_r.get_write_ptr());
                    volatile tt_l1_ptr float* const even_i =
                        reinterpret_cast<volatile tt_l1_ptr float*>(cb_even_i.get_write_ptr());
                    volatile tt_l1_ptr float* const odd_r =
                        reinterpret_cast<volatile tt_l1_ptr float*>(cb_odd_r.get_write_ptr());
                    volatile tt_l1_ptr float* const odd_i =
                        reinterpret_cast<volatile tt_l1_ptr float*>(cb_odd_i.get_write_ptr());
                    for (uint32_t k = 0; k < kTileElems; ++k) {
                        even_r[k] = a_r[k];
                        even_i[k] = a_i[k];
                        odd_r[k] = b_r[k];
                        odd_i[k] = b_i[k];
                    }
                    cb_even_r.push_back(1);
                    cb_even_i.push_back(1);
                    cb_odd_r.push_back(1);
                    cb_odd_i.push_back(1);

                    cb_out0_r.wait_front(1);
                    cb_out0_i.wait_front(1);
                    cb_out1_r.wait_front(1);
                    cb_out1_i.wait_front(1);
                    volatile tt_l1_ptr float* const o0r =
                        reinterpret_cast<volatile tt_l1_ptr float*>(cb_out0_r.get_read_ptr());
                    volatile tt_l1_ptr float* const o0i =
                        reinterpret_cast<volatile tt_l1_ptr float*>(cb_out0_i.get_read_ptr());
                    volatile tt_l1_ptr float* const o1r =
                        reinterpret_cast<volatile tt_l1_ptr float*>(cb_out1_r.get_read_ptr());
                    volatile tt_l1_ptr float* const o1i =
                        reinterpret_cast<volatile tt_l1_ptr float*>(cb_out1_i.get_read_ptr());
                    for (uint32_t k = 0; k < kTileElems; ++k) {
                        a_r[k] = o0r[k];
                        a_i[k] = o0i[k];
                        b_r[k] = o1r[k];
                        b_i[k] = o1i[k];
                    }
                    cb_out0_r.pop_front(1);
                    cb_out0_i.pop_front(1);
                    cb_out1_r.pop_front(1);
                    cb_out1_i.pop_front(1);
                }
            }
        }

        // ── 5. Push full STATE to writer ───────────────────────────────
        cb_state_r.push_back(1);
        cb_state_i.push_back(1);
    }
}
