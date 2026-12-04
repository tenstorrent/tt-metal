// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_cell_score writer, per pass over the core's rows (block_cell_score_units.hpp). Without softmax, after the K
// pass compute hands over one statistics tile per resident Q tile row (column 0 = the row reference of each cell) and
// gets one factor tile back, the same tile with column 0 replaced by the reference common to the cell's block: the
// largest reference of the block's real cells, or PAD_REF for a pad cell (its factor exp(scale (ref - PAD_REF)) is 0).
//
// Then, per weight column tile j and resident row r, one fp32 tile from compute whose rows [0, 32 / G) are the block
// rows of Q tile row i = first + r. They are stored as a partial tile, two runs of (32 / G) * 64 B (left and right
// face), into rows [(i % G) * 32 / G, +32 / G) of tile (head, i / G, j) of weights [1, H, nb_pad, S * nb_pad].
//
// Named compile-time args: as the reader. Positional: TensorAccessorArgs of weights and cell_counts.
// Common runtime args: 0 weights address, 1 cell_counts address.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "block_cell_score_units.hpp"

namespace {
// fp32 bits as an integer with the same order (no NaN).
inline int32_t order_key(uint32_t bits) {
    return (bits >> 31) ? -static_cast<int32_t>(bits & 0x7FFFFFFFu) : static_cast<int32_t>(bits);
}
}  // namespace

void kernel_main() {
    using namespace block_cell_score;
    constexpr uint32_t QT = get_named_compile_time_arg_val("q_tile_rows");
    constexpr uint32_t G = get_named_compile_time_arg_val("block_cells");
    constexpr uint32_t NBPT = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t CPH = get_named_compile_time_arg_val("cores_per_head");
    constexpr uint32_t NX = get_named_compile_time_arg_val("grid_x");
    constexpr uint32_t S = get_named_compile_time_arg_val("num_shards");
    constexpr bool SOFTMAX = get_named_compile_time_arg_val("softmax") == 1;
    constexpr uint32_t RP = get_named_compile_time_arg_val("pass_rows");
    constexpr uint32_t NBGT = S * NBPT;
    constexpr uint32_t BAND_ROWS = 32 / G;
    constexpr uint32_t RUN_BYTES = BAND_ROWS * 64;
    constexpr uint32_t FACE_BYTES = 1024;
    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto meta_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t ci = static_cast<uint32_t>(get_absolute_logical_y()) * NX + get_absolute_logical_x();
    const Rows rows = rows_of_core<QT, CPH>(ci);
    const auto weights = TensorAccessor(w_args, get_common_arg_val<uint32_t>(0));
    [[maybe_unused]] const auto meta = TensorAccessor(meta_args, get_common_arg_val<uint32_t>(1));

    const uint32_t passes = pass_count<RP>(rows.count);
    const uint32_t nq = rows.count / passes;

    Noc noc;
    CircularBuffer cw(cb_w);
    [[maybe_unused]] uint32_t local_real = 0;
    if constexpr (!SOFTMAX) {
        CircularBuffer cmeta(cb_meta_w);
        cmeta.reserve_back(1);
        noc.async_read(meta, cmeta, META_BYTES, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        local_real = CoreLocalMem<volatile uint32_t>(cmeta.get_write_ptr())[META_LOCAL];
    }

    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t first_row = rows.first + pass * nq;
        if constexpr (!SOFTMAX) {
            CircularBuffer cstat(cb_stat), cfac(cb_fac);
            cstat.wait_front(nq);
            cfac.reserve_back(nq);
            for (uint32_t r = 0; r < nq; ++r) {
                CoreLocalMem<volatile uint32_t> src(cstat.get_read_ptr() + r * FP32_TILE);
                CoreLocalMem<volatile uint32_t> dst(cfac.get_write_ptr() + r * FP32_TILE);
                for (uint32_t w = 0; w < FP32_TILE / 4; ++w) {
                    dst[w] = src[w];
                }
                const uint32_t cell0 = (first_row + r) * 32;
                for (uint32_t m0 = 0; m0 < 32; m0 += G) {
                    bool any = false;
                    int32_t best = 0;
                    for (uint32_t m = m0; m < m0 + G && cell0 + m < local_real; ++m) {
                        const int32_t key = order_key(src[tile_word(m, 0)]);
                        best = (any && best > key) ? best : key;
                        any = true;
                    }
                    const uint32_t common =
                        best < 0 ? (0x80000000u | static_cast<uint32_t>(-best)) : static_cast<uint32_t>(best);
                    for (uint32_t m = m0; m < m0 + G; ++m) {
                        dst[tile_word(m, 0)] = cell0 + m < local_real ? common : PAD_REF;
                    }
                }
            }
            cfac.push_back(nq);
            cstat.pop_front(nq);
        }

        for (uint32_t j = 0; j < NBGT; ++j) {
            cw.wait_front(nq);
            for (uint32_t r = 0; r < nq; ++r) {
                const uint32_t i = first_row + r;
                const uint32_t row0 = (i % G) * BAND_ROWS;
                const uint32_t src = cw.get_read_ptr() + r * FP32_TILE;
                const uint32_t page = (rows.head * NBPT + i / G) * NBGT + j;
                const uint32_t offset = (row0 >> 4) * 2 * FACE_BYTES + (row0 & 15) * 64;
                for (uint32_t face = 0; face < 2; ++face) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(src + face * FACE_BYTES),
                        weights,
                        RUN_BYTES,
                        {},
                        {.page_id = page, .offset_bytes = offset + face * FACE_BYTES});
                }
            }
            noc.async_write_barrier();
            cw.pop_front(nq);
        }
    }
}
