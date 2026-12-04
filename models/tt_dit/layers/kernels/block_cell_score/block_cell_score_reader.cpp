// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_cell_score reader. Once per core: the meta page (real cells per shard) and the constant tiles. Then per pass
// (block_cell_score_units.hpp) the pass's reduced-Q tile rows and the head's gathered reduced K, shard by shard in
// global order, group by group and step by step: per step one batch of KS column tiles (CT tiles each), of which only
// the tiles holding a real cell are read; a group without one is not delivered. Before a batch whose last tile is
// ragged, one fp32 bias tile for it: 0 in the real key columns, EXCLUDED in the pad ones.
//
// With exact matmuls a Q tile takes LANE pages, its planes: page (r * LANE + j) * CT + t is plane j of tile t of row
// r. The tile is read into its plane 0 and the zero constant tile into the others; then the columns of plane j move
// there.
//
// Named compile-time args: q_tile_rows (QT), dim_tiles (CT), block_cells (G), block_tiles (NBPT), cores_per_head,
// grid_x, num_shards, step_tiles (KS), softmax, exact_matmuls, pass_rows (RP). Positional: TensorAccessorArgs of q,
// k, consts and cell_counts. Common runtime args: the four buffer addresses in the same order.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "block_cell_score_units.hpp"

void kernel_main() {
    using namespace block_cell_score;
    constexpr uint32_t QT = get_named_compile_time_arg_val("q_tile_rows");
    constexpr uint32_t CT = get_named_compile_time_arg_val("dim_tiles");
    constexpr uint32_t G = get_named_compile_time_arg_val("block_cells");
    constexpr uint32_t NBPT = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t CPH = get_named_compile_time_arg_val("cores_per_head");
    constexpr uint32_t NX = get_named_compile_time_arg_val("grid_x");
    constexpr uint32_t S = get_named_compile_time_arg_val("num_shards");
    constexpr uint32_t KS = get_named_compile_time_arg_val("step_tiles");
    constexpr bool EXACT = get_named_compile_time_arg_val("exact_matmuls") == 1;
    constexpr uint32_t RP = get_named_compile_time_arg_val("pass_rows");
    constexpr uint32_t QP = EXACT ? LANE : 1;
    constexpr uint32_t N_CONST =
        KSEL + G * (EXACT ? G : 1) + get_named_compile_time_arg_val("softmax") * (EXACT ? LANE : 1);
    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto const_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<const_args.next_compile_time_args_offset()>();

    const uint32_t ci = static_cast<uint32_t>(get_absolute_logical_y()) * NX + get_absolute_logical_x();
    const Rows rows = rows_of_core<QT, CPH>(ci);
    const auto q = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto k = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1));
    const auto consts = TensorAccessor(const_args, get_common_arg_val<uint32_t>(2));
    const auto meta = TensorAccessor(meta_args, get_common_arg_val<uint32_t>(3));

    const uint32_t passes = pass_count<RP>(rows.count);
    const uint32_t nq = rows.count / passes;

    Noc noc;
    CircularBuffer cmeta(cb_meta), cq(cb_q), ck(cb_k), cbias(cb_bias);
    cmeta.reserve_back(1);
    noc.async_read(meta, cmeta, META_BYTES, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    uint32_t real[S];
    for (uint32_t s = 0; s < S; ++s) {
        real[s] = CoreLocalMem<volatile uint32_t>(cmeta.get_write_ptr())[META_SHARDS + s];
    }
    cmeta.push_back(1);

    auto read_pages = [&](const auto& acc, uint32_t cb_id, uint32_t first, uint32_t count) {
        CircularBuffer cb(cb_id);
        cb.reserve_back(count);
        for (uint32_t i = 0; i < count; ++i) {
            noc.async_read(acc, cb, BF16_TILE, {.page_id = first + i}, {.offset_bytes = i * BF16_TILE});
        }
        noc.async_read_barrier();
        cb.push_back(count);
    };
    read_pages(consts, cb_const, 0, N_CONST);

    for (uint32_t pass = 0; pass < passes; ++pass) {
        cq.reserve_back(nq * QP * CT);
        const uint32_t q_first = (rows.head * QT + rows.first + pass * nq) * CT;
        for (uint32_t i = 0; i < nq * CT; ++i) {
            const uint32_t plane0 = (i / CT * QP * CT + i % CT) * BF16_TILE;
            noc.async_read(q, cq, BF16_TILE, {.page_id = q_first + i}, {.offset_bytes = plane0});
            for (uint32_t j = 1; j < QP; ++j) {
                noc.async_read(consts, cq, BF16_TILE, {.page_id = ZERO}, {.offset_bytes = plane0 + j * CT * BF16_TILE});
            }
        }
        noc.async_read_barrier();
        if constexpr (EXACT) {
            for (uint32_t i = 0; i < nq * CT; ++i) {
                const uint32_t plane0 = cq.get_write_ptr() + (i / CT * QP * CT + i % CT) * BF16_TILE;
                CoreLocalMem<volatile uint16_t> from(plane0);
                for (uint32_t j = 1; j < LANE; ++j) {
                    CoreLocalMem<volatile uint16_t> to(plane0 + j * CT * BF16_TILE);
                    for (uint32_t e = j; e < BF16_TILE / 2; e += LANE) {
                        to[e] = from[e];
                        from[e] = 0;
                    }
                }
            }
        }
        cq.push_back(nq * QP * CT);

        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t tiles = real_tiles<QT>(real[s]);
            for (uint32_t c = 0; c < NBPT; ++c) {
                const uint32_t group = group_tiles<G>(tiles, c);
                for (uint32_t t0 = 0; t0 < group; t0 += KS) {
                    const uint32_t n = group - t0 < KS ? group - t0 : KS;
                    if (t0 + KS >= group && group_ragged<G>(real[s], tiles, c)) {
                        cbias.reserve_back(1);
                        CoreLocalMem<volatile uint32_t> bias(cbias.get_write_ptr());
                        const uint32_t real_cols = real[s] & 31;
                        for (uint32_t r = 0; r < 32; ++r) {
                            for (uint32_t col = 0; col < 32; ++col) {
                                bias[tile_word(r, col)] = col < real_cols ? 0u : EXCLUDED;
                            }
                        }
                        cbias.push_back(1);
                    }
                    ck.reserve_back(KS * CT);
                    const uint32_t first = ((rows.head * S + s) * QT + G * c + t0) * CT;
                    for (uint32_t i = 0; i < n * CT; ++i) {
                        noc.async_read(k, ck, BF16_TILE, {.page_id = first + i}, {.offset_bytes = i * BF16_TILE});
                    }
                    noc.async_read_barrier();
                    ck.push_back(KS * CT);
                }
            }
        }
    }
}
