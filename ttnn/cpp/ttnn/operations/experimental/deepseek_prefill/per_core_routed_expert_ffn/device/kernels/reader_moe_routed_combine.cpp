// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine, reader. Per token tile (32 rows of combine_row_index / weights): each token's routed pairs
// (row index inside the expert outputs), each with one choice per expert output (num_slices partial rows of a
// hidden-sliced expert), so token i's choice q is pair q / num_slices, slice q % num_slices. Hands on the number of
// choices (the most any token has), per choice a weight tile (column 0, row i: token i's weight, 0 without that choice)
// and, per output column block, the choice's 32 rows (row-major, zeros where a token has no such choice) to the
// compute kernel.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
constexpr uint32_t K = get_named_compile_time_arg_val("top_k");
constexpr uint32_t S = get_named_compile_time_arg_val("num_slices");
constexpr uint32_t N = get_named_compile_time_arg_val("num_rows");
constexpr uint32_t Y_ROWS = get_named_compile_time_arg_val("expert_rows");
constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
constexpr uint32_t DB = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t Q_MAX = get_named_compile_time_arg_val("max_choices");
constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
constexpr uint32_t num_batches = get_named_compile_time_arg_val("num_batches");
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t ROUTE_PAGE = get_named_compile_time_arg_val("route_page_bytes");
constexpr uint32_t ROW_STRIDE = get_named_compile_time_arg_val("row_stride");
// weights_tiled: the weights are moe_router_packed's UINT32 TILE routing ([..., T, 2 K], weight bits in [K, 2 K))
constexpr bool W_TILED = get_named_compile_time_arg_val("weights_tiled") != 0;
constexpr uint32_t W_PAGE = get_named_compile_time_arg_val("weights_page_bytes");
constexpr uint32_t W_T = get_named_compile_time_arg_val("weights_rows");
constexpr uint32_t W_T_TILES = (W_T + 31) / 32;
constexpr uint32_t W_STRIDE = 2 * ROW_STRIDE;  // per token: up to 32 words of weights (or a routing row)
// whole tiles per head: a token tile's routing is whole faces, read as [column face][32 rows][64 bytes]
constexpr bool W_FACES = W_TILED && W_T % 32 == 0;
constexpr uint32_t W_COLUMN_FACES = (2 * K + 15) / 16;
// index_tiled: combine_row_index is a UINT32 TILE [..., T, K] (moe_routing_index's output for tiled ids); with whole
// tiles per T a token tile's rows are faces 0 and 2, read as 32 rows of 64 bytes
constexpr bool I_TILED = get_named_compile_time_arg_val("index_tiled") != 0;
constexpr uint32_t I_T = get_named_compile_time_arg_val("index_rows");
constexpr uint32_t I_T_TILES = (I_T + 31) / 32;
constexpr bool I_FACES = I_TILED && I_T % 32 == 0;
// scratch layout (bytes)
constexpr uint32_t O_INDEX = get_named_compile_time_arg_val("o_index");    // 32 combine_row_index rows
constexpr uint32_t O_WEIGHT = get_named_compile_time_arg_val("o_weight");  // 32 weight rows
constexpr uint32_t O_PAIRS = get_named_compile_time_arg_val("o_pairs");    // per token: its pairs' rows, weights
constexpr uint32_t O_ZERO = get_named_compile_time_arg_val("o_zero");
constexpr uint32_t ZERO_BYTES = get_named_compile_time_arg_val("zero_bytes");

constexpr uint32_t BLOCK_BYTES = DB * 32 * 2;  // one row's column block (bf16)

}  // namespace

void kernel_main() {
    constexpr auto index_args = TensorAccessorArgs<0>();
    constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    const auto index_acc = TensorAccessor(index_args, get_common_arg_val<uint32_t>(0), ROUTE_PAGE);
    const auto weight_acc = TensorAccessor(weight_args, get_common_arg_val<uint32_t>(1), W_PAGE);

    Noc noc;
    CircularBuffer cbrows(cb_rows), cbw(cb_weights), cbmeta(cb_meta), cbs(cb_scratch);
    cbs.reserve_back(1);
    const uint32_t base = cbs.get_write_ptr();
    uint32_t* zero = reinterpret_cast<uint32_t*>(base + O_ZERO);
    for (uint32_t i = 0; i < ZERO_BYTES / 4; ++i) {
        zero[i] = 0;
    }
    asm volatile("fence" ::: "memory");
    const uint64_t zero_noc = get_noc_addr(base + O_ZERO);

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    // the token tiles of each batch (num_units / num_batches) dealt over the cores, batch after batch
    constexpr uint32_t UB = num_units / num_batches;
    constexpr uint32_t BASE = UB / num_cores, REM = UB % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    uint32_t* pair_row = reinterpret_cast<uint32_t*>(base + O_PAIRS);  // [32][K]
    uint32_t* pair_weight = pair_row + 32 * K;                         // [32][K]
    uint32_t* pairs = pair_weight + 32 * K;                            // [32]
    for (uint32_t u_all = 0; u_all < num_batches * count; ++u_all) {
        const uint32_t u = (u_all / count) * UB + start + u_all % count;
        const uint32_t t0 = u * 32;
        const uint32_t tokens = N - t0 < 32 ? N - t0 : 32;
        if constexpr (W_FACES) {
            const uint32_t page = (t0 / W_T) * W_T_TILES + (t0 % W_T) / 32;
            for (uint32_t f = 0; f < W_COLUMN_FACES; ++f) {
                for (uint32_t h = 0; h < 2; ++h) {  // rows 0-15, 16-31
                    noc.async_read(
                        weight_acc,
                        CoreLocalMem<uint32_t>(base + O_WEIGHT + f * 2048 + h * 1024),
                        1024,
                        {.page_id = page, .offset_bytes = (h * 2 + f) * 1024},
                        {});
                }
            }
        }
        if constexpr (I_FACES) {
            static_assert(ROW_STRIDE == 64);
            const uint32_t page = (t0 / I_T) * I_T_TILES + (t0 % I_T) / 32;
            for (uint32_t h = 0; h < 2; ++h) {
                noc.async_read(
                    index_acc,
                    CoreLocalMem<uint32_t>(base + O_INDEX + h * 1024),
                    1024,
                    {.page_id = page, .offset_bytes = h * 2048},
                    {});
            }
        }
        for (uint32_t i = 0; i < tokens; ++i) {
            if constexpr (I_TILED && !I_FACES) {
                const uint32_t row = t0 + i, t = row % I_T;
                noc.async_read(
                    index_acc,
                    CoreLocalMem<uint32_t>(base + O_INDEX + i * ROW_STRIDE),
                    K * 4,
                    {.page_id = (row / I_T) * I_T_TILES + t / 32,
                     .offset_bytes = ((t % 32) / 16) * 2048 + (t % 16) * 64},
                    {});
            } else if constexpr (!I_TILED) {
                noc.async_read(
                    index_acc, CoreLocalMem<uint32_t>(base + O_INDEX + i * ROW_STRIDE), K * 4, {.page_id = t0 + i}, {});
            }
            if constexpr (W_TILED && !W_FACES) {
                // row t of a tile: columns 0-15 in face (t / 16) * 2, 16-31 in the next face, 64 bytes each
                const uint32_t row = t0 + i, t = row % W_T;
                const uint32_t page = (row / W_T) * W_T_TILES + t / 32;
                const uint32_t at = ((t % 32) / 16) * 2048 + (t % 16) * 64;
                for (uint32_t f = 0; f < (2 * K + 15) / 16; ++f) {
                    noc.async_read(
                        weight_acc,
                        CoreLocalMem<uint32_t>(base + O_WEIGHT + i * W_STRIDE + f * 64),
                        64,
                        {.page_id = page, .offset_bytes = at + f * 1024},
                        {});
                }
            } else if constexpr (!W_TILED) {
                noc.async_read(
                    weight_acc, CoreLocalMem<uint32_t>(base + O_WEIGHT + i * W_STRIDE), K * 4, {.page_id = t0 + i}, {});
            }
        }
        noc.async_read_barrier();
        asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines; keep the loads below after it

        uint32_t choices = 1;
        for (uint32_t i = 0; i < 32; ++i) {
            pairs[i] = 0;
            if (i >= tokens) {
                continue;
            }
            const uint32_t* index = reinterpret_cast<const uint32_t*>(base + O_INDEX + i * ROW_STRIDE);
            const uint32_t* row = reinterpret_cast<const uint32_t*>(base + O_WEIGHT + i * (W_FACES ? 64 : W_STRIDE));
            const auto weight = [&](uint32_t j) {
                if constexpr (W_FACES) {
                    return row[((K + j) / 16) * 512 + (K + j) % 16];  // column face (K + j) / 16: 2048 bytes apart
                }
                return row[(W_TILED ? K : 0) + j];
            };
            for (uint32_t j = 0; j < K; ++j) {
                if (index[j] < Y_ROWS) {  // else not routed to an expert here
                    pair_row[i * K + pairs[i]] = index[j];
                    pair_weight[i * K + pairs[i]] = weight(j);
                    ++pairs[i];
                }
            }
            choices = pairs[i] * S > choices ? pairs[i] * S : choices;
        }

        cbmeta.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbmeta.get_write_ptr()) = choices;
        asm volatile("fence" ::: "memory");
        cbmeta.push_back(1);

        // weights: tile q, row i, column 0 (rows 0-15 in face 0, 16-31 in face 2)
        cbw.reserve_back(Q_MAX);
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
        for (uint32_t q = 0; q < choices; ++q) {
            for (uint32_t i = 0; i < 32; ++i) {
                w[q * 1024 + (i >> 4) * 512 + (i & 15) * 16] = q < pairs[i] * S ? pair_weight[i * K + q / S] : 0;
            }
        }
        asm volatile("fence" ::: "memory");
        cbw.push_back(Q_MAX);

        for (uint32_t b = 0; b < DT / DB; ++b) {
            for (uint32_t q = 0; q < choices; ++q) {
                const auto y_acc = TensorAccessor(y_args, get_common_arg_val<uint32_t>(2 + q % S), DT * 32 * 2);
                cbrows.reserve_back(DB);
                const uint32_t dst = cbrows.get_write_ptr();
                for (uint32_t i = 0; i < 32; ++i) {
                    if (q < pairs[i] * S) {
                        noc.async_read(
                            y_acc,
                            CoreLocalMem<uint32_t>(dst + i * BLOCK_BYTES),
                            BLOCK_BYTES,
                            {.page_id = pair_row[i * K + q / S], .offset_bytes = b * BLOCK_BYTES},
                            {});
                    } else {
                        noc_async_read(zero_noc, dst + i * BLOCK_BYTES, BLOCK_BYTES);
                    }
                }
                noc.async_read_barrier();
                cbrows.push_back(DB);
            }
        }
    }
}
