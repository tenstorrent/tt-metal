// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine with pair lists, reader (compute_moe_routed_combine.cpp; the weight matrices come from the writer,
// combine_weights.hpp). Per token tile: its pair list (face 1 of its combine_row_index tile: count, then
// row << 8 | token << 3 | choice) and, per output column block, the pairs' expert output rows packed 32 per K tile
// (row-major, zeros after the last pair). Tile n + 1's list travels while tile n's rows are read; a K-tile slot of the
// row CB only gets the zero rows its previous use left non-zero.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "combine_order.hpp"

namespace {

constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
constexpr uint32_t K = get_named_compile_time_arg_val("top_k");
constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
constexpr uint32_t DB = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
constexpr uint32_t num_batches = get_named_compile_time_arg_val("num_batches");
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t ROUTE_PAGE = get_named_compile_time_arg_val("route_page_bytes");
constexpr uint32_t I_T = get_named_compile_time_arg_val("index_rows");
constexpr uint32_t I_T_TILES = I_T / 32;
constexpr uint32_t O_LISTS = get_named_compile_time_arg_val("o_index");  // two 1 KB pair-list buffers
constexpr uint32_t O_ZERO = get_named_compile_time_arg_val("o_zero");
constexpr uint32_t ZERO_BYTES = get_named_compile_time_arg_val("zero_bytes");
constexpr uint32_t ROW_SLOTS = get_named_compile_time_arg_val("row_slots");  // K tiles in the row CB
constexpr bool STEP_ORDER = get_named_compile_time_arg_val("step_order") != 0;
constexpr uint32_t RING = get_named_compile_time_arg_val("ring_size");
constexpr uint32_t RING_INDEX = get_named_compile_time_arg_val("ring_index");

constexpr uint32_t BLOCK_BYTES = DB * 32 * 2;  // one row's column block (bf16)
constexpr uint32_t K_TILE_BYTES = 32 * BLOCK_BYTES;
constexpr uint32_t NB = DT / DB;  // column blocks
static_assert(ZERO_BYTES >= K_TILE_BYTES);
static_assert(I_T % 32 == 0 && K <= 8);

uint32_t rows_dirty[ROW_SLOTS];  // per K-tile slot of the row CB: its leading rows that may be non-zero

}  // namespace

void kernel_main() {
    constexpr auto index_args = TensorAccessorArgs<0>();
    constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    const auto index_acc = TensorAccessor(index_args, get_common_arg_val<uint32_t>(0), ROUTE_PAGE);
    const auto y_acc = TensorAccessor(y_args, get_common_arg_val<uint32_t>(2), DT * 32 * 2);

    Noc noc;
    CircularBuffer cbrows(cb_rows), cbs(cb_scratch);
    const uint32_t base = cbs.get_write_ptr();
    uint32_t* zero = reinterpret_cast<uint32_t*>(base + O_ZERO);
    for (uint32_t i = 0; i < ZERO_BYTES / 4; ++i) {
        zero[i] = 0;
    }
    asm volatile("fence" ::: "memory");
    const uint64_t zero_noc = get_noc_addr(base + O_ZERO);
    for (uint32_t s = 0; s < ROW_SLOTS; ++s) {
        rows_dirty[s] = 32;  // unknown contents
    }

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    moe_combine_order::UnitWalk<RING, num_batches, num_units / num_batches, num_cores, STEP_ORDER> walk(
        me, RING_INDEX);
    const uint32_t total = walk.total();
    const auto read_list = [&](uint32_t h) {
        const uint32_t t0 = walk.next() * 32;
        noc.async_read(
            index_acc,
            CoreLocalMem<uint32_t>(base + O_LISTS + h * 1024),
            1024,
            {.page_id = (t0 / I_T) * I_T_TILES + (t0 % I_T) / 32, .offset_bytes = 1024},
            {});
    };

    // K tile q of column block b (32 rows from pair 32 q) into the row CB slot at dst (slots in CB order)
    uint32_t slot = 0;
    const auto read_rows = [&](uint32_t dst, const volatile tt_l1_ptr uint32_t* list, uint32_t npairs, uint32_t b,
                               uint32_t q) {
        const uint32_t p0 = q * 32;
        const uint32_t m = npairs - p0 < 32 ? npairs - p0 : 32;
        for (uint32_t i = 0; i < m; ++i) {
            noc.async_read(
                y_acc,
                CoreLocalMem<uint32_t>(dst + i * BLOCK_BYTES),
                BLOCK_BYTES,
                {.page_id = list[1 + p0 + i] >> 8, .offset_bytes = b * BLOCK_BYTES},
                {});
        }
        if (rows_dirty[slot] > m) {
            noc_async_read(zero_noc, dst + m * BLOCK_BYTES, (rows_dirty[slot] - m) * BLOCK_BYTES);
        }
        rows_dirty[slot] = m;
        slot = slot + 1 == ROW_SLOTS ? 0 : slot + 1;
    };

    if (total == 0) {
        return;
    }
    read_list(0);
    noc.async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t n = 0; n < total; ++n) {
        const volatile tt_l1_ptr uint32_t* list =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base + O_LISTS + (n % 2) * 1024);
        const uint32_t npairs = list[0];
        if (n + 1 < total) {
            read_list((n + 1) % 2);
        }
        const uint32_t kq = npairs == 0 ? 1 : (npairs + 31) / 32;
        const bool ahead = kq * NB <= ROW_SLOTS;  // all of tile n's K tiles fit in the row CB at once
        if (ahead) {
            cbrows.reserve_back(kq * NB * DB);
            const auto& cb = get_local_cb_interface(cb_rows);
            uint32_t dst = cbrows.get_write_ptr();
            for (uint32_t b = 0; b < NB; ++b) {
                for (uint32_t q = 0; q < kq; ++q) {
                    read_rows(dst, list, npairs, b, q);
                    dst += K_TILE_BYTES;
                    if (dst >= cb.fifo_limit) {
                        dst -= cb.fifo_size;
                    }
                }
            }
            noc.async_read_barrier();
            for (uint32_t k = 0; k < kq * NB; ++k) {  // a push wraps only when it ends at the CB's end
                cbrows.push_back(DB);
            }
        } else {
            for (uint32_t b = 0; b < NB; ++b) {
                for (uint32_t q = 0; q < kq; ++q) {
                    cbrows.reserve_back(DB);
                    read_rows(cbrows.get_write_ptr(), list, npairs, b, q);
                    noc.async_read_barrier();
                    cbrows.push_back(DB);
                }
            }
        }
        invalidate_l1_cache();  // tile n + 1's list landed (the barriers above)
    }
}
