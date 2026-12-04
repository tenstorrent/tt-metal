// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// tail_static reader (NCRISC / NoC0): the op's reader (full-barrier block schedule, read_trid_depth 0)
// turned into one templated phase, run twice per core:
//   phase 1 (main): whole units, unit u = (tile_row = (u / ts) / wc, chunk = (u / ts) % wc), CT shape of the op.
//   phase 2 (tail): pieces of the remainder tile-rows, piece p = (tile_row = tail_row0 + (p / ts_t) / wc_t,
//                   chunk = (p / ts_t) % wc_t, token band = p % ts_t), width tail_w tiles.
// A tail block is at most 40/tail_w... pieces so that it never crosses the end of cb_gathered_rows
// (host keeps tail_w * tail_block == main block_width_tiles and the CB a multiple of it).
// Raw NoC reads as in the op (no helper issues a gather; op_design.md -> Helpers considered and rejected).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_embedding_zones.hpp"

constexpr uint32_t cb_index_slots = get_compile_time_arg_val(0);
constexpr uint32_t cb_gathered_rows = get_compile_time_arg_val(1);
constexpr uint32_t main_w = get_compile_time_arg_val(2);
constexpr uint32_t main_wc = get_compile_time_arg_val(3);
constexpr uint32_t main_block = get_compile_time_arg_val(4);
constexpr uint32_t index_slot_depth = get_compile_time_arg_val(5);
constexpr uint32_t tensor_rows_per_image = get_compile_time_arg_val(6);
constexpr uint32_t tokens_per_image = get_compile_time_arg_val(7);
constexpr uint32_t index_page_bytes = get_compile_time_arg_val(8);
constexpr uint32_t weight_page_bytes = get_compile_time_arg_val(9);
constexpr bool index_is_tile = get_compile_time_arg_val(10) != 0;
constexpr uint32_t main_ts = get_compile_time_arg_val(11);
constexpr bool main_dual = get_compile_time_arg_val(12) != 0;
constexpr uint32_t tail_w = get_compile_time_arg_val(13);
constexpr uint32_t tail_wc = get_compile_time_arg_val(14);
constexpr uint32_t tail_block = get_compile_time_arg_val(15);
constexpr uint32_t tail_ts = get_compile_time_arg_val(16);
constexpr uint32_t tail_row0 = get_compile_time_arg_val(17);
constexpr uint32_t slot_ring_stride = get_compile_time_arg_val(18);  // slots per ring block (max of the phases)
constexpr auto index_args = TensorAccessorArgs<19>();
constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();

constexpr uint32_t tile_height = 32;
constexpr uint32_t slot_bytes = tile_height * sizeof(uint32_t);
constexpr uint32_t dram_read_align = 64;

inline uint32_t valid_tokens(uint32_t tile_row) {
    const uint32_t r = tile_row % tensor_rows_per_image;
    const uint32_t left = tokens_per_image - r * tile_height;
    return left < tile_height ? left : tile_height;
}

template <
    uint32_t bw,
    uint32_t wc,
    uint32_t block_tile_rows,
    uint32_t token_split,
    bool dual_noc,
    typename IA,
    typename WA>
void run_phase(
    const IA& index_acc,
    const WA& weight_acc,
    uint32_t unit_begin,
    uint32_t num_units,
    uint32_t tile_row_base,
    uint32_t slot_ring_base,
    uint64_t zeros_noc_addr) {
    if (num_units == 0) {
        return;
    }
    constexpr uint32_t elem_bytes = 2;
    constexpr uint32_t chunk_bytes = bw * 32 * elem_bytes;
    constexpr uint32_t zeros_bytes = MEM_ZEROS_SIZE;
    constexpr uint32_t sub_rows = tile_height / token_split;
    static_assert(sub_rows * token_split == tile_height, "token_split must divide 32");
    const uint32_t unit_bytes = get_tile_size(cb_gathered_rows) * bw;
    const uint8_t row_noc_b = 1 - noc_index;

    const uint32_t unit_end = unit_begin + num_units;
    const uint32_t num_blocks = (num_units + block_tile_rows - 1) / block_tile_rows;

    auto slot_set_base = [&](uint32_t block_idx) {
        return slot_ring_base + (block_idx % index_slot_depth) * slot_ring_stride * slot_bytes;
    };
    auto units_in_block = [&](uint32_t block_idx) {
        const uint32_t u0 = unit_begin + block_idx * block_tile_rows;
        const uint32_t left = unit_end - u0;
        return left < block_tile_rows ? left : block_tile_rows;
    };

    auto fetch_index_block = [&](uint32_t block_idx) {
        if (block_idx >= num_blocks) {
            return;
        }
        const uint32_t u0 = unit_begin + block_idx * block_tile_rows;
        const uint32_t n = units_in_block(block_idx);
        const uint32_t base = slot_set_base(block_idx);
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t u = u0 + k;
            const uint32_t tile_row = tile_row_base + (u / token_split) / wc;
            if (k > 0 && tile_row_base + ((u - 1) / token_split) / wc == tile_row) {
                continue;
            }
            const uint32_t b = tile_row / tensor_rows_per_image;
            const uint32_t r = tile_row % tensor_rows_per_image;
            const uint32_t dst = base + k * slot_bytes;
            if constexpr (index_is_tile) {
                constexpr uint32_t face_dim = 16;
                constexpr uint32_t face_row_bytes = face_dim * sizeof(uint32_t);
                constexpr uint32_t face_bytes = face_dim * face_row_bytes;
                const uint32_t tile_id = (b / tile_height) * tensor_rows_per_image + r;
                const uint32_t row = b % tile_height;
                const uint32_t offset = (row >= face_dim ? 2 * face_bytes : 0) + (row % face_dim) * face_row_bytes;
                noc_async_read(index_acc.get_noc_addr(tile_id, offset), dst, face_row_bytes);
                if (valid_tokens(tile_row) > face_dim) {
                    noc_async_read(
                        index_acc.get_noc_addr(tile_id, offset + face_bytes), dst + face_row_bytes, face_row_bytes);
                }
            } else {
                const uint32_t bytes =
                    (valid_tokens(tile_row) * sizeof(uint32_t) + dram_read_align - 1) & ~(dram_read_align - 1);
                noc_async_read(index_acc.get_noc_addr(b, r * slot_bytes), dst, bytes);
            }
        }
    };

    auto gather_rows_block = [&](uint32_t block_idx, uint32_t rows_base) {
        const uint32_t u0 = unit_begin + block_idx * block_tile_rows;
        const uint32_t n = units_in_block(block_idx);
        const uint32_t slots = slot_set_base(block_idx);
        uint32_t slot_k = 0;
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t u = u0 + k;
            const uint32_t wu = u / token_split;
            const uint32_t t0 = (u % token_split) * sub_rows;
            const uint32_t t1 = t0 + sub_rows;
            const uint32_t tile_row = tile_row_base + wu / wc;
            const uint32_t chunk = wu % wc;
            if (!(k > 0 && tile_row_base + ((u - 1) / token_split) / wc == tile_row)) {
                slot_k = k;
            }
            volatile tt_l1_ptr uint32_t* slot =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + slot_k * slot_bytes);
            const uint32_t valid = valid_tokens(tile_row);
            const uint32_t col_offset = chunk * chunk_bytes;
            uint32_t dst = rows_base + k * unit_bytes + t0 * chunk_bytes;
            const uint32_t t_valid = valid < t1 ? valid : t1;
            for (uint32_t t = t0; t < t_valid; ++t) {
                if constexpr (dual_noc) {
                    const uint8_t noc = (t & 1) ? row_noc_b : noc_index;
                    noc_async_read(weight_acc.get_noc_addr(slot[t], col_offset, noc), dst, chunk_bytes, noc);
                } else {
                    noc_async_read(weight_acc.get_noc_addr(slot[t], col_offset), dst, chunk_bytes);
                }
                dst += chunk_bytes;
            }
            for (uint32_t t = (t_valid > t0 ? t_valid : t0); t < t1; ++t) {
                for (uint32_t off = 0; off < chunk_bytes; off += zeros_bytes) {
                    const uint32_t left = chunk_bytes - off;
                    noc_async_read(zeros_noc_addr, dst + off, left < zeros_bytes ? left : zeros_bytes);
                }
                dst += chunk_bytes;
            }
        }
    };

    fetch_index_block(0);
    noc_async_read_barrier();
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t pages = units_in_block(block_idx) * bw;
        cb_reserve_back(cb_gathered_rows, pages);
        gather_rows_block(block_idx, get_write_ptr(cb_gathered_rows));
        fetch_index_block(block_idx + 1);
        noc_async_read_barrier();
        if constexpr (dual_noc) {
            noc_async_read_barrier(row_noc_b);
        }
        cb_push_back(cb_gathered_rows, pages);
    }
}

void kernel_main() {
    const uint32_t index_addr = get_arg_val<uint32_t>(0);
    const uint32_t weight_addr = get_arg_val<uint32_t>(1);
    const uint32_t main_begin = get_arg_val<uint32_t>(2);
    const uint32_t main_n = get_arg_val<uint32_t>(3);
    const uint32_t tail_begin = get_arg_val<uint32_t>(4);
    const uint32_t tail_n = get_arg_val<uint32_t>(5);
    const uint32_t tail_first = get_arg_val<uint32_t>(6);  // 1: run the tail pieces before the main units

    const auto index_acc = TensorAccessor(index_args, index_addr, index_page_bytes);
    const auto weight_acc = TensorAccessor(weight_args, weight_addr, weight_page_bytes);
    const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);
    if constexpr (main_dual) {
        noc_local_state_init(1 - noc_index);
    }
    const uint32_t ring = get_write_ptr(cb_index_slots);
    if (tail_first) {
        run_phase<tail_w, tail_wc, tail_block, tail_ts, false>(
            index_acc, weight_acc, tail_begin, tail_n, tail_row0, ring, zeros_noc_addr);
    }
    run_phase<main_w, main_wc, main_block, main_ts, main_dual>(
        index_acc, weight_acc, main_begin, main_n, 0, ring, zeros_noc_addr);
    if (!tail_first) {
        run_phase<tail_w, tail_wc, tail_block, tail_ts, false>(
            index_acc, weight_acc, tail_begin, tail_n, tail_row0, ring, zeros_noc_addr);
    }
}
