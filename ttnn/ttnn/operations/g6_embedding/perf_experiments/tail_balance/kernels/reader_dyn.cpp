// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding reader, tail_balance experiment: DYNAMIC unit claims.
//
// Same gather / padding / index-fetch bodies as the op's reader; what changes is WHICH units a
// core processes. Units are handed out in claims of `claim_units` consecutive units:
//   - claim 0 of core c is static: units [c * G, c * G + G)   (no atomic round trip at start)
//   - every further claim is dynamic: a NoC atomic INCR_GET (returns the pre-increment value)
//     of G on a counter semaphore on one core; the returned value v maps to units
//     [num_cores * G + v, ... + G). v >= num_units - num_cores * G -> no work left.
// The atomic for claim k+1 is issued as soon as claim k is known, so its round trip hides
// under claim k's gather. Each claim is one block (block_tile_rows = G): one index fetch, one
// gather, one read barrier, one push. Every claim is announced to the compute kernel
// (cb_ctrl_compute: {n}) and the writer (cb_ctrl_writer: {first_unit, n}); n = 0 terminates.
//
// Raw NoC atomic (noc_fast_atomic_increment via noc_semaphore_inc + MEM_NOC_ATOMIC_RET_VAL_ADDR):
// no kernel_lib helper exposes a fetch-and-add with returned value; this is the mechanism the
// idea exploits (work stealing removes the location-dependent tail).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_embedding_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_index_slots = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gathered_rows = get_compile_time_arg_val(1);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t width_chunks = get_compile_time_arg_val(3);
    constexpr uint32_t claim_units = get_compile_time_arg_val(4);  // G = block_tile_rows
    constexpr uint32_t index_slot_depth = get_compile_time_arg_val(5);
    constexpr uint32_t tensor_rows_per_image = get_compile_time_arg_val(6);
    constexpr uint32_t tokens_per_image = get_compile_time_arg_val(7);
    constexpr uint32_t index_page_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t weight_page_bytes = get_compile_time_arg_val(9);
    constexpr bool index_is_tile = get_compile_time_arg_val(10) != 0;
    constexpr uint32_t cb_ctrl_compute = get_compile_time_arg_val(11);
    constexpr uint32_t cb_ctrl_writer = get_compile_time_arg_val(12);
    constexpr uint32_t num_units = get_compile_time_arg_val(13);
    constexpr uint32_t num_cores = get_compile_time_arg_val(14);
    constexpr uint32_t counter_x = get_compile_time_arg_val(15);
    constexpr uint32_t counter_y = get_compile_time_arg_val(16);
    constexpr uint32_t counter_sem_id = get_compile_time_arg_val(17);
    constexpr bool dynamic = get_compile_time_arg_val(18) != 0;  // 0: static contiguous claims (ablation)
    constexpr auto index_args = TensorAccessorArgs<19>();
    constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();

    const uint32_t index_addr = get_arg_val<uint32_t>(0);
    const uint32_t weight_addr = get_arg_val<uint32_t>(1);
    const uint32_t core_idx = get_arg_val<uint32_t>(2);
    // static mode only: this core's contiguous unit range (same split as the op)
    const uint32_t static_begin = get_arg_val<uint32_t>(3);
    const uint32_t static_count = get_arg_val<uint32_t>(4);

    constexpr uint32_t tile_height = 32;
    constexpr uint32_t elem_bytes = 2;
    constexpr uint32_t chunk_bytes = block_width_tiles * 32 * elem_bytes;
    constexpr uint32_t slot_bytes = tile_height * sizeof(uint32_t);
    constexpr uint32_t dram_read_align = 64;
    constexpr uint32_t zeros_bytes = MEM_ZEROS_SIZE;
    constexpr uint32_t static_span = num_cores * claim_units;

    const uint32_t unit_bytes = get_tile_size(cb_gathered_rows) * block_width_tiles;
    const auto index_acc = TensorAccessor(index_args, index_addr, index_page_bytes);
    const auto weight_acc = TensorAccessor(weight_args, weight_addr, weight_page_bytes);
    const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t slot_ring_base = get_write_ptr(cb_index_slots);
    const uint64_t counter_noc_addr = get_noc_addr(counter_x, counter_y, get_semaphore(counter_sem_id));
    volatile tt_l1_ptr uint32_t* atomic_ret =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_NOC_ATOMIC_RET_VAL_ADDR);

    auto slot_set_base = [&](uint32_t k) { return slot_ring_base + (k % index_slot_depth) * claim_units * slot_bytes; };
    auto valid_tokens = [&](uint32_t tile_row) {
        const uint32_t r = tile_row % tensor_rows_per_image;
        const uint32_t left = tokens_per_image - r * tile_height;
        return left < tile_height ? left : tile_height;
    };

    auto fetch_index_block = [&](uint32_t u0, uint32_t n, uint32_t base) {
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t u = u0 + k;
            const uint32_t tile_row = u / width_chunks;
            if (k > 0 && (u - 1) / width_chunks == tile_row) {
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

    auto gather_rows_block = [&](uint32_t u0, uint32_t n, uint32_t slots, uint32_t rows_base) {
        G6_ZONE("gather_rows_block");
        uint32_t slot_k = 0;
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t u = u0 + k;
            const uint32_t tile_row = u / width_chunks;
            const uint32_t chunk = u % width_chunks;
            if (!(k > 0 && (u - 1) / width_chunks == tile_row)) {
                slot_k = k;
            }
            volatile tt_l1_ptr uint32_t* slot =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + slot_k * slot_bytes);
            const uint32_t valid = valid_tokens(tile_row);
            const uint32_t col_offset = chunk * chunk_bytes;
            uint32_t dst = rows_base + k * unit_bytes;
            for (uint32_t t = 0; t < valid; ++t) {
                noc_async_read(weight_acc.get_noc_addr(slot[t], col_offset), dst, chunk_bytes);
                dst += chunk_bytes;
            }
            for (uint32_t t = valid; t < tile_height; ++t) {
                for (uint32_t off = 0; off < chunk_bytes; off += zeros_bytes) {
                    const uint32_t left = chunk_bytes - off;
                    noc_async_read(zeros_noc_addr, dst + off, left < zeros_bytes ? left : zeros_bytes);
                }
                dst += chunk_bytes;
            }
        }
    };

    // --- claim source ---
    uint32_t static_next = static_begin;
    const uint32_t static_end = static_begin + static_count;
    auto issue_claim = [&]() {
        if constexpr (dynamic) {
            noc_semaphore_inc(counter_noc_addr, claim_units);
        }
    };
    // Returns the first unit of the next claim (>= num_units: none).
    auto finish_claim = [&]() -> uint32_t {
        if constexpr (dynamic) {
            G6_ZONE("claim_wait");
            noc_async_atomic_barrier();
            return static_span + *atomic_ret;
        } else {
            static_next += claim_units;
            return static_next < static_end ? static_next : num_units;
        }
    };
    auto claim_len = [&](uint32_t u0) -> uint32_t {
        uint32_t end = u0 + claim_units;
        if constexpr (!dynamic) {
            end = end < static_end ? end : static_end;
        }
        end = end < num_units ? end : num_units;
        return end - u0;
    };

    auto announce = [&](uint32_t u0, uint32_t n) {
        cb_reserve_back(cb_ctrl_compute, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl_compute))[0] = n;
        cb_push_back(cb_ctrl_compute, 1);
        cb_reserve_back(cb_ctrl_writer, 1);
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl_writer));
        w[0] = u0;
        w[1] = n;
        cb_push_back(cb_ctrl_writer, 1);
    };

    uint32_t cur;
    if constexpr (dynamic) {
        cur = core_idx * claim_units;
    } else {
        cur = static_count ? static_begin : num_units;
    }
    if (cur < num_units) {
        G6_ZONE("fetch_index_block0_wait");
        fetch_index_block(cur, claim_len(cur), slot_set_base(0));
        if (dynamic && static_span < num_units) {
            issue_claim();
        }
        noc_async_read_barrier();
    }
    uint32_t k = 0;
    while (cur < num_units) {
        const uint32_t n = claim_len(cur);
        announce(cur, n);
        const uint32_t pages = n * block_width_tiles;
        cb_reserve_back(cb_gathered_rows, pages);
        gather_rows_block(cur, n, slot_set_base(k), get_write_ptr(cb_gathered_rows));
        uint32_t next = num_units;
        if (!dynamic || static_span < num_units) {
            next = finish_claim();
        }
        if (next < num_units) {
            fetch_index_block(next, claim_len(next), slot_set_base(k + 1));
            issue_claim();
        }
        {
            G6_ZONE("gather_barrier");
            noc_async_read_barrier();
        }
        cb_push_back(cb_gathered_rows, pages);
        cur = next;
        ++k;
    }
    announce(0, 0);
}
