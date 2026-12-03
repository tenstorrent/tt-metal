// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// dual_noc_gather experiment reader (NCRISC). Derived from the op's g6_embedding_reader.cpp
// (read_trid_depth == 0 path only: the op ships READ_TRID_DEPTH = 0).
//
// CT arg gather_mode:
//   0 : baseline - every row read on noc_index (NoC0), one drain barrier per block.
//   1 : NCRISC alternates row reads between NoC0 and NoC1 (row t -> NoC t & 1); barrier on both.
//       NoC1 is used only for reads by this RISC (the writer on BRISC/NoC1 issues only writes),
//       so the dedicated-mode NoC1 read counter is this RISC's alone; it is seeded here with
//       noc_local_state_init(1) because the firmware seeds only NOC_INDEX.
//   2 : split with BRISC - this RISC gathers token rows [0, 16) of every unit on NoC0, the writer
//       kernel gathers rows [16, 32) on NoC1 into the same reserved CB region. Handshake through
//       four semaphores (same-core L1 words): GO = k+1 / WPTR / SLOTS published after this RISC
//       reserved block k, LANDED = k+1 published by the writer once its half of block k landed.
//
// Raw NoC reads, no kernel_lib helper: read_sticks_for_tilize cannot express a gather.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_embedding_zones.hpp"

// Dedicated-NoC mode keeps per-RISC software read/write counters seeded from the NIU only for
// NOC_INDEX; a RISC that also reads on the other NoC (or shares a NoC with the other RISC's reads)
// reseeds them. Dynamic-NoC mode (gather_mode 3) keeps its own per-RISC counters: nothing to do.
FORCE_INLINE void seed_counters(uint8_t noc) {
    if constexpr (noc_mode == DM_DEDICATED_NOC) {
        noc_local_state_init(noc);
    }
}

void kernel_main() {
    constexpr uint32_t cb_index_slots = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gathered_rows = get_compile_time_arg_val(1);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t width_chunks = get_compile_time_arg_val(3);
    constexpr uint32_t block_tile_rows = get_compile_time_arg_val(4);
    constexpr uint32_t index_slot_depth = get_compile_time_arg_val(5);
    constexpr uint32_t tensor_rows_per_image = get_compile_time_arg_val(6);
    constexpr uint32_t tokens_per_image = get_compile_time_arg_val(7);
    constexpr uint32_t index_page_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t weight_page_bytes = get_compile_time_arg_val(9);
    constexpr bool index_is_tile = get_compile_time_arg_val(10) != 0;
    constexpr uint32_t gather_mode = get_compile_time_arg_val(11);
    constexpr uint32_t split_row = get_compile_time_arg_val(12);  // mode 2: first row the writer gathers
    constexpr auto index_args = TensorAccessorArgs<13>();
    constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();

    const uint32_t index_addr = get_arg_val<uint32_t>(0);
    const uint32_t weight_addr = get_arg_val<uint32_t>(1);
    const uint32_t unit_begin = get_arg_val<uint32_t>(2);
    const uint32_t num_units = get_arg_val<uint32_t>(3);

    constexpr uint32_t tile_height = 32;
    constexpr uint32_t elem_bytes = 2;
    constexpr uint32_t chunk_bytes = block_width_tiles * 32 * elem_bytes;
    constexpr uint32_t slot_bytes = tile_height * sizeof(uint32_t);
    constexpr uint32_t dram_read_align = 64;
    constexpr uint32_t zeros_bytes = MEM_ZEROS_SIZE;
    constexpr bool alt_noc = gather_mode == 1 || gather_mode == 3;  // rows alternate NoC0 / NoC1
    constexpr bool split = gather_mode == 2 || gather_mode == 3;    // BRISC gathers rows [split_row, 32)
    constexpr bool tagged = gather_mode == 3;  // both RISCs on both NoCs: barrier by trid, not counters
    constexpr uint32_t my_trid = 1;
    constexpr uint32_t my_rows_end = split ? split_row : tile_height;
    const uint8_t noc_a = noc_index;
    const uint8_t noc_b = 1 - noc_index;

    if constexpr (alt_noc) {
        seed_counters(noc_b);
    }
    if constexpr (tagged) {
        noc_async_read_set_trid(my_trid, noc_a);
        noc_async_read_set_trid(my_trid, noc_b);
    }
    uint32_t inflight[2] = {0, 0};  // tagged reads issued per NoC since the last barrier (mode 3 guard)
    auto guard = [&](uint8_t noc) {
        if constexpr (tagged) {
            if (++inflight[noc] > NOC_MAX_TRANSACTION_ID_COUNT - 1) {
                uint32_t avail;
                while ((avail = noc_available_transactions(noc, my_trid)) < 2) {
                }
                inflight[noc] = NOC_MAX_TRANSACTION_ID_COUNT - avail + 1;
            }
        }
    };
    auto read_barrier = [&]() {
        if constexpr (tagged) {
            noc_async_read_barrier_with_trid(my_trid, noc_a);
            noc_async_read_barrier_with_trid(my_trid, noc_b);
            inflight[0] = inflight[1] = 0;
        } else {
            noc_async_read_barrier();
            if constexpr (alt_noc) {
                noc_async_read_barrier(noc_b);
            }
        }
    };

    const uint32_t unit_bytes = get_tile_size(cb_gathered_rows) * block_width_tiles;
    const auto index_acc = TensorAccessor(index_args, index_addr, index_page_bytes);
    const auto weight_acc = TensorAccessor(weight_args, weight_addr, weight_page_bytes);
    const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);
    const uint64_t zeros_noc_addr_alt = get_noc_addr(MEM_ZEROS_BASE, 1 - noc_index);

    const uint32_t unit_end = unit_begin + num_units;
    const uint32_t num_blocks = (num_units + block_tile_rows - 1) / block_tile_rows;
    const uint32_t slot_ring_base = get_write_ptr(cb_index_slots);

    volatile tt_l1_ptr uint32_t* sem_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem_landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* sem_wptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* sem_slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));

    auto slot_set_base = [&](uint32_t block_idx) {
        return slot_ring_base + (block_idx % index_slot_depth) * block_tile_rows * slot_bytes;
    };
    auto units_in_block = [&](uint32_t block_idx) {
        const uint32_t u0 = unit_begin + block_idx * block_tile_rows;
        const uint32_t left = unit_end - u0;
        return left < block_tile_rows ? left : block_tile_rows;
    };
    auto valid_tokens = [&](uint32_t tile_row) {
        const uint32_t r = tile_row % tensor_rows_per_image;
        const uint32_t left = tokens_per_image - r * tile_height;
        return left < tile_height ? left : tile_height;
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
                guard(noc_a);
                noc_async_read(index_acc.get_noc_addr(tile_id, offset), dst, face_row_bytes);
                if (valid_tokens(tile_row) > face_dim) {
                    guard(noc_a);
                    noc_async_read(
                        index_acc.get_noc_addr(tile_id, offset + face_bytes), dst + face_row_bytes, face_row_bytes);
                }
            } else {
                const uint32_t bytes =
                    (valid_tokens(tile_row) * sizeof(uint32_t) + dram_read_align - 1) & ~(dram_read_align - 1);
                guard(noc_a);
                noc_async_read(index_acc.get_noc_addr(b, r * slot_bytes), dst, bytes);
            }
        }
    };

    auto gather_rows_block = [&](uint32_t block_idx, uint32_t rows_base) {
        G6_ZONE("gather_rows_block");
        const uint32_t u0 = unit_begin + block_idx * block_tile_rows;
        const uint32_t n = units_in_block(block_idx);
        const uint32_t slots = slot_set_base(block_idx);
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
            const uint32_t real_end = valid < my_rows_end ? valid : my_rows_end;
            const uint32_t col_offset = chunk * chunk_bytes;
            uint32_t dst = rows_base + k * unit_bytes;
            for (uint32_t t = 0; t < real_end; ++t) {
                if constexpr (alt_noc) {
                    const uint8_t noc = (t & 1) ? noc_b : noc_a;
                    guard(noc);
                    noc_async_read(weight_acc.get_noc_addr(slot[t], col_offset, noc), dst, chunk_bytes, noc);
                } else {
                    noc_async_read(weight_acc.get_noc_addr(slot[t], col_offset), dst, chunk_bytes);
                }
                dst += chunk_bytes;
            }
            for (uint32_t t = real_end; t < my_rows_end; ++t) {
                for (uint32_t off = 0; off < chunk_bytes; off += zeros_bytes) {
                    guard(noc_a);
                    const uint32_t left = chunk_bytes - off;
                    noc_async_read(zeros_noc_addr, dst + off, left < zeros_bytes ? left : zeros_bytes);
                }
                dst += chunk_bytes;
            }
        }
    };

    {
        G6_ZONE("fetch_index_block0_wait");
        fetch_index_block(0);
        read_barrier();
    }
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t pages = units_in_block(block_idx) * block_width_tiles;
        {
            G6_ZONE("gather_reserve_back");
            cb_reserve_back(cb_gathered_rows, pages);
        }
        const uint32_t wptr = get_write_ptr(cb_gathered_rows);
        if constexpr (split) {
            // Block k's slots landed under the previous barrier; publish region + slots, then GO.
            *sem_wptr = wptr;
            *sem_slots = slot_set_base(block_idx);
            *sem_go = block_idx + 1;
        }
        gather_rows_block(block_idx, wptr);
        // Mode 2/3: block k+1's slot set is the one the writer used for block k-1, which it has
        // finished with (LANDED >= k), since block k-1 was pushed only after that.
        fetch_index_block(block_idx + 1);
        {
            G6_ZONE("gather_barrier");
            read_barrier();
        }
        if constexpr (split) {
            G6_ZONE("wait_writer_half");
            do {
                invalidate_l1_cache();
            } while (*sem_landed < block_idx + 1);
        }
        cb_push_back(cb_gathered_rows, pages);
    }
    if constexpr (tagged) {
        // Every read of both RISCs has landed (the last push waited for LANDED). Untag, and reseed the
        // dedicated-mode counters the other RISC's reads moved (watcher end-of-kernel asserts).
        noc_async_read_set_trid(0, noc_a);
        noc_async_read_set_trid(0, noc_b);
        seed_counters(noc_a);
        seed_counters(noc_b);
    }
}
