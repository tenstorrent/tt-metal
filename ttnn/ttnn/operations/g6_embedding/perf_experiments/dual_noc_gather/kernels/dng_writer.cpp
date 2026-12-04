// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// dual_noc_gather experiment writer (BRISC / NoC1). Derived from the op's g6_embedding_writer.cpp.
//
// gather_mode 0/1: the op's writer unchanged (store_tiles_block per unit).
// gather_mode 2  : this RISC also gathers token rows [split_row, 32) of every unit on NoC1 into the
//   region the reader reserved (published through semaphores, see dng_reader.cpp). Per block k:
//   wait GO >= k+1, issue its half-rows, write out block k-1's tiles while the reads fly, read
//   barrier, LANDED = k+1. Deadlock-free: GO(k) needs compute to have popped block k-2, which needs
//   block k-2's tiles drained, done in iteration k-1.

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
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t width_chunks = get_compile_time_arg_val(2);
    constexpr uint32_t tensor_width_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t gather_mode = get_compile_time_arg_val(5);
    constexpr uint32_t split_row = get_compile_time_arg_val(6);
    constexpr uint32_t block_tile_rows = get_compile_time_arg_val(7);
    constexpr uint32_t tensor_rows_per_image = get_compile_time_arg_val(8);
    constexpr uint32_t tokens_per_image = get_compile_time_arg_val(9);
    constexpr uint32_t weight_page_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t unit_bytes = get_compile_time_arg_val(11);
    constexpr auto out_args = TensorAccessorArgs<12>();
    constexpr auto weight_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_begin = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);
    const uint32_t stagger = get_arg_val<uint32_t>(3);
    const uint32_t weight_addr = get_arg_val<uint32_t>(4);

    const auto out_acc = TensorAccessor(out_args, out_addr, out_page_bytes);
    const uint32_t tile_bytes = get_tile_size(cb_output_tiles);

    auto store_unit = [&](uint32_t j) {
        const uint32_t u = unit_begin + j;
        const uint32_t tile_row = u / width_chunks;
        const uint32_t chunk = u % width_chunks;
        const uint32_t base_tile = tile_row * tensor_width_tiles + chunk * block_width_tiles;
        {
            G6_ZONE("store_wait_front");
            cb_wait_front(cb_output_tiles, block_width_tiles);
        }
        {
            G6_ZONE("store_tiles_block");
            const uint32_t l1_base = get_read_ptr(cb_output_tiles);
            uint32_t k = stagger;
            for (uint32_t i = 0; i < block_width_tiles; ++i) {
                noc_async_write(l1_base + k * tile_bytes, out_acc.get_noc_addr(base_tile + k), tile_bytes);
                if (++k == block_width_tiles) {
                    k = 0;
                }
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_output_tiles, block_width_tiles);
    };

    constexpr bool split = gather_mode == 2 || gather_mode == 3;
    constexpr bool tagged = gather_mode == 3;  // both RISCs on both NoCs: barrier by trid
    constexpr uint32_t my_trid = 2;
    const uint8_t noc_a = noc_index;
    const uint8_t noc_b = 1 - noc_index;

    if constexpr (!split) {
        for (uint32_t j = 0; j < num_units; ++j) {
            store_unit(j);
        }
    } else {
        constexpr uint32_t tile_height = 32;
        constexpr uint32_t chunk_bytes = block_width_tiles * 64;
        constexpr uint32_t slot_bytes = tile_height * sizeof(uint32_t);
        constexpr uint32_t zeros_bytes = MEM_ZEROS_SIZE;
        const auto weight_acc = TensorAccessor(weight_args, weight_addr, weight_page_bytes);
        const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);
        uint32_t inflight[2] = {0, 0};
        if constexpr (tagged) {
            seed_counters(noc_b);
            noc_async_read_set_trid(my_trid, noc_a);
            noc_async_read_set_trid(my_trid, noc_b);
        }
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
        volatile tt_l1_ptr uint32_t* sem_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        volatile tt_l1_ptr uint32_t* sem_landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        volatile tt_l1_ptr uint32_t* sem_wptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
        volatile tt_l1_ptr uint32_t* sem_slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));

        const uint32_t unit_end = unit_begin + num_units;
        const uint32_t num_blocks = (num_units + block_tile_rows - 1) / block_tile_rows;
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

        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            {
                G6_ZONE("wait_go");
                do {
                    invalidate_l1_cache();
                } while (*sem_go < block_idx + 1);
            }
            const uint32_t rows_base = *sem_wptr;
            const uint32_t slots = *sem_slots;
            {
                G6_ZONE("gather_half_block");
                const uint32_t u0 = unit_begin + block_idx * block_tile_rows;
                const uint32_t n = units_in_block(block_idx);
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
                    const uint32_t real_end = valid > split_row ? valid : split_row;
                    const uint32_t col_offset = chunk * chunk_bytes;
                    uint32_t dst = rows_base + k * unit_bytes + split_row * chunk_bytes;
                    for (uint32_t t = split_row; t < real_end; ++t) {
                        if constexpr (tagged) {
                            const uint8_t noc = (t & 1) ? noc_b : noc_a;
                            guard(noc);
                            noc_async_read(weight_acc.get_noc_addr(slot[t], col_offset, noc), dst, chunk_bytes, noc);
                        } else {
                            noc_async_read(weight_acc.get_noc_addr(slot[t], col_offset), dst, chunk_bytes);
                        }
                        dst += chunk_bytes;
                    }
                    for (uint32_t t = real_end; t < tile_height; ++t) {
                        for (uint32_t off = 0; off < chunk_bytes; off += zeros_bytes) {
                            guard(noc_a);
                            const uint32_t left = chunk_bytes - off;
                            noc_async_read(zeros_noc_addr, dst + off, left < zeros_bytes ? left : zeros_bytes);
                        }
                        dst += chunk_bytes;
                    }
                }
            }
            // Drain the previous block's tiles while this block's reads are in flight.
            if (block_idx > 0) {
                const uint32_t j0 = (block_idx - 1) * block_tile_rows;
                const uint32_t n_prev = units_in_block(block_idx - 1);
                for (uint32_t j = j0; j < j0 + n_prev; ++j) {
                    store_unit(j);
                }
            }
            {
                G6_ZONE("gather_half_barrier");
                if constexpr (tagged) {
                    noc_async_read_barrier_with_trid(my_trid, noc_a);
                    noc_async_read_barrier_with_trid(my_trid, noc_b);
                    inflight[0] = inflight[1] = 0;
                } else {
                    noc_async_read_barrier();
                }
            }
            *sem_landed = block_idx + 1;
        }
        if (num_blocks > 0) {
            const uint32_t j0 = (num_blocks - 1) * block_tile_rows;
            for (uint32_t j = j0; j < num_units; ++j) {
                store_unit(j);
            }
        }
    }
    {
        G6_ZONE("store_final_barrier");
        noc_async_write_barrier();
    }
    if constexpr (tagged) {
        noc_async_read_set_trid(0, noc_a);
        noc_async_read_set_trid(0, noc_b);
    }
    if constexpr (gather_mode == 1 || gather_mode == 3) {
        // Another RISC read on this RISC's NoC (all landed: compute consumed every row before the last
        // tile was written). Reseed the dedicated-mode counters so the watcher end-of-kernel asserts hold.
        seed_counters(noc_a);
        seed_counters(noc_b);
    }
}
