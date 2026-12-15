// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: 110-core FPU-Accelerated 2-Stage Tiled Argmax Writer (BRISC)
// Scans rows 16..31 into cb_part[128..255] in parallel with NCRISC, then sends 256B partial
// to the tile_row root core (4 roots total), which reduces 27-28 partials/row and writes out_tt!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE int32_t bf16_to_key(uint32_t u) {
    return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
}

void kernel_main() {
    const uint32_t out_addr     = get_arg_val<uint32_t>(0);
    const uint32_t tr           = get_arg_val<uint32_t>(1);
    const uint32_t start_nt     = get_arg_val<uint32_t>(2);
    const uint32_t num_nt       = get_arg_val<uint32_t>(3);
    const uint32_t n_valid_rows = get_arg_val<uint32_t>(4);
    const uint32_t g            = get_arg_val<uint32_t>(5);
    const uint32_t n_group      = get_arg_val<uint32_t>(6);
    const uint32_t root_noc_x   = get_arg_val<uint32_t>(7);
    const uint32_t root_noc_y   = get_arg_val<uint32_t>(8);

    constexpr uint32_t V      = get_compile_time_arg_val(0);
    constexpr uint32_t sem_id = get_compile_time_arg_val(1);
    constexpr auto out_args   = TensorAccessorArgs<2>();

    constexpr uint32_t cb_in     = 0;
    constexpr uint32_t cb_max    = 2;
    constexpr uint32_t cb_part   = 3;
    constexpr uint32_t cb_gather = 4;
    constexpr uint32_t cb_done   = 5;

    const auto out_acc = TensorAccessor(out_args, out_addr);
    const uint32_t sem_addr = get_semaphore(sem_id);

    // 1. Wait for TRISC FPU row-maxes of all num_nt tiles
    cb_wait_front(cb_max, num_nt);
    const uint32_t in_base  = get_read_ptr(cb_in);
    const uint32_t max_base = get_read_ptr(cb_max);
    invalidate_l1_cache();

    // 2. Scan rows 16 .. n_valid_rows-1 into cb_part[128..255]
    const uint32_t part_addr = get_write_ptr(cb_part);
    volatile tt_l1_ptr uint32_t* part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(part_addr);

    for (uint32_t r = 16u; r < n_valid_rows; ++r) {
        const uint32_t f2_off = 1024u + (r - 16u) * 32u;
        int32_t best_tm = -100000;
        uint32_t best_t = 0;
        for (uint32_t t = 0; t < num_nt; ++t) {
            uint32_t u = *reinterpret_cast<const uint16_t*>(max_base + t * 2048u + f2_off);
            int32_t k = bf16_to_key(u);
            if (k > best_tm) {
                best_tm = k;
                best_t = t;
            }
        }
        const uint32_t tile_ptr = in_base + best_t * 2048u;
        const uint32_t col_base = (start_nt + best_t) * 32u;
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(tile_ptr + f2_off);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(tile_ptr + 512u + f2_off);
        int32_t best_k = -100000;
        uint32_t best_idx = col_base;
        const uint32_t n_valid_c = (col_base + 32u <= V) ? 32u : (col_base < V ? (V - col_base) : 0u);
        const uint32_t c0_end = (n_valid_c < 16u) ? n_valid_c : 16u;
        for (uint32_t c = 0; c < c0_end; ++c) {
            int32_t k = bf16_to_key(p0[c]);
            if (k > best_k) {
                best_k = k;
                best_idx = col_base + c;
            }
        }
        for (uint32_t c = 16u; c < n_valid_c; ++c) {
            int32_t k = bf16_to_key(p1[c - 16u]);
            if (k > best_k) {
                best_k = k;
                best_idx = col_base + c;
            }
        }
        part[r * 2u + 0u] = static_cast<uint32_t>(best_k);
        part[r * 2u + 1u] = best_idx;
    }

    // 3. Wait for NCRISC rows 0..15, then release cb_max and signal TRISC cb_done
    cb_wait_front(cb_part, 1);
    cb_pop_front(cb_part, 1);
    cb_pop_front(cb_max, num_nt);
    cb_reserve_back(cb_done, 1);
    cb_push_back(cb_done, 1);

    const uint32_t gather_addr = get_write_ptr(cb_gather);

    if (g != 0u) {
        // Worker: write 256B partial to root's cb_gather[g * 256] and increment root's semaphore
        const uint64_t dst_noc = get_noc_addr(root_noc_x, root_noc_y, gather_addr + g * 256u);
        noc_async_write(part_addr, dst_noc, 256u);
        noc_async_write_barrier();
        const uint64_t sem_noc = get_noc_addr(root_noc_x, root_noc_y, sem_addr);
        noc_semaphore_inc(sem_noc, 1u);
        noc_async_atomic_barrier();
    } else {
        // Root (g == 0): wait for all n_group - 1 workers, reduce across g=0..n_group-1, write DRAM out
        volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        if (n_group > 1u) {
            noc_semaphore_wait(sem_ptr, n_group - 1u);
            noc_semaphore_set(sem_ptr, 0u);
        }
        invalidate_l1_cache();

        volatile tt_l1_ptr uint32_t* gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_addr);
        // Reuse cb_max buffer (40KB, now popped) as staging for 32 x 64B DRAM pages
        const uint32_t stage_base = max_base;
        const uint32_t row_base = tr * 32u;

        for (uint32_t r = 0; r < n_valid_rows; ++r) {
            int32_t best_k = static_cast<int32_t>(part[r * 2u + 0u]);
            uint32_t best_idx = part[r * 2u + 1u];
            for (uint32_t gg = 1u; gg < n_group; ++gg) {
                const uint32_t off = gg * 64u + r * 2u;
                int32_t k = static_cast<int32_t>(gather[off]);
                if (k > best_k) {
                    best_k = k;
                    best_idx = gather[off + 1u];
                }
            }
            const uint32_t pg_addr = stage_base + r * 64u;
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pg_addr) = best_idx;
            noc_async_write_page(row_base + r, out_acc, pg_addr);
        }
        noc_async_write_barrier();
    }
}
