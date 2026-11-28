// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// bank_b_forwarder stage 1: the compute stand-in (BRISC). Per K-delivery: wait the B slot, checksum a sample
// of the valid tiles (one word per 64 B, order-dependent -- inside the delay window), hold the slot for
// DELAY32 * rows / 32 cycles (the matmul's K-block time), pop. Push mode: return the ring-slot credit to the
// bank's forwarder. Writes the core's 32-word stats record (NCRISC words 0..15, ours 16..31) to its out page.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t MODE = get_compile_time_arg_val(0);
constexpr uint32_t BLOCK_N = get_compile_time_arg_val(1);
constexpr uint32_t TILE_BYTES = get_compile_time_arg_val(2);
constexpr uint32_t N_ROWS = get_compile_time_arg_val(3);
constexpr uint32_t BLOCK_K = get_compile_time_arg_val(4);
constexpr uint32_t N_FULL = get_compile_time_arg_val(5);
constexpr uint32_t TAIL = get_compile_time_arg_val(6);
constexpr uint32_t DELAY32 = get_compile_time_arg_val(7);
constexpr uint32_t STRIDE = get_compile_time_arg_val(8);
constexpr uint32_t SEM_CONS0 = get_compile_time_arg_val(9);
constexpr uint32_t DEPTH = get_compile_time_arg_val(10);

constexpr uint32_t K_REST = N_ROWS - N_FULL * BLOCK_K;
constexpr uint32_t N_DEL = N_FULL + (K_REST ? TAIL : 0);
constexpr uint32_t SLOT_TILES = BLOCK_K * BLOCK_N;
constexpr uint32_t ROW_PITCH = BLOCK_N * TILE_BYTES;
constexpr uint32_t CB_B = 0, CB_STATS = 2;

FORCE_INLINE uint32_t del_rows(uint32_t d) { return d < N_FULL ? BLOCK_K : K_REST / TAIL; }

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t page = get_arg_val<uint32_t>(1);
    const uint32_t role = get_arg_val<uint32_t>(2);
    const uint32_t w = get_arg_val<uint32_t>(3);
    const uint32_t fx = get_arg_val<uint32_t>(4);
    const uint32_t fy = get_arg_val<uint32_t>(5);

    const uint32_t stats_l1 = get_write_ptr(CB_STATS);
    volatile tt_l1_ptr uint32_t* stats = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stats_l1);
    stats[16] = get_timestamp_32b();
    uint32_t sum = 0;
    if (role != 0) {
        const uint32_t words = w * TILE_BYTES / 4;
        for (uint32_t d = 0; d < N_DEL; ++d) {
            const uint32_t rows = del_rows(d);
            cb_wait_front(CB_B, SLOT_TILES);
            invalidate_l1_cache();
            const uint32_t t = get_timestamp_32b();
            stats[17 + d] = t;
            const uint32_t rd = get_read_ptr(CB_B);
            for (uint32_t k = 0; k < rows; ++k) {
                volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd + k * ROW_PITCH);
                for (uint32_t i = 0; i < words; i += STRIDE) {
                    sum = sum * 31u + p[i];
                }
            }
            const uint32_t hold = DELAY32 * rows / BLOCK_K;
            while (get_timestamp_32b() - t < hold) {
            }
            cb_pop_front(CB_B, SLOT_TILES);
            if constexpr (MODE == 2) {
                if (role == 1) {
                    noc_semaphore_inc(get_noc_addr(fx, fy, get_semaphore(SEM_CONS0 + d % DEPTH)), 1);
                }
            }
        }
    }
    stats[29] = get_timestamp_32b();
    stats[30] = sum;
    stats[31] = role;
    const auto out = TensorAccessor(TensorAccessorArgs<11>(), out_addr, 128);
    noc_async_write(stats_l1, out.get_noc_addr(page), 128);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
