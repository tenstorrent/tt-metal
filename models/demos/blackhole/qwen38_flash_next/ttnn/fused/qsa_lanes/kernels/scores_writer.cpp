// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes block scores, writer (BRISC): row u * rows + j of an item's score tile to columns 32 t .. 32 t + 31 of the
// same row of the ROW_MAJOR output; blocks that are not complete at the row's position get -inf (as do whole items).
// Compile-time args: scores.h's six, then TensorAccessorArgs output, positions.
// Runtime args: 0 output, 1 positions addresses, 2 device, 3 core index.
#include "scores.h"
#include "../../kernels/settle.h"

void kernel_main() {
    constexpr uint16_t NEG_INF = 0xFF80;
    constexpr auto out_args = TensorAccessorArgs<6>();
    constexpr auto positions_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const auto positions = TensorAccessor(positions_args, get_arg_val<uint32_t>(1));
    const uint32_t device = get_arg_val<uint32_t>(2), core = get_arg_val<uint32_t>(3);
    const uint32_t fill = get_write_ptr(CB_FILL);
    noc_async_read(positions.get_noc_addr(0), fill, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fill);
    uint32_t position[lanes];
    for (uint32_t u = 0; u < lanes; ++u) {
        position[u] = words[u];
    }
    for (uint32_t w = 0; w < 16; ++w) {
        words[w] = (uint32_t{NEG_INF} << 16) | NEG_INF;
    }
    settle(fill + 15 * 4);
#if defined(OWN_QUERIES)
    cb_reserve_back(CB_Q, devices * KEY_TILES);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_QUERIES)), 1);
    cb_push_back(CB_Q, devices * KEY_TILES);
#endif
    for (uint32_t item = core; item < lanes * tile_rows; item += cores) {
        const uint32_t u = item % lanes, t = item / lanes, first = (t * devices + device) * 32;
        const bool live = item_live(position[u], first / 32);
        uint32_t tile = 0;
        if (live) {
            cb_wait_front(CB_OUT, 1);
            tile = get_read_ptr(CB_OUT);
        }
        uint32_t patched = 0;  // the last value stored to
        for (uint32_t j = 0; j < rows && live; ++j) {
            const uint32_t complete = (position[u] + j + 1) / BLOCK_TOKENS;
            const uint32_t valid = complete <= first ? 0 : complete - first;
            const uint32_t r = u * rows + j;
            const uint32_t row = tile + r / FACE_ROWS * FACE_ROWS * 64 + r % FACE_ROWS * 32;
            for (uint32_t c = valid; c < 32; ++c) {
                patched = row + (c >> 4) * FACE_ROWS * 32 + (c & 15) * 2;
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(patched) = NEG_INF;
            }
        }
        if (patched != 0) {
            settle(patched & ~3u);
        }
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t r = u * rows + j;
            if (live) {
                const uint32_t row = tile + r / FACE_ROWS * FACE_ROWS * 64 + r % FACE_ROWS * 32;
                noc_async_write(row, out.get_noc_addr(r, t * 64), 32);
                noc_async_write(row + FACE_ROWS * 32, out.get_noc_addr(r, t * 64 + 32), 32);
            } else {
                noc_async_write(fill, out.get_noc_addr(r, t * 64), 64);
            }
        }
        if (live) {
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, 1);
        }
    }
    noc_async_write_barrier();
}
