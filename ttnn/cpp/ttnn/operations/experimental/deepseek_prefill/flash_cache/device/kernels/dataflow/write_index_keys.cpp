// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "index_key_layout.hpp"

void kernel_main() {
    constexpr uint32_t slots = get_compile_time_arg_val(0), capacity = get_compile_time_arg_val(1);
    constexpr auto store_args = TensorAccessorArgs<2>();
    constexpr auto live_args = TensorAccessorArgs<store_args.next_compile_time_args_offset()>();
    constexpr auto rank_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();
    constexpr uint32_t size = flash_keys::tile_bytes;
    auto store = TensorAccessor(store_args, get_arg_val<uint32_t>(0), size);
    auto live = TensorAccessor(live_args, get_arg_val<uint32_t>(1), size);
    auto rank = TensorAccessor(rank_args, get_arg_val<uint32_t>(2), 4);
    const uint32_t chip = get_arg_val<uint32_t>(3), worker = get_arg_val<uint32_t>(4);
    cb_wait_front(5, 1);
    auto meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
    const uint32_t slot = meta[0], first = meta[1], stop = meta[2];
    cb_pop_front(5, 1);
    if (slot >= slots) {
        return;
    }
    const uint32_t buf = (get_write_ptr(7) + 63) & ~63u;
    if (worker == 0) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf) = stop ? stop : 1;
        noc_async_write(buf, rank.get_noc_addr(0), 4);
        noc_async_write_barrier();
    }
    const uint32_t base = slot * (flash_pairs::stride(capacity) / 32 * 4);
    const uint32_t end = flash_keys::prefix_tiles(stop, chip);
    for (uint32_t tile = worker; tile < end; tile += flash_keys::workers) {
        const uint32_t row = flash_pairs::absolute_row(chip, tile / 4 * 32);
        if (row + 32 <= first) {
            noc_async_read(store.get_noc_addr(base + tile), buf, size);
            noc_async_read_barrier();
            noc_async_write(buf, live.get_noc_addr(tile), size);
            noc_async_write_barrier();
            continue;
        }
        cb_wait_front(3, 1);
        const auto packed = get_read_ptr(3);
        if (row < first) {
            // A half-stripe rewind retains the first 16 rows: two 16-byte
            // exponent faces and two 256-byte data faces. Read the whole old
            // tile into aligned scratch, then splice at word granularity.
            noc_async_read(store.get_noc_addr(base + tile), buf, size);
            noc_async_read_barrier();
            invalidate_l1_cache();
            auto old = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
            auto dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(packed);
            for (uint32_t j = 0; j < 8; ++j) {
                dst[j] = old[j];
            }
            for (uint32_t j = 16; j < 144; ++j) {
                dst[j] = old[j];
            }
        }
        noc_async_write(packed, store.get_noc_addr(base + tile), size);
        noc_async_write(packed, live.get_noc_addr(tile), size);
        noc_async_write_barrier();
        cb_pop_front(3, 1);
    }
}
