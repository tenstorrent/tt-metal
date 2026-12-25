// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "index_key_layout.hpp"

void kernel_main() {
    constexpr uint32_t slots = get_compile_time_arg_val(0);
    constexpr uint32_t capacity = get_compile_time_arg_val(1);
    constexpr auto meta_args = TensorAccessorArgs<2>();
    constexpr auto input_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(0), 12);
    auto input = TensorAccessor(input_args, get_arg_val<uint32_t>(1), 128);
    auto scales = TensorAccessor(scale_args, get_arg_val<uint32_t>(2), 4);
    uint32_t chip = get_arg_val<uint32_t>(3), worker = get_arg_val<uint32_t>(4);
    constexpr uint32_t scratch_cb = 6, record_cb = 5, count_cb = 4;
    const uint32_t scratch = (get_write_ptr(scratch_cb) + 63) & ~63u;
    auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    noc_async_read(meta.get_noc_addr(0), scratch, 12);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t slot = words[0], start = words[1], first = start / 2, stop = words[2] / 64 * 32;
    const bool valid = slot < slots && start % 32 == 0 && first <= capacity && stop <= capacity && stop <= first + 2560;
    const uint32_t begin = flash_keys::prefix_tiles(first, chip);
    const uint32_t tile = flash_keys::next_tile(begin, worker);
    const bool incoming = valid && tile < flash_keys::prefix_tiles(stop, chip);
    cb_reserve_back(record_cb, 1);
    auto record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(record_cb));
    record[0] = valid ? slot : slots;
    record[1] = first;
    record[2] = stop;
    cb_push_back(record_cb, 1);
    cb_reserve_back(count_cb, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(count_cb)) = incoming;
    cb_push_back(count_cb, 1);
    if (!incoming) {
        return;
    }
    // At most three new stripes per chip per chunk, hence at most one tile per worker.
    constexpr uint32_t input_cb = 0, scale_cb = 1;
    cb_reserve_back(input_cb, 1);
    cb_reserve_back(scale_cb, 1);
    auto bytes = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(input_cb));
    const uint32_t scale = get_write_ptr(scale_cb);
    const uint32_t absolute = flash_pairs::absolute_row(chip, tile / 4 * 32);
    const uint32_t column = tile % 4 * 32;
    // Each source page starts on a DRAM alignment boundary. Buffer rows separately
    // so outstanding narrow reads have matching source and destination alignment.
    for (uint32_t r = 0; r < 32; ++r) {
        if (absolute + r >= first) {
            const uint32_t src_row = absolute + r - first;
            noc_async_read(input.get_noc_addr(src_row, column), scratch + r * 64 + column % 64, 32);
            const uint32_t face_row = (r / 16) * 512 + (r % 16) * 16;
            noc_async_read(scales.get_noc_addr(src_row), scale + face_row * 4, 4);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t dst = (r / 16) * 128 + (r % 16) * 4;
        const uint32_t src = r * 16 + (column % 64) / 4;
        for (uint32_t j = 0; j < 4; ++j) {
            bytes[dst + j] = absolute + r >= first ? words[src + j] : 0;
            bytes[dst + 64 + j] = absolute + r >= first ? words[src + 4 + j] : 0;
        }
    }
    cb_push_back(input_cb, 1);
    cb_push_back(scale_cb, 1);
}
