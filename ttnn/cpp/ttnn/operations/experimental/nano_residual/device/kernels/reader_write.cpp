// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
FORCE_INLINE uint32_t tile_elem_index(uint32_t row, uint32_t col) {
    return ((row < 16 ? 0u : 2u) + (col < 16 ? 0u : 1u)) * 256u + (row & 15u) * 16u + (col & 15u);
}

void generate_three_row_factors(uint32_t cb, uint32_t f0, uint32_t f1, uint32_t f2) {
    cb_reserve_back(cb, 1);
    volatile tt_l1_ptr uint16_t* ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb));
    const uint16_t factors[3] = {static_cast<uint16_t>(f0), static_cast<uint16_t>(f1), static_cast<uint16_t>(f2)};
    for (uint32_t row = 0; row < 32; ++row) {
        const uint16_t value = row < 3 ? factors[row] : 0;
        for (uint32_t col = 0; col < 32; ++col) {
            ptr[tile_elem_index(row, col)] = value;
        }
    }
    cb_push_back(cb, 1);
}

void replicate_update_rows(uint32_t cb) {
    volatile tt_l1_ptr uint16_t* ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb));
    for (uint32_t row = 1; row < 3; ++row) {
        for (uint32_t col = 0; col < 32; ++col) {
            ptr[tile_elem_index(row, col)] = ptr[tile_elem_index(0, col)];
        }
    }
    for (uint32_t row = 3; row < 32; ++row) {
        for (uint32_t col = 0; col < 32; ++col) {
            ptr[tile_elem_index(row, col)] = 0;
        }
    }
}
}  // namespace

void kernel_main() {
    const uint32_t streams_addr = get_arg_val<uint32_t>(0);
    const uint32_t update_addr = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(3);
    const uint32_t retention0 = get_arg_val<uint32_t>(4);
    const uint32_t retention1 = get_arg_val<uint32_t>(5);
    const uint32_t retention2 = get_arg_val<uint32_t>(6);
    const uint32_t write0 = get_arg_val<uint32_t>(7);
    const uint32_t write1 = get_arg_val<uint32_t>(8);
    const uint32_t write2 = get_arg_val<uint32_t>(9);

    constexpr auto streams_args = TensorAccessorArgs<0>();
    constexpr auto update_args = TensorAccessorArgs<streams_args.next_compile_time_args_offset()>();
    const auto streams = TensorAccessor(streams_args, streams_addr);
    const auto update = TensorAccessor(update_args, update_addr);
    constexpr uint32_t page_bytes = 2048;
    constexpr uint32_t cb_streams = 0;
    constexpr uint32_t cb_update = 1;
    constexpr uint32_t cb_retention = 2;
    constexpr uint32_t cb_write = 3;

    generate_three_row_factors(cb_retention, retention0, retention1, retention2);
    generate_three_row_factors(cb_write, write0, write1, write2);
    Noc noc;
    DataflowBuffer stream_buffer(cb_streams);
    DataflowBuffer update_buffer(cb_update);
    for (uint32_t tile = 0; tile < num_tiles; ++tile) {
        stream_buffer.reserve_back(1);
        update_buffer.reserve_back(1);
        noc.async_read(streams, stream_buffer, page_bytes, {.page_id = start_tile + tile}, {.offset_bytes = 0});
        noc.async_read(update, update_buffer, page_bytes, {.page_id = start_tile + tile}, {.offset_bytes = 0});
        noc.async_read_barrier();
        replicate_update_rows(cb_update);
        stream_buffer.push_back(1);
        update_buffer.push_back(1);
    }
}
