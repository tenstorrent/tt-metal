// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp"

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
}  // namespace

void kernel_main() {
    const uint32_t streams_addr = get_arg_val<uint32_t>(0);
    const uint32_t weight_addr = get_arg_val<uint32_t>(1);
    const uint32_t read0 = get_arg_val<uint32_t>(2);
    const uint32_t read1 = get_arg_val<uint32_t>(3);
    const uint32_t read2 = get_arg_val<uint32_t>(4);
    const uint32_t epsilon = get_arg_val<uint32_t>(5);

    constexpr uint32_t width_tiles = get_compile_time_arg_val(0);
    constexpr auto streams_args = TensorAccessorArgs<1>();
    constexpr auto weight_args = TensorAccessorArgs<streams_args.next_compile_time_args_offset()>();
    const auto streams = TensorAccessor(streams_args, streams_addr);
    const auto weight = TensorAccessor(weight_args, weight_addr);
    constexpr uint32_t page_bytes = 2048;

    constexpr uint32_t cb_streams = 0;
    constexpr uint32_t cb_weight = 1;
    constexpr uint32_t cb_factors = 2;
    constexpr uint32_t cb_scaler_row = 3;
    constexpr uint32_t cb_scaler_col = 4;
    constexpr uint32_t cb_epsilon = 5;
    constexpr uint32_t cb_x2 = 8;
    constexpr uint32_t cb_stats = 9;

    generate_three_row_factors(cb_factors, read0, read1, read2);
    generate_bcast_row_scalar(CircularBuffer(cb_scaler_row), 0x3f803f80);
    generate_bcast_col_scalar(CircularBuffer(cb_scaler_col), 0x39ab39ab);
    generate_bcast_col_scalar(CircularBuffer(cb_epsilon), epsilon | (epsilon << 16));

    Noc noc;
    DataflowBuffer stream_buffer(cb_streams);
    DataflowBuffer weight_buffer(cb_weight);
    for (uint32_t tile = 0; tile < width_tiles; ++tile) {
        stream_buffer.reserve_back(1);
        noc.async_read(streams, stream_buffer, page_bytes, {.page_id = tile}, {.offset_bytes = 0});
        noc.async_read_barrier();
        stream_buffer.push_back(1);
    }

    // Sum only row zero of each squared tile (96 * 32 = hidden elements).
    DataflowBuffer x2_buffer(cb_x2);
    x2_buffer.wait_front(width_tiles);
    volatile tt_l1_ptr uint16_t* x2 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_read_ptr(cb_x2));
    float sum = 0.0f;
    for (uint32_t tile = 0; tile < width_tiles; ++tile) {
        const uint32_t base = tile * 1024;
        for (uint32_t half = 0; half < 2; ++half) {
            for (uint32_t col = 0; col < 16; ++col) {
                const uint16_t value = x2[base + half * 256 + col];
                union {
                    uint32_t bits;
                    float value;
                } converted = {static_cast<uint32_t>(value) << 16};
                sum += converted.value;
            }
        }
    }
    x2_buffer.pop_front(width_tiles);
    union {
        float value;
        uint32_t bits;
    } mean = {sum / 3072.0f};
    const uint32_t rounded = mean.bits + 0x7fff + ((mean.bits >> 16) & 1);
    const uint32_t mean_bf16 = rounded >> 16;
    generate_bcast_col_scalar(CircularBuffer(cb_stats), mean_bf16 | (mean_bf16 << 16));

    // Weights follow statistics to avoid filling their two-entry CB before the
    // compute kernel can finish producing x^2 and consume the statistics.
    for (uint32_t tile = 0; tile < width_tiles; ++tile) {
        weight_buffer.reserve_back(1);
        noc.async_read(weight, weight_buffer, page_bytes, {.page_id = tile}, {.offset_bytes = 0});
        noc.async_read_barrier();
        weight_buffer.push_back(1);
    }
}
