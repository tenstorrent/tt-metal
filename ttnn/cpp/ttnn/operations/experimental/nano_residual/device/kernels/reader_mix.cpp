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
}  // namespace

void kernel_main() {
    const uint32_t streams_addr = get_arg_val<uint32_t>(0);
    const uint32_t read0 = get_arg_val<uint32_t>(1);
    const uint32_t read1 = get_arg_val<uint32_t>(2);
    const uint32_t read2 = get_arg_val<uint32_t>(3);
    constexpr uint32_t width_tiles = get_compile_time_arg_val(0);
    constexpr auto streams_args = TensorAccessorArgs<1>();
    const auto streams = TensorAccessor(streams_args, streams_addr);
    constexpr uint32_t cb_streams = 0;
    constexpr uint32_t cb_factors = 2;
    constexpr uint32_t cb_scaler_row = 3;
    cb_reserve_back(cb_factors, 1);
    volatile tt_l1_ptr uint16_t* factors = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_factors));
    const uint16_t values[3] = {
        static_cast<uint16_t>(read0), static_cast<uint16_t>(read1), static_cast<uint16_t>(read2)};
    for (uint32_t row = 0; row < 32; ++row) {
        for (uint32_t col = 0; col < 32; ++col) {
            factors[tile_elem_index(row, col)] = row < 3 ? values[row] : 0;
        }
    }
    cb_push_back(cb_factors, 1);
    generate_bcast_row_scalar(CircularBuffer(cb_scaler_row), 0x3f803f80);
    Noc noc;
    DataflowBuffer stream_buffer(cb_streams);
    for (uint32_t tile = 0; tile < width_tiles; ++tile) {
        stream_buffer.reserve_back(1);
        noc.async_read(streams, stream_buffer, 2048, {.page_id = tile}, {.offset_bytes = 0});
        noc.async_read_barrier();
        stream_buffer.push_back(1);
    }
}
