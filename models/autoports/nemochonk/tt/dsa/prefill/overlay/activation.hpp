// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace side {
template <
    uint32_t K,
    uint32_t Cols,
    uint32_t Stride,
    uint32_t Input = 0,
    uint32_t Output = 16,
    typename InputArgs,
    typename OutputArgs>
static inline void transfer(InputArgs input_args, OutputArgs output_args, uint32_t args = 0) {
    constexpr uint32_t width = K * 64;
    constexpr uint32_t bytes = Cols * 64;
    for (uint32_t wave = 0; wave < 4; ++wave) {
        const uint32_t stripe = get_arg_val<uint32_t>(args + 5 + wave);
        const uint32_t normal = (16 <= stripe && stripe < 22);
        const auto src = TensorAccessor(input_args, get_arg_val<uint32_t>(args + (K == 96 ? normal : 3)), width);
        const auto dst = TensorAccessor(output_args, get_arg_val<uint32_t>(args + (K == 96 ? 2 : 4)), Stride);
        // Same one-strip lookahead as the dedicated activation reader.
        auto load = [&](uint32_t start) {
            cb_reserve_back(Input, K);
            const uint32_t ptr = get_write_ptr(Input);
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t t = (stripe + j) % 32;
                noc_async_read(src.get_noc_addr(start + t), ptr + t * width, width);
            }
            noc_async_read_barrier();
            cb_push_back(Input, K);
        };
        load(0);
        for (uint32_t row = 0; row < 512; row += 64) {
            load(row + 32);
            if (row + 64 < 512) {
                load(row + 64);
            }
            cb_wait_front(Output, 2 * Cols);
            const uint32_t out = get_read_ptr(Output);
            for (uint32_t i = 0; i < 64; ++i) {
                noc_async_write(out + i * bytes, dst.get_noc_addr(row + i) + stripe * bytes, bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(Output, 2 * Cols);
        }
    }
}
}  // namespace side
