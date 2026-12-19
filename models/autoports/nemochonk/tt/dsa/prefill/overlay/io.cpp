// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

template <uint32_t K, uint32_t Cols, uint32_t Stride, typename InputArgs, typename OutputArgs>
static inline void project(InputArgs input_args, OutputArgs output_args) {
    constexpr uint32_t width = K * 64;
    constexpr uint32_t bytes = Cols * 64;
    for (uint32_t wave = 0; wave < 4; ++wave) {
        const uint32_t stripe = get_arg_val<uint32_t>(5 + wave);
        const uint32_t normal = (16 <= stripe && stripe < 22);
        const auto src = TensorAccessor(input_args, get_arg_val<uint32_t>(K == 96 ? normal : 3), width);
        const auto dst = TensorAccessor(output_args, get_arg_val<uint32_t>(K == 96 ? 2 : 4), Stride);
        // Same one-strip lookahead as the dedicated activation reader.
        auto load = [&](uint32_t start) {
            cb_reserve_back(0, K);
            const uint32_t ptr = get_write_ptr(0);
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t t = (stripe + j) % 32;
                noc_async_read(src.get_noc_addr(start + t), ptr + t * width, width);
            }
            noc_async_read_barrier();
            cb_push_back(0, K);
        };
        load(0);
        for (uint32_t row = 0; row < 512; row += 64) {
            load(row + 32);
            if (row + 64 < 512) {
                load(row + 64);
            }
            cb_wait_front(16, 2 * Cols);
            const uint32_t out = get_read_ptr(16);
            for (uint32_t i = 0; i < 64; ++i) {
                noc_async_write(out + i * bytes, dst.get_noc_addr(row + i) + stripe * bytes, bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(16, 2 * Cols);
        }
    }
}

void kernel_main() {
#ifdef DSA_GATE_SIX
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(DSA_GATE_SIX)), 1);
#endif
    constexpr auto wide = TensorAccessorArgs<0>();
    constexpr auto projected = TensorAccessorArgs<wide.next_compile_time_args_offset()>();
    constexpr auto mixed = TensorAccessorArgs<projected.next_compile_time_args_offset()>();
    project<96, 3, 4608>(wide, projected);
    project<32, 4, 6144>(mixed, wide);
}
