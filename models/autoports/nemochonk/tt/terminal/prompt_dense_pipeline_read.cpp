// SPDX-License-Identifier: Apache-2.0
#include "prompt_dense_pipeline_weights.hpp"
#ifdef NEMO_DENSE_DUAL
#include "prompt_dense_pipeline_fetch.hpp"
#endif

void kernel_main() {
    load_dense_columns();
#ifdef NEMO_DENSE_DUAL
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr uint32_t chunk = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    const bool down = get_arg_val<uint32_t>(6);
    const uint32_t index = get_arg_val<uint32_t>(7);
    constexpr uint32_t src = 8, sync = src + 32;
    const uint32_t activation = get_read_ptr(52);
    for (uint32_t start = 0; start < rows; start += 64) {
        await_panel(sync, 1 + start / 64);
        for (uint32_t i = 0; i < 2; i += m) {
            fetch_dense_input<m, chunk, src, true>(start / 32 + i, index, activation, down);
        }
    }
#endif
}
