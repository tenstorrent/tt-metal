// SPDX-License-Identifier: Apache-2.0
#include "prompt_dense_pipeline_fetch.hpp"
#ifdef NEMO_DENSE_WEIGHTS
#include "prompt_dense_pipeline_weights.hpp"
#endif

// Helpers and projection workers share the CB52 base address. On helpers
// it holds tiled X, on up workers tiled hidden, and on down workers only
// its address is used. The boundary keeps at most eight 64-row panels live.
void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr bool down = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr uint32_t chunk = get_compile_time_arg_val(3);
    constexpr auto args = TensorAccessorArgs<4>();
#ifdef NEMO_DENSE_WEIGHTS
    load_dense_columns();
    constexpr uint32_t offset = 6;
#else
    constexpr uint32_t offset = 0;
#endif
#ifdef NEMO_DENSE_FETCH
    constexpr bool fetch = NEMO_DENSE_FETCH, drain = !fetch;
#else
    constexpr bool fetch = true, drain = true;
#endif
#ifdef NEMO_DENSE_PANEL
    constexpr uint32_t group = 2;
#else
    constexpr uint32_t group = m;
#endif
    const auto dest = TensorAccessor(args, get_arg_val<uint32_t>(offset), 6144);
    const uint32_t index = get_arg_val<uint32_t>(offset + 1);
    constexpr uint32_t src = offset + 2, sync = src + 32;
    const uint32_t base = get_read_ptr(52);
    for (uint32_t start = 0; start < rows; start += 64) {
        const uint32_t panel = 1 + start / 64;
        if constexpr (fetch) {
            await_panel(sync, panel);
        }
        for (uint32_t i = 0; i < 2; i += group) {
            const uint32_t first = start / 32 + i;
            if constexpr (fetch) {
                for (uint32_t j = 0; j < group; j += m) {
                    fetch_dense_input<m, chunk, src, false>(first + j, index, base, down);
                }
            }
            // CB16 has exactly two halves of three tiles each. A
            // two-half write starts on the first slot after every pop.
            if constexpr (drain && down) {
                cb_wait_front(16, 3 * group);
                for (uint32_t t = 0; t < 32 * group; ++t) {
                    const auto addr = dest.get_noc_addr(first * 32 + t) + index * 192;
                    noc_async_write(get_read_ptr(16) + t * 192, addr, 192);
                }
                noc_async_write_barrier();
                cb_pop_front(16, 3 * group);
            } else if constexpr (drain) {
                cb_wait_front(52, 3 * group);
                cb_pop_front(52, 3 * group);
            }
        }
        if constexpr (drain) {
            publish_panel(sync, panel);
        }
    }
}
