// SPDX-License-Identifier: Apache-2.0
#include "norm_input.hpp"
#ifdef FUSED_SYNC
#include "../../gdp/projection/sync.hpp"
#endif

void kernel_main() {
    constexpr uint32_t tokens = get_compile_time_arg_val(0);
    constexpr uint32_t workers = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    const auto id = get_arg_val<uint32_t>(0);
    const auto params = TensorAccessor(args, get_arg_val<uint32_t>(1), 6144);
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(2), 6144);
    const auto y = TensorAccessor(args, get_arg_val<uint32_t>(3), 6144);
    index_norm::load<24, 3>(params, 0);
#if defined(FUSED_SYNC) && !defined(NEMO_GDP_PANELS)
    await_input(4);
#endif
    uint32_t i = id;
    for (uint32_t base = 0; base < tokens; base += 64) {
#ifdef NEMO_GDP_PANELS
        await_panel(4, 1 + base / 64);
#endif
        // Keep the absolute stride across panels, even when each
        // panel distributes its extra rows to different workers.
        const auto end = base + 64 > tokens ? tokens : base + 64;
        for (; i < end; i += workers) {
            cb_reserve_back(27, 3);
            noc_async_read(x.get_noc_addr(i), get_write_ptr(27), 6144);
            noc_async_read_barrier();
            cb_push_back(27, 3);
            cb_wait_front(32, 3);
            noc_async_write(get_read_ptr(32), y.get_noc_addr(i), 6144);
            noc_async_write_barrier();
            cb_pop_front(32, 3);
        }
#ifdef NEMO_GDP_PANELS
        publish_panel(4, 1 + base / 64);
#endif
    }
#if defined(FUSED_SYNC) && !defined(NEMO_GDP_PANELS)
    signal_next(4);
#endif
}
