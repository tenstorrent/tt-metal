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
#ifdef NEMO_LOCAL_QNORM
    static_assert((workers == 24 || workers == 32) && tokens <= 512);
    // The helper owns raw X and this worker owns the matching normalized
    // rows. Keep the common base before the first output advances CB52.
    constexpr uint32_t output = 52;
    constexpr uint32_t sync = workers == 24 ? 36 : 4;
    const auto x = get_write_ptr(output);
#else
    [[maybe_unused]] constexpr uint32_t sync = 4;
    constexpr uint32_t output = 32;
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(2), 6144);
    const auto y = TensorAccessor(args, get_arg_val<uint32_t>(3), 6144);
#endif
    index_norm::load<24, 3>(params, 0);
#if defined(FUSED_SYNC) && !defined(NEMO_GDP_PANELS)
    await_input(4);
#endif
    uint32_t i = id;
    for (uint32_t base = 0; base < tokens; base += 64) {
#ifdef NEMO_GDP_PANELS
        await_panel(sync, 1 + base / 64);
#endif
        // Keep the absolute stride across panels, even when each
        // panel distributes its extra rows to different workers.
        const auto end = base + 64 > tokens ? tokens : base + 64;
        for (; i < end; i += workers) {
            cb_reserve_back(27, 3);
#ifdef NEMO_LOCAL_QNORM
            const auto source = get_arg_val<uint32_t>(workers == 24 ? 4 + i % 32 : 2);
            const auto addr = get_noc_addr(source >> 16, source & 65535, x + (i / 32) * 6144);
#else
            const auto addr = x.get_noc_addr(i);
#endif
            noc_async_read(addr, get_write_ptr(27), 6144);
            noc_async_read_barrier();
            cb_push_back(27, 3);
            cb_wait_front(output, 3);
#ifndef NEMO_LOCAL_QNORM
            noc_async_write(get_read_ptr(32), y.get_noc_addr(i), 6144);
            noc_async_write_barrier();
#endif
#ifdef DSA_TILED_UP
            // The local BRISC reads a row after the LayerNorm pack completes.
            // CB52 holds all 16 rows for the lifetime of this program.
            static_assert(workers == 24 && tokens == 384 && output == 52);
            cb_reserve_back(14, 1);
            cb_push_back(14, 1);
#endif
            cb_pop_front(output, 3);
        }
#if defined(NEMO_GDP_PANELS) && !defined(DSA_TILED_UP)
        publish_panel(sync, 1 + base / 64);
#endif
    }
#if defined(FUSED_SYNC) && !defined(NEMO_GDP_PANELS)
    signal_next(4);
#endif
}
