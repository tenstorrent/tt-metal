// SPDX-License-Identifier: Apache-2.0
#include "prompt.hpp"
#include "../markers.hpp"
#include "../projection/sync.hpp"

void kernel_main() {
    constexpr auto sa = TensorAccessorArgs<1>();
    constexpr auto ha = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto xa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
#ifndef NEMO_L1_GATE
    constexpr auto ya = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
#endif
    const auto state = TensorAccessor(sa, get_arg_val<uint32_t>(0), 4096);
    const auto hist = TensorAccessor(ha, get_arg_val<uint32_t>(1), 4224);
    const auto projected = TensorAccessor(xa, get_arg_val<uint32_t>(2), 1568);
#ifndef NEMO_L1_GATE
    const auto out = TensorAccessor(ya, get_arg_val<uint32_t>(3), 128);
#endif
    uint32_t head = get_arg_val<uint32_t>(4), rows = get_arg_val<uint32_t>(5);
    const auto meta = read_prompt<42, 7>(head, rows);
    const uint32_t slot = meta.slot;
    const bool fresh = meta.fresh;
    if (get_arg_val<uint32_t>(6)) {
        auto dbg = TensorAccessor(sa, get_arg_val<uint32_t>(6), 4096);
        cb_wait_front(35, 7);
        for (uint32_t t = 0; t < 7; ++t) {
            noc_async_write(get_read_ptr(35) + t * 4096, dbg.get_noc_addr(78 + head * 7 + t), 4096);
        }
        noc_async_write_barrier();
        cb_pop_front(35, 7);
    }
    Markers stamps;
    for (uint32_t start = 0; start < rows; start += 8) {
        cb_wait_front(32, 2);
        if (start < 128) {
            stamps.mark(start / 8);
        }
        for (uint32_t t = 0; t < 8 && start + t < rows; ++t) {
            uint32_t row = t * 4 + 3;
            for (uint32_t j = 0; j < 4; ++j) {
                uint32_t src = get_read_ptr(32) + (j / 2) * 2048 + (row / 16) * 1024 + (j % 2) * 512 + (row % 16) * 32;
#ifdef NEMO_L1_GATE
                // One pair of BF16 tiles for each 32 tokens on the scan worker.
                uint32_t token = start + t;
                uint32_t dest = get_write_ptr(52) + (token / 32) * 4096 + (j / 2) * 2048 + (token / 16 % 2) * 1024 +
                                (j % 2) * 512 + (token % 16) * 32;
                noc_async_write(src, get_noc_addr(dest), 32);
#else
                noc_async_write(src, out.get_noc_addr((start + t) * 6 + head) + 32 * j, 32);
#endif
            }
        }
        noc_async_write_barrier();
        cb_pop_front(32, 2);
#ifdef NEMO_GDP_PANELS
        if ((start + 8) % 64 == 0 || start + 8 >= rows) {
            publish_panel(9, 1 + start / 64);
        }
#endif
    }
#if defined(FUSED_PROJ) && !defined(NEMO_GDP_PANELS)
    signal_next(9);
#endif
    stamps.write(sa, 88 + head);
    cb_wait_front(26, 8);
    if (!meta.count) {
        cb_pop_front(26, 8);
        return;
    }
    for (uint32_t i = 0; i < 8; ++i) {
        noc_async_write(get_read_ptr(26) + 4096 * i, state.get_noc_addr(slot * 8 + i), 4096);
    }
    // Delay overwriting the old history until all chunks have consumed it.
    cb_reserve_back(34, 3);
    uint32_t temp = get_write_ptr(34);
    for (uint32_t t = 0; t < 3; ++t) {
        if (fresh && meta.count + t < 3) {
            for (uint32_t j = 0; j < 1408; j += 64) {
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), temp + t * 1408 + j, 64);
            }
            continue;
        }
        auto src = meta.count + t < 3 ? hist.get_noc_addr(slot) + (meta.count + t) * 1408
                                      : projected.get_noc_addr((meta.count + t - 3) * 6 + head);
        noc_async_read(src, temp + t * 1408, 1408);
    }
    noc_async_read_barrier();
    noc_async_write(temp, hist.get_noc_addr(slot), 4224);
    noc_async_write_barrier();
    cb_pop_front(26, 8);
}
