// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "sdpa_dm.hpp"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto raw = TensorAccessor(a, get_arg_val<uint32_t>(4));
    const auto kv = TensorAccessor(b, get_arg_val<uint32_t>(5));
    const auto y = TensorAccessor(c, get_arg_val<uint32_t>(6));
#ifdef INKLING_LOW_WO
    constexpr auto low_args = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    const auto low = TensorAccessor(low_args, get_arg_val<uint32_t>(7));
    constexpr unsigned peers = 8;
#else
    constexpr unsigned peers = 7;
#endif
    unsigned worker = get_arg_val<uint32_t>(0);
    unsigned length = get_arg_val<uint32_t>(2);
    for (unsigned row = 0; row < length; row += 16) {
        ink::attn::Grid grid{worker, peers, 0, 1, 4 * (row / 16), row + 16 >= length};
        grid.rectangles = peers + 72;
        grid.final_epoch = 4;
        ink::attn::prologue_write(grid, 16, raw, kv, true);
        if (worker < 64) {
            DataflowBuffer(28).wait_front(ink::attn::partial_pages);
        }
        grid.barrier(3);
        // Prefill materializes the gated heads in DRAM. Each reducer owns four output tiles,
        // so there is no need to broadcast 24 tiles to all 72 workers here.
        if (worker >= 64 && worker < 70) {
            DataflowBuffer out(31);
            out.wait_front(4);
            for (unsigned i = 0; i < 4; ++i) {
                unsigned tile = (row / 32) * 24 + (worker - 64) * 4 + i;
                auto base = out.get_read_ptr() + i * 2048;
#ifdef INKLING_LOW_WO
                noc_async_write(base, y.get_noc_addr(tile, (row % 32) * 64), 1024);
                noc_async_write(base + 1024, low.get_noc_addr(tile, (row % 32) * 64), 1024);
#else
                unsigned size = (row % 32 == 0 && grid.last) ? 2048 : 1024;
                noc_async_write(base, y.get_noc_addr(tile, (row % 32) * 64), size);
#endif
            }
            noc_async_write_barrier();
#ifdef INKLING_LOW_WO
            if (row % 32 == 0 && grid.last) {
                // A final half-tile carries live residuals. Zero the unused
                // lower halves in both destinations after draining those writes.
                auto blank = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out.get_read_ptr());
                for (unsigned j = 0; j < 256; ++j) {
                    blank[j] = 0;
                }
                for (unsigned i = 0; i < 4; ++i) {
                    unsigned tile = (row / 32) * 24 + (worker - 64) * 4 + i;
                    noc_async_write(out.get_read_ptr(), y.get_noc_addr(tile, 1024), 1024);
                    noc_async_write(out.get_read_ptr(), low.get_noc_addr(tile, 1024), 1024);
                }
                noc_async_write_barrier();
            }
#endif
            out.pop_front(4);
        }
        grid.barrier(4);
        if (worker < 64) {
            DataflowBuffer(28).pop_front(ink::attn::partial_pages);
        }
        ink::attn::release_prologue(worker);
    }
}
