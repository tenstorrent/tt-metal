// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_read (single program), reducer core of down output tile `item`.  Items 0..7 (low-rank tiles): unicast the finished
// lr page (bf16 tile + flag tail, see hr_common.h) into slot `item` of the gather core's landing CB; the gather core
// (`gather` = 1, item 0) waits for the 8 flags and multicasts the 8 pages as ONE transaction into the landing CB of the
// worker rectangle (eight concurrent multicasts from eight sources serialise on the shared links: about 1 us each). The
// injection core (item 8, `inject`): turns the injection tile (columns 0..3 = 2 * sigmoid) into the 4 x 32 coefficient
// vector page (element branch * 32 + row) and writes it to the coef tensor. Named compile-time args: cb_lr (reducer's
// lr out), cb_inj, cb_vec (256 B page), cb_lr_land (workers' landing CB), cb_lrg (gather landing CB, 8 pages), lr_page,
// lr_tiles.  Compile-time args: TensorAccessorArgs(coef). Runtime args: 0 item, 1 coef addr, 2 inject (0 / 1), 3 gather
// (0 / 1), 4-5 gather core noc x y, 6-9 worker rectangle.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "hr_common.h"

void kernel_main() {
    const uint32_t item = get_arg_val<uint32_t>(0);
    const uint32_t coef_addr = get_arg_val<uint32_t>(1);
    const uint32_t inject = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_lr = get_named_compile_time_arg_val("cb_lr");
    constexpr uint32_t cb_inj = get_named_compile_time_arg_val("cb_inj");
    constexpr uint32_t cb_vec = get_named_compile_time_arg_val("cb_vec");
    constexpr uint32_t cb_lr_land = get_named_compile_time_arg_val("cb_lr_land");
    constexpr uint32_t cb_lrg = get_named_compile_time_arg_val("cb_lrg");
    constexpr uint32_t lr_tiles = get_named_compile_time_arg_val("lr_tiles");
    constexpr auto coef_args = TensorAccessorArgs<0>();

    const Noc noc;
    if (!inject) {
        DataflowBuffer lr(cb_lr);
        DataflowBuffer lrg(cb_lrg);
        constexpr uint32_t page = get_named_compile_time_arg_val("lr_page");  // page = tile + HR_FLAG_TAIL
        const uint32_t gather = get_arg_val<uint32_t>(3);
        const uint32_t gather_base = lrg.get_write_ptr();
        if (gather) {
            hr_clear_flags(gather_base, page, lr_tiles);  // the other reducers send 3 us or more after kernel start
        }
        {
            DeviceZoneScopedN("dw_wait");
            lr.wait_front(1);
        }
        {
            DeviceZoneScopedN("dw_send");
            const uint32_t src = lr.get_read_ptr();
            *hr_flag_word(src, page) = 1;
            hr_send(noc, src, page, get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), gather_base + item * page);
            noc.async_write_barrier();
            lr.pop_front(1);
        }
        if (gather) {
            DeviceZoneScopedN("dw_gather");
            hr_wait_flags(gather_base, page, lr_tiles);
            DataflowBuffer land(cb_lr_land);
            hr_mcast(
                noc,
                gather_base,
                land,
                lr_tiles * page,
                0,
                get_arg_val<uint32_t>(6),
                get_arg_val<uint32_t>(7),
                get_arg_val<uint32_t>(8),
                get_arg_val<uint32_t>(9));
            noc.async_write_barrier();
        }
    } else {
        DataflowBuffer injection(cb_inj);
        DataflowBuffer vec(cb_vec);
        {
            DeviceZoneScopedN("dw_wait");
            injection.wait_front(1);
        }
        DeviceZoneScopedN("dw_vec");
        vec.reserve_back(1);
        // bf16 tile element (r, c) is 16-bit word (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15)
        const CoreLocalMem<volatile uint16_t> tile(injection.get_read_ptr());
        const CoreLocalMem<volatile uint16_t> words(vec.get_write_ptr());
        for (uint32_t b = 0; b < 4; ++b) {
            for (uint32_t r = 0; r < 32; ++r) {
                words[b * 32 + r] = tile[(r >> 4) * 512 + (r & 15) * 16 + b];
            }
        }
        const auto coef = TensorAccessor(coef_args, coef_addr);
        noc.async_write(vec, coef, 256, {.offset_bytes = 0}, {.page_id = 0});
        noc.async_write_barrier();
        injection.pop_front(1);
    }
}
