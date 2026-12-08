// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Verify head norm apply (DSV41_HEAD_NORMAPPLY), reader (NCRISC): the mean-square tile, an eps tile (binary_ng's scalar operand), this core's
// x / weight column tiles (the weight with row 0 in every row, as binary_ng's ROW_B reader fills it), and the rsqrt tile the compute kernel
// returns, copied with its first column in every column (binary_ng's COL_B reader fill).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_ms = get_compile_time_arg_val(0);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(1);
    constexpr uint32_t cb_r = get_compile_time_arg_val(2);
    constexpr uint32_t cb_rb = get_compile_time_arg_val(3);
    constexpr uint32_t cb_x = get_compile_time_arg_val(4);
    constexpr uint32_t cb_w = get_compile_time_arg_val(5);
    constexpr uint32_t EPS = get_compile_time_arg_val(6);  // fp32 bits
    constexpr auto ms_args = TensorAccessorArgs<7>();
    constexpr auto x_args = TensorAccessorArgs<ms_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t j0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    Noc noc;
    const auto ms_acc = TensorAccessor(ms_args, get_common_arg_val<uint32_t>(0), 4096);
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(1), 4096);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2), 4096);
    experimental::CB cms(cb_ms), ceps(cb_eps), cr(cb_r), crb(cb_rb), cx(cb_x), cw(cb_w);

    cms.reserve_back(1);
    noc.async_read(ms_acc, cms, 4096, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    cx.reserve_back(nt);
    cw.reserve_back(nt);
    for (uint32_t t = 0; t < nt; ++t) {
        noc.async_read(x_acc, cx, 4096, {.page_id = j0 + t, .offset_bytes = 0}, {.offset_bytes = t * 4096});
        noc.async_read(w_acc, cw, 4096, {.page_id = j0 + t, .offset_bytes = 0}, {.offset_bytes = t * 4096});
    }
    ceps.reserve_back(1);
    volatile tt_l1_ptr uint32_t* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ceps.get_write_ptr());
    for (uint32_t i = 0; i < 1024; ++i) {
        e[i] = EPS;
    }
    ceps.push_back(1);
    noc.async_read_barrier();
    cms.push_back(1);
    cx.push_back(nt);
    cw.push_back(nt);

    // r: element (row, 0) of every row into all 32 columns (faces 0 / 1 hold rows 0..15, faces 2 / 3 rows 16..31)
    cr.wait_front(1);
    crb.reserve_back(1);
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cr.get_read_ptr());
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(crb.get_write_ptr());
    for (uint32_t k = 0; k < 2; ++k) {
        for (uint32_t row = 0; row < 16; ++row) {
            const uint32_t o = k * 512 + row * 16;
            const uint32_t v = src[o];
            for (uint32_t c = 0; c < 16; ++c) {
                dst[o + c] = v;
                dst[o + 256 + c] = v;
            }
        }
    }
    crb.push_back(1);
    cr.pop_front(1);
}
