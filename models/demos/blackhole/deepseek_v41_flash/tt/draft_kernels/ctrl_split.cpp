// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Round inputs from the packed control rows (DSV41_CTRL_SPLIT), one core. ctrl int32 [>= T, W] row-major, one row per
// page: tokens [T,1] uint32 = column 0 (the stock typecast(slice(ctrl, [0, 0], [T, 1]), uint32): the same 32-bit
// pattern) and pos [T] int32 = column 1 (the stock reshape(slice(ctrl, [0, 1], [T, 2]), [T]): one page of T elements).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t T = get_compile_time_arg_val(1);
    constexpr uint32_t CSLOT =
        get_compile_time_arg_val(2);  // L1 bytes per staged ctrl row (>= its aligned page, 64 B multiple)
    constexpr auto c_args = TensorAccessorArgs<3>();
    constexpr auto t_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(0));
    const auto t_acc = TensorAccessor(t_args, get_common_arg_val<uint32_t>(1));
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(2));

    cb_reserve_back(cb_id, 1);
    // L1: [ctrl rows, CSLOT each][tokens, 64 B each][pos row]
    const uint32_t C0 = get_write_ptr(cb_id);
    const uint32_t TK = C0 + T * CSLOT;
    const uint32_t PS = TK + T * 64;
    for (uint32_t i = 0; i < T; ++i) {
        noc_async_read(c_acc.get_noc_addr(i), C0 + i * CSLOT, c_acc.get_aligned_page_size());
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* tk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(TK);
    volatile tt_l1_ptr uint32_t* ps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(PS);
    for (uint32_t i = 0; i < T; ++i) {
        volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(C0 + i * CSLOT);
        tk[16 * i] = row[0];
        ps[i] = row[1];
    }
    for (uint32_t i = 0; i < T; ++i) {
        noc_async_write(TK + 64 * i, t_acc.get_noc_addr(i), 4);
    }
    noc_async_write(PS, p_acc.get_noc_addr(0), T * 4);
    noc_async_write_barrier();
}
