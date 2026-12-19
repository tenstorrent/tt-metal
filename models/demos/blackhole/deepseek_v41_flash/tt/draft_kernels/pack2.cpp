// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Trace B2's read-back row (DSV41_FZD_PACK), one core: pack2 [1, 2 N] uint32 = [drafts (N rows of a [N, 1] row-major
// tensor, D_EPP elements per page) | conf_q (one page of N elements)], the bytes of the stock concat(reshape(drafts,
// [1, N]), conf_q).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t N = get_compile_time_arg_val(1);
    constexpr uint32_t D_EPP = get_compile_time_arg_val(2);   // elements per drafts page
    constexpr uint32_t D_SLOT = get_compile_time_arg_val(3);  // L1 bytes per staged drafts page (64 B multiple)
    constexpr uint32_t Q_SLOT = get_compile_time_arg_val(4);  // L1 bytes of the staged conf_q page
    constexpr auto d_args = TensorAccessorArgs<5>();
    constexpr auto q_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    const auto d_acc = TensorAccessor(d_args, get_common_arg_val<uint32_t>(0));
    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(1));
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(2));
    constexpr uint32_t ND = (N + D_EPP - 1) / D_EPP;

    cb_reserve_back(cb_id, 1);
    // L1: [drafts pages, D_SLOT each][conf_q page, Q_SLOT][out row]
    const uint32_t D0 = get_write_ptr(cb_id);
    const uint32_t Q0 = D0 + ND * D_SLOT;
    const uint32_t O0 = Q0 + Q_SLOT;
    for (uint32_t p = 0; p < ND; ++p) {
        noc_async_read(d_acc.get_noc_addr(p), D0 + p * D_SLOT, d_acc.get_aligned_page_size());
    }
    noc_async_read(q_acc.get_noc_addr(0), Q0, q_acc.get_aligned_page_size());
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(O0);
    volatile tt_l1_ptr uint32_t* q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(Q0);
    for (uint32_t i = 0; i < N; ++i) {
        o[i] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(D0 + (i / D_EPP) * D_SLOT)[i % D_EPP];
        o[N + i] = q[i];
    }
    noc_async_write(O0, o_acc.get_noc_addr(0), 2 * N * 4);
    noc_async_write_barrier();
}
