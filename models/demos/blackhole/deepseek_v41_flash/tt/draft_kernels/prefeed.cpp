// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Prefeed draft copy (DSV41_HOSTLOOP_PREFEED), one core: the next verify block's draft tokens from the drafter's pack,
// on the device. ctrl int32 [T = U_dst * n, W] row-major, one row per page (column 0 = token id, as uploaded before the
// drafter ended); pack int32 [1, >= 5 * U_src] one page (draft j of user u at j * U_src + u); params int32 [U_dst, 2]
// one row per page (source user, drafts to copy). For every user u with m(u) > 0: ctrl[u * n + j][0] = pack[(j - 1) *
// U_src + src(u)], 1 <= j <= min(m(u), n - 1); the other words of those rows and every other row are written back
// unchanged / not written. Reference: tt/hostloop.prefeed_ref.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t U_DST = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t U_SRC = get_compile_time_arg_val(3);
    constexpr uint32_t CSLOT =
        get_compile_time_arg_val(4);  // L1 bytes per staged ctrl row (>= its aligned page, 64 B multiple)
    constexpr uint32_t PSLOT =
        get_compile_time_arg_val(5);  // L1 bytes per staged params row (>= its aligned page, 64 B multiple)
    constexpr uint32_t KSLOT = get_compile_time_arg_val(6);  // L1 bytes of the staged pack page (64 B multiple)
    constexpr auto c_args = TensorAccessorArgs<7>();
    constexpr auto k_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(0));
    const auto k_acc = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1));
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(2));

    cb_reserve_back(cb_id, 1);
    // L1: [pack page][params rows, PSLOT each][ctrl rows, CSLOT each]
    const uint32_t K0 = get_write_ptr(cb_id);
    const uint32_t P0 = K0 + KSLOT;
    const uint32_t C0 = P0 + U_DST * PSLOT;
    noc_async_read(k_acc.get_noc_addr(0), K0, k_acc.get_aligned_page_size());
    for (uint32_t u = 0; u < U_DST; ++u) {
        noc_async_read(p_acc.get_noc_addr(u), P0 + u * PSLOT, p_acc.get_aligned_page_size());
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* pk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(K0);
    for (uint32_t u = 0; u < U_DST; ++u) {
        volatile tt_l1_ptr uint32_t* pr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(P0 + u * PSLOT);
        const uint32_t src = pr[0];
        const uint32_t m = pr[1] < N - 1 ? pr[1] : N - 1;
        if (m == 0 || src >= U_SRC) {
            continue;
        }
        for (uint32_t j = 1; j <= m; ++j) {
            const uint32_t row = u * N + j;
            const uint32_t slot = C0 + row * CSLOT;
            noc_async_read(c_acc.get_noc_addr(row), slot, c_acc.get_aligned_page_size());
        }
        noc_async_read_barrier();
        for (uint32_t j = 1; j <= m; ++j) {
            const uint32_t row = u * N + j;
            volatile tt_l1_ptr uint32_t* cr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(C0 + row * CSLOT);
            cr[0] = pk[(j - 1) * U_SRC + src];
        }
        for (uint32_t j = 1; j <= m; ++j) {
            const uint32_t row = u * N + j;
            noc_async_write(C0 + row * CSLOT, c_acc.get_noc_addr(row), c_acc.get_aligned_page_size());
        }
    }
    noc_async_write_barrier();
}
